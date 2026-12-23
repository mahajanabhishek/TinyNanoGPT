#include "model.h"
#include <iostream>
#include <fstream>
#include <functional>
#include <vector>
#include <string>
#include <chrono>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <random>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <system_error>
#ifdef _WIN32
#include <filesystem>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef TINYNANOGPT_CUDA
#include "cuda_training.h"
#endif

// Simple structure for loss logging
struct LossLog {
    std::vector<int> steps;
    std::vector<float> train;
    std::vector<float> val;
    
    void add(int step, float train_loss, float val_loss = -1.0f) {
        steps.push_back(step);
        train.push_back(train_loss);
        if (val_loss >= 0) val.push_back(val_loss);
    }
    
    void save(const std::string& filename) {
        std::ofstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Could not open file for writing: " << filename << std::endl;
            return;
        }
        
        // Simple CSV format
        file << "step,train_loss,val_loss\n";
        for (size_t i = 0; i < steps.size(); i++) {
            file << steps[i] << ","
                 << std::fixed << std::setprecision(6) << train[i] << ",";
            if (i < val.size()) {
                file << std::fixed << std::setprecision(6) << val[i];
            } else {
                file << "-1.0";
            }
            file << "\n";
        }
        file.close();
    }
};

// Learning rate scheduler with warmup and cosine decay
float get_lr(int step, int warmup_steps, int max_steps, float max_lr, float min_lr) {
    if (step < warmup_steps) {
        return max_lr * static_cast<float>(step + 1) / warmup_steps;
    }
    if (step >= max_steps) {
        return min_lr;
    }
    float progress = static_cast<float>(step - warmup_steps) / (max_steps - warmup_steps);
    return min_lr + 0.5f * (max_lr - min_lr) * (1.0f + std::cos(M_PI * progress));
}

// Simple progress bar
void print_progress(int step, int max_steps, float loss, float lr, const std::string& prefix = "") {
    int bar_width = 30;
    float progress = static_cast<float>(step) / max_steps;
    int pos = static_cast<int>(bar_width * progress);
    
    std::cout << "\r" << prefix << " [";
    for (int i = 0; i < bar_width; i++) {
        if (i < pos) std::cout << "=";
        else if (i == pos) std::cout << ">";
        else std::cout << " ";
    }
    std::cout << "] " << std::setw(3) << static_cast<int>(progress * 100.0f) << "% "
              << "loss: " << std::fixed << std::setprecision(4) << loss
              << " lr: " << std::scientific << lr;
    std::cout.flush();
}

// Generate text from model
std::string generate(
    GPT& model,
    const std::string& prompt,
    const std::unordered_map<char, int>& stoi,
    const std::unordered_map<int, char>& itos,
    int max_new_tokens = 200,
    float temperature = 0.8f,
    int top_k = 40,
    int seed = -1) {
    
    if (seed != -1) {
        std::srand(seed);
    }
    
    // Convert prompt to tokens
    std::vector<int> tokens;
    for (char c : prompt) {
        if (stoi.find(c) != stoi.end()) {
            tokens.push_back(stoi.at(c));
        }
    }
    
    if (tokens.empty()) {
        return prompt; // Return original prompt if no valid tokens
    }
    
    // Set model to eval mode (no dropout in our implementation, but keep for consistency)
    // In our case, we just use the model as-is
    
    std::vector<int> gen_tokens = tokens;
    int block_size = model.config.block_size;
    
    for (int step = 0; step < max_new_tokens; step++) {
        // Get context (last block_size tokens)
        int start_idx = std::max(0, static_cast<int>(gen_tokens.size()) - block_size);
        int context_len = gen_tokens.size() - start_idx;
        
        // The model expects a batch dimension, even for a single prompt.
        Tensor idx({1, static_cast<int64_t>(context_len)});
        for (int i = 0; i < context_len; i++) {
            idx.data[i] = static_cast<float>(gen_tokens[start_idx + i]);
        }
        
        // Forward pass
        auto result = model.forward(idx);
        Tensor logits = result.first; // [1, context_len, vocab_size]
        
        // Get logits for last position
        float* last_logits = &logits.data[(context_len - 1) * model.config.vocab_size];
        
        // Apply temperature
        for (int i = 0; i < model.config.vocab_size; i++) {
            last_logits[i] /= temperature;
        }
        
        // Apply top-k filtering
        if (top_k > 0) {
            // Create vector of pairs (logit, index) for sorting
            std::vector<std::pair<float, int>> logits_with_idx;
            for (int i = 0; i < model.config.vocab_size; i++) {
                logits_with_idx.emplace_back(last_logits[i], i);
            }
            
            // Sort descending by logit value
            std::sort(logits_with_idx.begin(), logits_with_idx.end(),
                      [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                          return a.first > b.first;
                      });
            
            // Find the k-th largest logit
            float threshold = logits_with_idx[std::min(top_k, static_cast<int>(logits_with_idx.size())) - 1].first;
            
            // Set logits below threshold to -inf
            for (int i = 0; i < model.config.vocab_size; i++) {
                if (last_logits[i] < threshold) {
                    last_logits[i] = -1e9f;
                }
            }
        }
        
        // Softmax to get probabilities
        Tensor probs_tensor({1, static_cast<int64_t>(model.config.vocab_size)});
        for (int i = 0; i < model.config.vocab_size; i++) {
            probs_tensor.data[i] = last_logits[i];
        }
        probs_tensor = ops::softmax(probs_tensor);
        
        // Sample from distribution
        float r = static_cast<float>(std::rand()) / RAND_MAX;
        float cumulative = 0.0f;
        int next_token = 0;
        for (int i = 0; i < model.config.vocab_size; i++) {
            cumulative += probs_tensor.data[i];
            if (cumulative >= r) {
                next_token = i;
                break;
            }
        }
        
        // Append sampled token
        gen_tokens.push_back(next_token);
    }
    
    // Convert tokens back to string
    std::string result;
    for (int token : gen_tokens) {
        if (itos.find(token) != itos.end()) {
            result += itos.at(token);
        }
    }
    
    return result;
}

void write_checkpoint(std::ostream& file, const GPT& model, const AdamW& optimizer,
                      const std::unordered_map<char, int>& stoi) {
    // Write config
    file.write(reinterpret_cast<const char*>(&model.config.vocab_size), sizeof(int));
    file.write(reinterpret_cast<const char*>(&model.config.block_size), sizeof(int));
    file.write(reinterpret_cast<const char*>(&model.config.n_layer), sizeof(int));
    file.write(reinterpret_cast<const char*>(&model.config.n_head), sizeof(int));
    file.write(reinterpret_cast<const char*>(&model.config.n_embd), sizeof(int));
    
    // Write model weights
    // wte
    int wte_size = model.wte_weight.dims[0] * model.wte_weight.dims[1];
    file.write(reinterpret_cast<const char*>(model.wte_weight.data.data()), wte_size * sizeof(float));
    // wpe
    int wpe_size = model.wpe_weight.dims[0] * model.wpe_weight.dims[1];
    file.write(reinterpret_cast<const char*>(model.wpe_weight.data.data()), wpe_size * sizeof(float));
    // blocks
    for (const Block& block : model.blocks) {
        // ln_1
        file.write(reinterpret_cast<const char*>(block.ln_1_weight.data.data()), block.ln_1_weight.dims[0] * sizeof(float));
        file.write(reinterpret_cast<const char*>(block.ln_1_bias.data.data()), block.ln_1_bias.dims[0] * sizeof(float));
        // attn
        file.write(reinterpret_cast<const char*>(block.attn.c_attn_weight.data.data()), block.attn.c_attn_weight.dims[0] * block.attn.c_attn_weight.dims[1] * sizeof(float));
        file.write(reinterpret_cast<const char*>(block.attn.c_attn_bias.data.data()), block.attn.c_attn_bias.dims[0] * sizeof(float));
        file.write(reinterpret_cast<const char*>(block.attn.c_proj_weight.data.data()), block.attn.c_proj_weight.dims[0] * block.attn.c_proj_weight.dims[1] * sizeof(float));
        file.write(reinterpret_cast<const char*>(block.attn.c_proj_bias.data.data()), block.attn.c_proj_bias.dims[0] * sizeof(float));
        // ln_2
        file.write(reinterpret_cast<const char*>(block.ln_2_weight.data.data()), block.ln_2_weight.dims[0] * sizeof(float));
        file.write(reinterpret_cast<const char*>(block.ln_2_bias.data.data()), block.ln_2_bias.dims[0] * sizeof(float));
        // mlp
        file.write(reinterpret_cast<const char*>(block.mlp.c_fc_weight.data.data()), block.mlp.c_fc_weight.dims[0] * block.mlp.c_fc_weight.dims[1] * sizeof(float));
        file.write(reinterpret_cast<const char*>(block.mlp.c_fc_bias.data.data()), block.mlp.c_fc_bias.dims[0] * sizeof(float));
        file.write(reinterpret_cast<const char*>(block.mlp.c_proj_weight.data.data()), block.mlp.c_proj_weight.dims[0] * block.mlp.c_proj_weight.dims[1] * sizeof(float));
        file.write(reinterpret_cast<const char*>(block.mlp.c_proj_bias.data.data()), block.mlp.c_proj_bias.dims[0] * sizeof(float));
    }
    // ln_f
    file.write(reinterpret_cast<const char*>(model.ln_f_weight.data.data()), model.ln_f_weight.dims[0] * sizeof(float));
    file.write(reinterpret_cast<const char*>(model.ln_f_bias.data.data()), model.ln_f_bias.dims[0] * sizeof(float));
    
    // Write optimizer state (simplified - just learning rate for now)
    file.write(reinterpret_cast<const char*>(&optimizer.learning_rate), sizeof(float));
    file.write(reinterpret_cast<const char*>(&optimizer.t), sizeof(int));
    
    // Write vocab mappings
    int vocab_size = stoi.size();
    file.write(reinterpret_cast<const char*>(&vocab_size), sizeof(int));
    for (const auto& pair : stoi) {
        char c = pair.first;
        int idx = pair.second;
        file.write(&c, sizeof(char));
        file.write(reinterpret_cast<const char*>(&idx), sizeof(int));
    }
    
}

bool save_checkpoint(const GPT& model, const AdamW& optimizer,
                     const std::unordered_map<char, int>& stoi, const std::string& filename,
                     const std::function<void(std::ostream&)>& append_state = {}) {
    std::string staging = filename + ".tmp-";
    std::string temporary;
    bool reserved = false;
    bool saved = false;
    try {
        // Reserve a directory next to the checkpoint so publication can use an atomic rename.
#ifdef _WIN32
        const auto prefix = staging;
        std::random_device random;
        do {
            staging = prefix + std::to_string(random());
            reserved = std::filesystem::create_directory(staging);
        } while (!reserved);
#else
        staging += "XXXXXX";
        if (!mkdtemp(staging.data())) {
            throw std::system_error(errno, std::generic_category(), "create checkpoint directory");
        }
        reserved = true;
#endif
        temporary = staging + "/checkpoint";
        std::ofstream file;
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(temporary, std::ios::binary);
        write_checkpoint(file, model, optimizer, stoi);
        if (append_state) append_state(file);
        file.close();
#ifdef _WIN32
        std::filesystem::rename(temporary, filename);
#else
        struct stat existing;
        if (lstat(filename.c_str(), &existing) == 0) {
            if (S_ISREG(existing.st_mode)) {
                const auto permissions = existing.st_mode & (S_IRWXU | S_IRWXG | S_IRWXO);
                if (chmod(temporary.c_str(), permissions) != 0) {
                    throw std::system_error(errno, std::generic_category(), "preserve checkpoint permissions");
                }
            }
        } else if (errno != ENOENT) {
            throw std::system_error(errno, std::generic_category(), "inspect checkpoint permissions");
        }
        if (std::rename(temporary.c_str(), filename.c_str()) != 0) {
            throw std::system_error(errno, std::generic_category(), "replace checkpoint");
        }
#endif
        saved = true;
    } catch (const std::exception& e) {
        std::cerr << "Failed to save checkpoint " << filename << ": " << e.what() << '\n';
    }

    if (reserved) {
        if (!saved && !temporary.empty()) std::remove(temporary.c_str());
        std::error_code cleanup;
#ifdef _WIN32
        std::filesystem::remove(staging, cleanup);
#else
        if (rmdir(staging.c_str()) != 0) cleanup = {errno, std::generic_category()};
#endif
        if (cleanup) std::cerr << "Could not remove " << staging << ": " << cleanup.message() << '\n';
    }
    if (saved) std::cout << "\nCheckpoint saved to " << filename << std::endl;
    return saved;
}

// Legacy checkpoints store FP32 weights, the update count, and the byte vocabulary.
int load_training_weights(GPT& model, const std::unordered_map<char, int>& stoi, std::istream& file) {
    const auto& c = model.config;
    for (int expected : {c.vocab_size, c.block_size, c.n_layer, c.n_head, c.n_embd}) {
        int actual;
        file.read(reinterpret_cast<char*>(&actual), sizeof(actual));
        if (actual != expected) throw std::runtime_error("Checkpoint dimensions differ from training settings");
    }
    for (auto* weight : model_parameters(model))
        file.read(reinterpret_cast<char*>(weight->data.data()), weight->data.size() * sizeof(float));
    file.ignore(sizeof(float)); // previous learning rate
    int step, size;
    file.read(reinterpret_cast<char*>(&step), sizeof(step));
    file.read(reinterpret_cast<char*>(&size), sizeof(size));
    if (step < 0 || size != c.vocab_size) throw std::runtime_error("Invalid checkpoint metadata");
    std::unordered_map<char, int> saved_vocab;
    for (int i = 0; i < size; ++i) {
        char ch;
        int id;
        file.get(ch);
        file.read(reinterpret_cast<char*>(&id), sizeof(id));
        saved_vocab[ch] = id;
    }
    if (saved_vocab != stoi) throw std::runtime_error("Checkpoint vocabulary differs from dataset");
    return step;
}

int main(int argc, char* argv[]) {
    // Default hyperparameters
    int max_steps = 5000;
    int batch_size = 64;
    int block_size = 256;
    int n_layer = 6;
    int n_head = 6;
    int n_embd = 384;
    float learning_rate = 1e-3f;
    int warmup_steps = 100;
    std::string data_path = "./data/shakespeare.txt";
    std::string checkpoint_dir = "./";
    int seed = 42;
    
    std::string device = "auto";
    std::string precision = "auto";
    std::string resume_path;

    // Parse command line arguments (simplified)
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--device") {
            if (i + 1 == argc) {
                std::cerr << "Missing value for --device" << std::endl;
                return 1;
            }
            device = argv[++i];
        } else if (arg == "--precision") {
            if (++i >= argc) {
                std::cerr << "Missing value for --precision\n";
                return 1;
            }
            precision = argv[i];
        } else if (arg == "--resume") {
            if (++i == argc) { std::cerr << "Missing checkpoint path\n"; return 1; }
            resume_path = argv[i];
        } else if (arg == "--data" && i + 1 < argc) {
            data_path = argv[++i];
        } else if (arg == "--max_steps" && i + 1 < argc) {
            max_steps = std::stoi(argv[++i]);
        } else if (arg == "--batch_size" && i + 1 < argc) {
            batch_size = std::stoi(argv[++i]);
        } else if (arg == "--block_size" && i + 1 < argc) {
            block_size = std::stoi(argv[++i]);
        } else if (arg == "--n_layer" && i + 1 < argc) {
            n_layer = std::stoi(argv[++i]);
        } else if (arg == "--n_head" && i + 1 < argc) {
            n_head = std::stoi(argv[++i]);
        } else if (arg == "--n_embd" && i + 1 < argc) {
            n_embd = std::stoi(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = std::stoi(argv[++i]);
        }
    }
    
    if (precision != "auto" && device != "cuda") {
        std::cerr << "--precision requires --device cuda\n";
        return 1;
    }
    if (!resume_path.empty() && device != "cuda") {
        std::cerr << "--resume requires --device cuda\n";
        return 1;
    }
    if (device == "cuda") {
#ifndef TINYNANOGPT_CUDA
        std::cerr << "Build with make cuda-train and run build/cuda/train --device cuda\n";
        return 1;
#endif
    } else if (!matrix_backend::configure(device)) return 1;

    if (max_steps < 0 || batch_size < 1 || block_size < 1 || n_layer < 0 ||
        n_head < 1 || n_embd < 1 || n_embd % n_head != 0) {
        std::cerr << "Invalid training dimensions" << std::endl;
        return 1;
    }

    // Set random seed
    std::srand(seed);
    
    std::cout << "Loading data from " << data_path << std::endl;
    auto [tokens, stoi, itos, vocab_size] = utils::load_data(data_path);
    std::cout << "Dataset: " << tokens.size() << " tokens, vocab size: " << vocab_size << std::endl;
    
    if (tokens.size() <= static_cast<size_t>(block_size)) {
        std::cerr << "Training data needs at least block_size + 1 bytes" << std::endl;
        return 1;
    }

    // Create model configuration
    GPTConfig config;
    config.vocab_size = vocab_size;
    config.block_size = block_size;
    config.n_layer = n_layer;
    config.n_head = n_head;
    config.n_embd = n_embd;
    
    // Create model
    GPT model(config);
    std::cout << "Model: " << n_layer << "L/" << n_head << "H/" << n_embd << "D, "
              << std::fixed << std::setprecision(1) 
              << (static_cast<double>(model.wte_weight.data.size() + 
                                          model.wpe_weight.data.size() +
                                          // Rough estimate of params in blocks
                                          n_layer * (4 * n_embd * n_embd +  // attn
                                               2 * n_embd +               // attn bias
                                               8 * n_embd * n_embd +      // mlp
                                               2 * 4 * n_embd) +          // mlp bias
                                          n_embd + n_embd) / 1e6) 
              << "M params" << std::endl;
    
    // Create optimizer
    AdamW optimizer(learning_rate);
    
    // Initialize optimizer with model parameters
    auto params = model_parameters(model);
    
#ifdef TINYNANOGPT_CUDA
    if (device == "cuda") try {
        int start_step = 0;
        std::ifstream resume;
        if (!resume_path.empty()) {
            try {
                resume.exceptions(std::ios::failbit | std::ios::badbit);
                resume.open(resume_path, std::ios::binary);
                start_step = load_training_weights(model, stoi, resume);
            } catch (const std::exception& e) {
                std::cerr << "Cannot load " << resume_path << ": " << e.what() << '\n';
                return 1;
            }
            if (max_steps <= start_step) {
                std::cerr << "--max_steps must exceed the saved step\n";
                return 1;
            }
        }
        const int64_t batches_per_pass = (static_cast<int64_t>(tokens.size()) - block_size + batch_size - 1) / batch_size;
        CudaTrainer gpu(model, params, tokens, (start_step % batches_per_pass) * batch_size, precision);
        if (resume.is_open()) {
            try {
                bool restored = gpu.load_optimizer(resume, start_step);
                std::cout << "Continuing from step " << start_step
                          << (restored ? " with restored AdamW state\n" : " with fresh AdamW moments (legacy checkpoint)\n");
                resume.close();
            } catch (const std::exception& e) {
                std::cerr << "Cannot restore optimizer from " << resume_path << ": " << e.what() << '\n';
                return 1;
            }
        }
        auto save_gpu = [&](const std::string& path) {
            gpu.copy_to_host();
            return save_checkpoint(model, optimizer, stoi, path,
                                   [&](std::ostream& out) { gpu.save_optimizer(out); });
        };
        LossLog log;
        auto started = std::chrono::steady_clock::now();
        for (int step = start_step; step < max_steps; ++step) {
            optimizer.learning_rate = get_lr(step, warmup_steps, max_steps, learning_rate, learning_rate * 0.1f);
            auto loss = gpu.step(batch_size, optimizer.learning_rate);
            optimizer.t = step + 1;
            if (step % 100 == 0 || step + 1 == max_steps) {
                float value = loss.item<float>(); // synchronize before reporting throughput
                double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                log.add(step, value);
                std::cout << "CUDA step " << step + 1 << "/" << max_steps << " loss " << value
                          << " tokens/s " << (double(step + 1 - start_step) * batch_size * block_size / seconds) << std::endl;
            }
            if (optimizer.t % 1000 == 0) {
                if (!save_gpu("checkpoint_" + std::to_string(optimizer.t) + ".bin")) return 1;
            }
        }
        if (!save_gpu("checkpoint_final.bin")) return 1;
        log.save("loss_log.json");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "CUDA training failed: " << e.what() << '\n';
        return 1;
    }
#endif
    optimizer.init(params);
    
    // Training loop
    LossLog loss_log;
    Gradients grads;
    int token_idx = 0;  // Position in token stream for batch generation
    
    std::cout << "Starting training for " << max_steps << " steps..." << std::endl;
    
    for (int step = 0; step < max_steps; step++) {
        // Get batch
        auto batch = utils::get_batch(tokens, block_size, batch_size, token_idx);
        std::vector<int>& x_flat = batch.first;
        std::vector<int>& y_flat = batch.second;
        
        // Update token index for next batch
        token_idx += batch_size;
        if (token_idx > static_cast<int>(tokens.size()) - block_size - 1) {
            token_idx = 0;  // Reset to beginning
        }
        
        // Convert to tensors
        Tensor x({batch_size, block_size});
        Tensor y({batch_size, block_size});
        for (int i = 0; i < batch_size * block_size; i++) {
            x.data[i] = static_cast<float>(x_flat[i]);
            y.data[i] = static_cast<float>(y_flat[i]);
        }
        
        const float loss = model.loss_and_gradients(x, y, grads);

        // Update learning rate
        float lr = get_lr(step, warmup_steps, max_steps, learning_rate, learning_rate * 0.1f);
        optimizer.learning_rate = lr;
        
        // Clip gradients (simplified)
        float max_norm = 1.0f;
        float total_norm = 0.0f;
        for (const Tensor* param : params) {
            for (float g : grads.at(param).data) {
                total_norm += g * g;
            }
        }
        total_norm = std::sqrt(total_norm);
        float clip_coef = max_norm / (total_norm + 1e-6f);
        if (clip_coef < 1.0f) {
            for (const Tensor* param : params) {
                for (float& g : grads.at(param).data) {
                    g *= clip_coef;
                }
            }
        }
        
        // Optimizer step
        optimizer.step(params, grads);
        
        // Logging
        if (step % 100 == 0) {
            loss_log.add(step, loss);
            print_progress(step, max_steps, loss, lr, "Training");

            // Generate sample
            if (step > 0) {
                // In our simple model, we don't have train/eval modes, so just use it directly
                std::string sample = generate(model, "To be or not", stoi, itos, 100, 0.8f, 40, seed + step);
                std::cout << "\n--- Sample ---\n" << sample << "\n--- End sample ---\n";
            }
            std::cout << std::endl;
            if (step == 0) matrix_backend::report_metal_usage("after first step");
        }
        
        // Save checkpoint
        if (optimizer.t % 1000 == 0) {
            std::string checkpoint_file = checkpoint_dir + "checkpoint_" + std::to_string(optimizer.t) + ".bin";
            if (!save_checkpoint(model, optimizer, stoi, checkpoint_file)) return 1;
        }
    }
    
    // Save final checkpoint
    std::string final_checkpoint = checkpoint_dir + "checkpoint_final.bin";
    if (!save_checkpoint(model, optimizer, stoi, final_checkpoint)) return 1;
    
    // Save loss log
    std::string loss_log_file = checkpoint_dir + "loss_log.json";
    loss_log.save(loss_log_file);
    
    matrix_backend::report_metal_usage("total");
    std::cout << "Training completed!" << std::endl;
    return 0;
}
