#pragma once

#include "model.h"
#include "cuda_precision.h"
#include <dlfcn.h>
#include <ATen/ATen.h>
#include <ATen/autocast_mode.h>
#include <torch/optim/adamw.h>
#include <torch/nn/utils/clip_grad.h>

// Keep the CPU model as the checkpoint representation. Device parameters stay
// resident across steps, including the shared embedding/output weight.
class CudaModel {
protected:
    GPT& model;
    std::unordered_map<Tensor*, at::Tensor> weights;
    std::vector<at::Tensor> parameters;

    at::ScalarType compute = at::kFloat;

    // CUDA autocast keeps the FP32 leaves (and their gradients) intact while
    // caching safe lower-precision projection casts within one update.
    class AutocastGuard {
        bool enabled;
        bool cache_enabled;
        at::ScalarType dtype;
    public:
        explicit AutocastGuard(at::ScalarType requested_compute) : compute(requested_compute) {
            if (compute == at::kFloat) return;
            enabled = at::autocast::is_autocast_enabled(at::kCUDA);
            cache_enabled = at::autocast::is_autocast_cache_enabled();
            dtype = at::autocast::get_autocast_dtype(at::kCUDA);
            at::autocast::increment_nesting();
            at::autocast::set_autocast_cache_enabled(true);
            at::autocast::set_autocast_dtype(at::kCUDA, compute);
            at::autocast::set_autocast_enabled(at::kCUDA, true);
        }
        ~AutocastGuard() {
            if (compute == at::kFloat) return;
            at::autocast::set_autocast_enabled(at::kCUDA, enabled);
            at::autocast::set_autocast_dtype(at::kCUDA, dtype);
            at::autocast::set_autocast_cache_enabled(cache_enabled);
            if (at::autocast::decrement_nesting() == 0) at::autocast::clear_cache();
        }
    private:
        at::ScalarType compute = at::kFloat;
    };

    at::Tensor linear(const at::Tensor& x, Tensor& w, Tensor& b) {
        // The host representation stores projection weights as [in, out].
        // addmm accepts that layout directly, so CUDA autocast can recognize
        // the FP32 leaf as cacheable instead of receiving a transposed view.
        auto shape = x.sizes().vec();
        shape.back() = weights.at(&w).size(1);
        return at::addmm(weights.at(&b), x.flatten(0, -2), weights.at(&w)).reshape(shape);
    }
    at::Tensor norm(const at::Tensor& x, Tensor& w, Tensor& b) {
        return at::layer_norm(x, {model.config.n_embd}, weights.at(&w), weights.at(&b));
    }
    at::Tensor logits(const at::Tensor& ids) {
        const auto& cfg = model.config;
        auto x = at::embedding(weights.at(&model.wte_weight), ids)
            + weights.at(&model.wpe_weight).narrow(0, 0, ids.size(1));
        for (auto& block : model.blocks) {
            auto& a = block.attn;
            auto normalized = norm(x, block.ln_1_weight, block.ln_1_bias);
            auto qkv = linear(normalized, a.c_attn_weight, a.c_attn_bias)
                .reshape({ids.size(0), ids.size(1), 3, cfg.n_head, cfg.n_embd / cfg.n_head})
                .permute({2, 0, 3, 1, 4});
            auto context = at::scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], {}, 0.0, true)
                .transpose(1, 2).reshape_as(x);
            x = x + linear(context, a.c_proj_weight, a.c_proj_bias);
            auto& m = block.mlp;
            normalized = norm(x, block.ln_2_weight, block.ln_2_bias);
            auto hidden = at::gelu(linear(normalized, m.c_fc_weight, m.c_fc_bias));
            x = x + linear(hidden, m.c_proj_weight, m.c_proj_bias);
        }
        auto final_norm = norm(x, model.ln_f_weight, model.ln_f_bias);
        return at::linear(final_norm, weights.at(&model.wte_weight));
    }
public:
    CudaModel(GPT& host, const std::vector<Tensor*>& params, bool training = false)
        : model(host) {
        at::globalContext().setFloat32MatmulPrecision("high");
        for (auto* p : params) {
            auto value = at::from_blob(p->data.data(), p->dims, at::kFloat).to(at::kCUDA);
            value.set_requires_grad(training);
            weights.emplace(p, value);
            parameters.push_back(value);
        }
    }

    std::vector<int64_t> sample(const std::vector<int64_t>& prompt, int count,
                                float temperature, int top_k, int seed) {
        at::NoGradGuard guard;
        AutocastGuard autocast(compute);
        if (seed >= 0) at::manual_seed(seed);
        auto ids = at::tensor(prompt, at::kLong).to(at::kCUDA).unsqueeze(0);
        for (int i = 0; i < count; ++i) {
            int64_t length = std::min<int64_t>(ids.size(1), model.config.block_size);
            auto context = ids.narrow(1, ids.size(1) - length, length);
            auto scores = logits(context).select(1, length - 1) / temperature;
            if (top_k > 0 && top_k < scores.size(1)) {
                auto cutoff = std::get<0>(scores.topk(top_k)).select(1, top_k - 1);
                scores.masked_fill_(scores < cutoff, -std::numeric_limits<float>::infinity());
            }
            ids = at::cat({ids, at::multinomial(scores.softmax(-1), 1)}, 1);
        }
        auto host = ids.cpu().contiguous();
        return {host.data_ptr<int64_t>(), host.data_ptr<int64_t>() + host.numel()};
    }
};

class CudaTrainer : public CudaModel {
    at::Tensor corpus, positions;
    std::unique_ptr<torch::optim::AdamW> adam;
    int64_t cursor = 0;
    mixed::LossScale scale;

    // The LibTorch wheel build doesn't require CUDA toolkit headers. Query
    // the already initialized driver using the visible LibTorch device index.
    void configure_precision(const std::string& requested) {
        std::unique_ptr<void, decltype(&dlclose)> driver(dlopen("libcuda.so.1", RTLD_NOW), dlclose);
        if (!driver) throw std::runtime_error("Cannot open NVIDIA CUDA driver");
        auto get_device = reinterpret_cast<int (*)(int*, int)>(
            dlsym(driver.get(), "cuDeviceGet"));
        auto capability = reinterpret_cast<int (*)(int*, int*, int)>(
            dlsym(driver.get(), "cuDeviceComputeCapability"));
        int device, major, minor;
        if (!get_device || !capability ||
            get_device(&device, parameters.front().get_device()) != 0 ||
            capability(&major, &minor, device) != 0)
            throw std::runtime_error("Cannot query CUDA compute capability");
        auto mode = mixed::select(requested, major, minor);
        if (mode == mixed::Precision::bf16) compute = at::kBFloat16;
        if (mode == mixed::Precision::fp16) compute = at::kHalf;
        if (requested == "fp32") at::globalContext().setFloat32MatmulPrecision("highest");
        std::cout << "CUDA compute capability " << major << "." << minor << " precision "
                  << (compute == at::kHalf ? "fp16" : compute == at::kBFloat16 ? "bf16" : "fp32")
                  << std::endl;
    }
public:
    CudaTrainer(GPT& host, const std::vector<Tensor*>& params, const std::vector<int>& tokens, int64_t start, const std::string& precision)
        : CudaModel(host, params, true), cursor(start) {
        configure_precision(precision);
        adam = std::make_unique<torch::optim::AdamW>(parameters, torch::optim::AdamWOptions(0.001));
        corpus = at::tensor(tokens, at::kInt).to(at::Device(at::kCUDA), at::kLong);
        positions = at::arange(model.config.block_size + 1, corpus.options());
    }

    at::Tensor step(int batch, float lr) {
        // Retry an overflowing update without advancing Adam, data or schedule.
        for (;;) {
            auto loss = accumulate(batch);
            if (compute == at::kHalf) {
                at::NoGradGuard guard;
                for (auto& p : parameters)
                    if (p.grad().defined()) p.grad().mul_(1.0f / scale.value);
            }
            const double norm = torch::nn::utils::clip_grad_norm_(parameters, 1.0);
            const auto precision = compute == at::kHalf ? mixed::Precision::fp16 :
                                   compute == at::kBFloat16 ? mixed::Precision::bf16 :
                                   mixed::Precision::fp32;
            if (mixed::retry_nonfinite(precision, loss.item<float>(), norm)) {
                scale.overflow();
                std::cerr << "Retrying batch with FP16 loss scale " << scale.value << std::endl;
                continue;
            }
            adam->param_groups()[0].options().set_lr(lr);
            adam->step();
            if (compute == at::kHalf) scale.success();
            cursor += batch;
            if (cursor > corpus.numel() - positions.numel()) cursor = 0;
            return loss;
        }
    }

private:
    at::Tensor accumulate(int batch) {
        adam->zero_grad();
        AutocastGuard autocast(compute);
        const int64_t last = corpus.numel() - positions.numel();
        auto total = at::zeros({}, weights.at(&model.wte_weight).options().requires_grad(false));
        // Accumulation bounds activation memory while preserving the batch mean.
        for (int offset = 0; offset < batch; offset += 8) {
            int count = std::min(8, batch - offset);
            auto starts = at::arange(cursor + offset, cursor + offset + count, corpus.options());
            starts.masked_fill_(starts > last, 0);
            auto indices = starts.unsqueeze(1) + positions;
            auto window = corpus.index_select(0, indices.flatten()).reshape_as(indices);
            auto scores = logits(window.slice(1, 0, model.config.block_size));
            auto targets = window.slice(1, 1).reshape({-1});
            auto loss = at::cross_entropy_loss(scores.flatten(0, 1), targets) * (double(count) / batch);
            if (compute == at::kHalf) (loss * scale.value).backward();
            else loss.backward();
            total += loss.detach();
        }
        return total;
    }
public:
    void copy_to_host() {
        for (auto& [host, device] : weights) {
            at::from_blob(host->data.data(), host->dims, at::kFloat).copy_(device.detach());
        }
    }

    // Versioned trailer after the generator-compatible weights and vocabulary.
    // Persist each parameter's own Adam age: a legacy weight import starts
    // that age at zero even if its global training step is much larger.
    void save_optimizer(std::ostream& out) const {
        out.write("TNGAdam1", 8);
        out.write(reinterpret_cast<const char*>(&cursor), sizeof(cursor));
        for (const auto& p : parameters) {
            const auto entry = adam->state().find(p.unsafeGetTensorImpl());
            const auto* state = entry == adam->state().end() ? nullptr :
                &static_cast<const torch::optim::AdamWParamState&>(*entry->second);
            int64_t age = state ? state->step() : 0;
            out.write(reinterpret_cast<const char*>(&age), sizeof(age));
            if (age == 0) continue;
            for (const auto& moment : {state->exp_avg(), state->exp_avg_sq()}) {
                auto host = moment.cpu().contiguous();
                out.write(reinterpret_cast<const char*>(host.data_ptr<float>()), host.numel() * sizeof(float));
            }
        }
        if (compute == at::kHalf) {
            out.write("TNGScal1", 8);
            out.write(reinterpret_cast<const char*>(&scale.value), sizeof(scale.value));
            out.write(reinterpret_cast<const char*>(&scale.successes), sizeof(scale.successes));
        }
    }

    bool load_optimizer(std::istream& in, int completed) {
        if (in.peek() == std::char_traits<char>::eof()) return false;
        char tag[8];
        in.read(tag, sizeof(tag));
        if (std::string(tag, sizeof(tag)) != "TNGAdam1") throw std::runtime_error("Unknown optimizer trailer");
        in.read(reinterpret_cast<char*>(&cursor), sizeof(cursor));
        if (cursor < 0 || cursor > corpus.numel() - positions.numel()) throw std::runtime_error("Invalid saved cursor");
        for (const auto& p : parameters) {
            int64_t age;
            in.read(reinterpret_cast<char*>(&age), sizeof(age));
            if (age < 0 || age > completed) throw std::runtime_error("Invalid AdamW update count");
            if (age == 0) continue;
            auto read_moment = [&]() {
                auto host = at::empty(p.sizes(), at::kFloat);
                in.read(reinterpret_cast<char*>(host.data_ptr<float>()), host.numel() * sizeof(float));
                return host.to(p.device());
            };
            auto state = std::make_unique<torch::optim::AdamWParamState>();
            state->step(age);
            state->exp_avg(read_moment());
            state->exp_avg_sq(read_moment());
            adam->state()[p.unsafeGetTensorImpl()] = std::move(state);
        }
        // Legacy and FP32/BF16 files end immediately after AdamW.
        if (in.peek() != std::char_traits<char>::eof()) {
            in.read(tag, sizeof(tag));
            if (std::string(tag, sizeof(tag)) != "TNGScal1") throw std::runtime_error("Unknown scaler trailer");
            in.read(reinterpret_cast<char*>(&scale.value), sizeof(scale.value));
            in.read(reinterpret_cast<char*>(&scale.successes), sizeof(scale.successes));
            if (!(scale.value >= 1.0f / 65536 && scale.value <= 16777216.0f) ||
                scale.successes < 0 || scale.successes >= 2000)
                throw std::runtime_error("Invalid FP16 scaler state");
        }
        return true;
    }
};
