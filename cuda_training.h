#pragma once

#include "model.h"
#include <ATen/ATen.h>
#include <torch/optim/adamw.h>
#include <torch/nn/utils/clip_grad.h>

// Keep the CPU model as the checkpoint representation. Device parameters stay
// resident across steps, including the shared embedding/output weight.
class CudaTrainer {
    GPT& model;
    std::unordered_map<Tensor*, at::Tensor> weights;
    std::vector<at::Tensor> parameters;
    at::Tensor corpus, positions;
    std::unique_ptr<torch::optim::AdamW> adam;
    int64_t cursor = 0;

    at::Tensor linear(const at::Tensor& x, Tensor& w, Tensor& b) {
        return at::linear(x, weights.at(&w).t(), weights.at(&b));
    }
    at::Tensor norm(const at::Tensor& x, Tensor& w, Tensor& b) {
        return at::layer_norm(x, {model.config.n_embd}, weights.at(&w), weights.at(&b));
    }
    at::Tensor logits(const at::Tensor& ids) {
        const auto& cfg = model.config;
        auto x = at::embedding(weights.at(&model.wte_weight), ids) + weights.at(&model.wpe_weight);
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
        return at::linear(norm(x, model.ln_f_weight, model.ln_f_bias), weights.at(&model.wte_weight));
    }
public:
    CudaTrainer(GPT& host, const std::vector<Tensor*>& params, const std::vector<int>& tokens)
        : model(host) {
        at::globalContext().setFloat32MatmulPrecision("high");
        for (auto* p : params) {
            auto value = at::from_blob(p->data.data(), p->dims, at::kFloat).to(at::kCUDA);
            value.set_requires_grad(true);
            weights.emplace(p, value);
            parameters.push_back(value);
        }
        adam = std::make_unique<torch::optim::AdamW>(parameters, torch::optim::AdamWOptions(0.001));
        corpus = at::tensor(tokens, at::kInt).to(at::Device(at::kCUDA), at::kLong);
        positions = at::arange(model.config.block_size + 1, corpus.options());
    }

    at::Tensor step(int batch, float lr) {
        adam->zero_grad();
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
            loss.backward();
            total += loss.detach();
        }
        cursor += batch;
        if (cursor > last) cursor = 0;
        torch::nn::utils::clip_grad_norm_(parameters, 1.0);
        adam->param_groups()[0].options().set_lr(lr);
        adam->step();
        return total;
    }
    void copy_to_host() {
        for (auto& [host, device] : weights) {
            at::from_blob(host->data.data(), host->dims, at::kFloat).copy_(device.detach());
        }
    }
};
