#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace mixed {
enum class Precision { fp32, fp16, bf16 };

inline Precision select(const std::string& requested, int major, int minor) {
    if (requested == "auto") {
        if (major >= 8) return Precision::bf16;
        if (major == 7 && minor >= 5) return Precision::fp16;
        return Precision::fp32;
    }
    if (requested == "fp32") return Precision::fp32;
    if (requested == "fp16") return Precision::fp16;
    if (requested == "bf16" && major >= 8) return Precision::bf16;
    if (requested == "bf16") throw std::invalid_argument("BF16 requires CUDA compute capability 8.0 or newer");
    throw std::invalid_argument("Expected --precision auto, fp32, fp16 or bf16");
}

// Reject invalid updates before AdamW can change parameters or optimizer state.
inline bool retry_nonfinite(Precision precision, float loss, double grad_norm) {
    if (std::isfinite(loss) && std::isfinite(grad_norm)) return false;
    if (precision == Precision::fp16) return true;
    throw std::runtime_error(precision == Precision::bf16 ?
                             "Non-finite BF16 loss or gradient" :
                             "Non-finite FP32 loss or gradient");
}

struct LossScale {
    float value = 65536;
    int successes = 0;

    void overflow() {
        if (value <= 1.0f / 65536) throw std::runtime_error("Persistent non-finite FP16 gradients");
        value *= 0.5f;
        successes = 0;
    }
    void success() {
        if (++successes == 2000) {
            value = std::min(value * 2, 16777216.0f);
            successes = 0;
        }
    }
};
}
