#include "../cuda_precision.h"
#include <cassert>
#include <limits>

int main() {
    using namespace mixed;
    assert(select("auto", 7, 5) == Precision::fp16); // T4
    assert(select("auto", 8, 6) == Precision::bf16); // RTX 3070 Laptop
    assert(select("auto", 6, 0) == Precision::fp32);
    assert(select("fp32", 8, 6) == Precision::fp32);
    assert(select("fp16", 8, 6) == Precision::fp16);
    for (auto invalid : {"bf16", "bad"}) {
        try { select(invalid, 7, 5); assert(false); }
        catch (const std::invalid_argument&) {}
    }
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const auto inf = std::numeric_limits<double>::infinity();
    for (auto mode : {Precision::fp32, Precision::bf16, Precision::fp16}) {
        assert(!retry_nonfinite(mode, 1.0f, 1.0));
        for (auto input : {0, 1}) {
            try {
                bool retry = retry_nonfinite(mode, input == 0 ? nan : 1.0f,
                                              input == 1 ? inf : 1.0);
                assert(mode == Precision::fp16 && retry);
            } catch (const std::runtime_error&) {
                assert(mode != Precision::fp16);
            }
        }
    }
    LossScale scale;
    scale.success();
    scale.overflow();
    assert(scale.value == 32768 && scale.successes == 0);
    for (int i = 0; i < 2000; ++i) scale.success();
    assert(scale.value == 65536 && scale.successes == 0);
}
