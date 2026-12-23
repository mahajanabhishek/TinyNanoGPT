#include "../cuda_precision.h"
#include <cassert>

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
    LossScale scale;
    scale.success();
    scale.overflow();
    assert(scale.value == 32768 && scale.successes == 0);
    for (int i = 0; i < 2000; ++i) scale.success();
    assert(scale.value == 65536 && scale.successes == 0);
}
