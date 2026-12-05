#pragma once

// bf16 conversions for test data, rounding as the kernels and ggml do (round to nearest even). Test code only.
#include <bit>
#include <cstdint>
#include <cuda_bf16.h>
#include <vector>

namespace am::test {

inline std::vector<uint16_t> to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> r(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        r[i] = std::bit_cast<uint16_t>(__float2bfloat16_rn(v[i]));
    return r;
}

inline float from_bf16(uint16_t b) {
    return std::bit_cast<float>(uint32_t(b) << 16);
}

} // namespace am::test
