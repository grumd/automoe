#pragma once

#include "gguf/quant.h"

#include <cstdint>
#include <cstring>

namespace am::kernels::cpu_detail {

using GemmFn = void (*)(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride);

struct CpuQuantOps {
    GemmFn q8_0 = nullptr;
    GemmFn q4_k = nullptr;
    GemmFn q5_k = nullptr;
    GemmFn q6_k = nullptr;
    GemmFn q4_0 = nullptr;
    GemmFn q5_1 = nullptr;
    GemmFn bf16 = nullptr; // a float type: the stored values are widened, with no block layout
    GemmFn mxfp4 = nullptr;
};

const CpuQuantOps& ops_scalar();
#if defined(__x86_64__) || defined(_M_X64)
const CpuQuantOps& ops_avx2();
const CpuQuantOps& ops_avx512();
#endif

// Exact IEEE 754 binary16 -> binary32 conversion without hardware F16C (used by scalar fallback).
inline float fp16_to_fp32_scalar(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ggml's GGML_E8M0_TO_FP32_HALF(e) = 0.5 * 2^(e - 127).
inline float e8m0_to_fp32_half_scalar(uint8_t e) {
    const uint32_t bits = e < 2 ? (0x00200000u << e) : (uint32_t(e - 1) << 23);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// MXFP4 E2M1 values doubled (ggml's kvalues_mxfp4), multiplied by e8m0_to_fp32_half_scalar(e).
inline constexpr int8_t kMxfp4Values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

inline uint16_t load_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t load_u32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Exact IEEE 754 bfloat16 -> binary32 conversion: the stored bits are the top half of the float.
inline float bf16_to_fp32_scalar(uint16_t h) {
    const uint32_t bits = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

} // namespace am::kernels::cpu_detail
