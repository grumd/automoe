#pragma once

#include "gguf/quant.h"
#include "kernels/quant/quant_codebooks.cuh"
#include "kernels/quant/quant_types.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

namespace am::kernels::cpu_detail {

using GemmFn = void (*)(const uint8_t* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin, int64_t row_end,
                        const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride);

struct CpuQuantOps {
#define AM_CPU_OP_FIELD_(name) GemmFn name = nullptr;
    AM_CPU_QUANT_TYPES(AM_CPU_OP_FIELD_)
#undef AM_CPU_OP_FIELD_
};

const CpuQuantOps& ops_scalar();
#if defined(__x86_64__) || defined(_M_X64)
const CpuQuantOps& ops_avx2();
const CpuQuantOps& ops_avx512();
const CpuQuantOps& ops_avx512_vnni();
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

// 0.5 * ue4m3(x): matches ggml's ggml_ue4m3_to_fp32(x), which with doubled E2M1 values (kMxfp4Values) gives the
// stored value. 0x00 and NaN (0x7F / 0xFF) decode to 0.0f.
inline float ue4m3_to_fp32_half_scalar(uint8_t x) {
    static constexpr auto kLut = [] {
        std::array<float, 128> t{};
        for (int i = 1; i < 127; ++i) {
            const int exp = (i >> 3) & 0xF;
            const int man = i & 0x7;
            if (exp == 0) {
                t[size_t(i)] = float(man) * (1.0f / 1024.0f);
            } else {
                const uint32_t bits = (uint32_t(exp + 119) << 23) | (uint32_t(man) << 20);
                t[size_t(i)] = std::bit_cast<float>(bits);
            }
        }
        return t;
    }();
    return kLut[x & 0x7Fu];
}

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

inline uint64_t load_u64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Expands eight 7-bit ksigns indices (four in low 28 bits of a_lo, four in a_hi) into 8 parity-completed sign bytes.
inline uint64_t expand_ksigns_8_u64(uint32_t a_lo, uint32_t a_hi) {
    const uint64_t raw = uint64_t(a_lo & 0x0FFFFFFFu) | (uint64_t(a_hi & 0x0FFFFFFFu) << 32);
    const uint64_t b = (raw & 0x0000007F0000007Full) | ((raw & 0x00003F8000003F80ull) << 1) |
                       ((raw & 0x001FC000001FC000ull) << 2) | ((raw & 0x0FE000000FE00000ull) << 3);
    uint64_t p = b ^ (b >> 4);
    p ^= (p >> 2);
    p ^= (p >> 1);
    return b | ((p & 0x0101010101010101ull) << 7);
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

// Unpacks Q3_K's 16 6-bit scales (biased by 32) into signed int8 values.
inline void unpack_scales_q3_k(const uint8_t* scales, int8_t out[16]) {
    const uint32_t a0 = load_u32(scales + 0);
    const uint32_t a1 = load_u32(scales + 4);
    const uint32_t tmp = load_u32(scales + 8);
    constexpr uint32_t km1 = 0x03030303u;
    constexpr uint32_t km2 = 0x0f0f0f0fu;
    uint32_t words[4] = {
        (a0 & km2) | (((tmp >> 0) & km1) << 4),
        (a1 & km2) | (((tmp >> 2) & km1) << 4),
        ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4),
        ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4),
    };
    uint8_t raw[16];
    std::memcpy(raw, words, 16);
    for (int i = 0; i < 16; ++i)
        out[i] = int8_t(int(raw[i]) - 32);
}

// Expands a 7-bit sign mask to 8 bits (bit 7 is the parity of bits 0..6).
inline uint8_t unpack_ksigns_byte(uint8_t v7) {
    v7 &= 0x7Fu;
    return uint8_t(v7 | ((std::popcount(unsigned(v7)) & 1u) << 7));
}

inline void apply_signs_4(uint32_t grid4, uint8_t sign_bits, int8_t* dst) {
    for (int i = 0; i < 4; ++i) {
        const int v = int((grid4 >> (8 * i)) & 0xFFu);
        dst[i] = int8_t((sign_bits & (1u << i)) ? -v : v);
    }
}

inline void apply_signs_8(uint64_t grid8, uint8_t sign_bits, int8_t* dst) {
    for (int i = 0; i < 8; ++i) {
        const int v = int((grid8 >> (8 * i)) & 0xFFu);
        dst[i] = int8_t((sign_bits & (1u << i)) ? -v : v);
    }
}

// Decodes one 32-value IQ3_XXS sub-block into signed int8 quants (scaled by d * (2*ls + 1) / 4).
inline void decode_iq3_xxs_subblock(const uint8_t* qs8, uint32_t aux32, int8_t out[32]) {
    for (int l = 0; l < 4; ++l) {
        const uint8_t signs = unpack_ksigns_byte(uint8_t(aux32 >> (7 * l)));
        apply_signs_4(iq3xxs_grid[qs8[2 * l + 0]], signs, out + 8 * l);
        apply_signs_4(iq3xxs_grid[qs8[2 * l + 1]], uint8_t(signs >> 4), out + 8 * l + 4);
    }
}

// Decodes one 32-value IQ3_S sub-block into signed int8 quants (scaled by d * (1 + 2*ls)).
inline void decode_iq3_s_subblock(const uint8_t* qs8, uint8_t qh, const uint8_t* signs4, int8_t out[32]) {
    for (int l = 0; l < 4; ++l) {
        const uint32_t g0 = iq3s_grid[qs8[2 * l + 0] | (((qh >> (2 * l + 0)) & 1u) << 8)];
        const uint32_t g1 = iq3s_grid[qs8[2 * l + 1] | (((qh >> (2 * l + 1)) & 1u) << 8)];
        const uint8_t s = signs4[l];
        apply_signs_4(g0, s, out + 8 * l);
        apply_signs_4(g1, uint8_t(s >> 4), out + 8 * l + 4);
    }
}

// Decodes one 32-value IQ2_XXS sub-block into signed int8 quants (scaled by d * (2*ls + 1) / 8).
inline void decode_iq2_xxs_subblock(const uint8_t* qs4, uint32_t aux32, int8_t out[32]) {
    for (int l = 0; l < 4; ++l) {
        const uint8_t signs = unpack_ksigns_byte(uint8_t(aux32 >> (7 * l)));
        apply_signs_8(iq2xxs_grid[qs4[l]], signs, out + 8 * l);
    }
}

// Decodes one 32-value IQ2_XS sub-block into signed int8 quants (two 16-value halves scaled by d * (2*ls + 1) / 8).
inline void decode_iq2_xs_subblock(const uint16_t* qs4, int8_t out[32]) {
    for (int l = 0; l < 4; ++l) {
        const uint16_t q = qs4[l];
        const uint8_t signs = unpack_ksigns_byte(uint8_t(q >> 9));
        apply_signs_8(iq2xs_grid[q & 0x1FFu], signs, out + 8 * l);
    }
}

// Decodes one 32-value IQ2_S sub-block into signed int8 quants (two 16-value halves scaled by d * (2*ls + 1) / 8).
inline void decode_iq2_s_subblock(const uint8_t* qs4, uint8_t qh, const uint8_t* signs4, int8_t out[32]) {
    for (int l = 0; l < 4; ++l) {
        const uint32_t idx = uint32_t(qs4[l]) | (((uint32_t(qh) >> (2 * l)) & 3u) << 8);
        apply_signs_8(iq2s_grid[idx], signs4[l], out + 8 * l);
    }
}

// Decodes 8 values (each in 0..2) from iq1s_grid_gpu[idx].
inline void decode_iq1_group8(uint32_t idx, uint8_t out[8]) {
    const uint32_t g = iq1s_grid_gpu[idx];
    for (int i = 0; i < 4; ++i) {
        const uint8_t b = uint8_t((g >> (8 * i)) & 0xFFu);
        out[i] = uint8_t(b & 0x0Fu);
        out[i + 4] = uint8_t(b >> 4);
    }
}

} // namespace am::kernels::cpu_detail
