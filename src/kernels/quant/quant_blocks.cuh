#pragma once

// GGML block struct layouts for all supported GPU quantized types (copied from llama.cpp ggml-common.h).

#include "gguf/quant.h"

#include <cstdint>
#include <cuda_fp16.h>

namespace am::kernels {

// ---------------------------------------------------------------------------------------------------------------------
// Blocks (GGUF layout)

#define QK_K 256
#define K_SCALE_SIZE 12

#define QK8_0 32
#define QR8_0 1
#define QI8_0 (QK8_0 / (4 * QR8_0))
#define QK1_0 128
#define QR1_0 1
#define QI1_0 (QK1_0 / 32)
#define QK2_0 64
#define QR2_0 1
#define QI2_0 (QK2_0 / 32)
#define QK4_0 32
#define QR4_0 2
#define QI4_0 (QK4_0 / (4 * QR4_0))
#define QK4_1 32
#define QR4_1 2
#define QI4_1 (QK4_1 / (4 * QR4_1))
#define QK8_1 32
#define QR8_1 1
#define QI8_1 (QK8_1 / (4 * QR8_1))
#define QR2_K 4
#define QI2_K (QK_K / (4 * QR2_K))
#define QR3_K 4
#define QI3_K (QK_K / (4 * QR3_K))
#define QR4_K 2
#define QI4_K (QK_K / (4 * QR4_K))
#define QR5_K 2
#define QI5_K (QK_K / (4 * QR5_K))
#define QR6_K 2
#define QI6_K (QK_K / (4 * QR6_K))
#define QK4_NL 32
#define QR4_NL 2
#define QI4_NL (QK4_NL / (4 * QR4_NL))
#define QR4_XS 2
#define QI4_XS (QK_K / (4 * QR4_XS))
#define QR2_XXS 4
#define QI2_XXS (QK_K / (4 * QR2_XXS))
#define QR2_XS 4
#define QI2_XS (QK_K / (4 * QR2_XS))
#define QR2_S 4
#define QI2_S (QK_K / (4 * QR2_S))
#define QR3_XXS 4
#define QI3_XXS (QK_K / (4 * QR3_XXS))
#define QR3_S 4
#define QI3_S (QK_K / (4 * QR3_S))
#define QR1_S 8
#define QI1_S (QK_K / (4 * QR1_S))
#define QR1_M 8
#define QI1_M (QK_K / (4 * QR1_M))
#define NGRID_IQ1S 2048
#define IQ1S_DELTA 0.125f
#define IQ1M_DELTA 0.125f
#define QK5_0 32
#define QR5_0 2
#define QI5_0 (QK5_0 / (4 * QR5_0))
#define QK5_1 32
#define QR5_1 2
#define QI5_1 (QK5_1 / (4 * QR5_1))

// MXFP4 (17 bytes per 32 values): one E8M0 scale byte then 16 bytes of nibbles. Low nibble of qs[j] is value j,
// high nibble is value j + 16; values are E2M1 doubled (kvalues_mxfp4). One scale covers the whole 32-value block,
// so blocks are 17-byte packed and row starts need not be aligned to 4 bytes (e.g. 768 values -> 408 bytes).
#define QK_MXFP4 32
#define QR_MXFP4 2
#define QI_MXFP4 (QK_MXFP4 / (4 * QR_MXFP4))
struct block_mxfp4 {
    uint8_t e; // E8M0 scale exponent (bias 127)
    uint8_t qs[QK_MXFP4 / 2];
};
static_assert(sizeof(block_mxfp4) == 1 + QK_MXFP4 / 2);
static_assert(sizeof(block_mxfp4) == quant_block_bytes(QuantType::MXFP4));

// 0.5 * 2^(e - 127): ggml's GGML_E8M0_TO_FP32_HALF(e), which with the doubled E2M1 table gives the stored value.
static __device__ __forceinline__ float mxfp4_scale_half(uint8_t e) {
    const uint32_t bits = e < 2 ? (0x00200000u << e) : (uint32_t(e - 1) << 23);
    return __uint_as_float(bits);
}

// NVFP4 (36 bytes per 64 values): four UE4M3 scales (one per 16-value sub-block) then 32 bytes of nibbles (8 bytes
// per sub-block). Within sub-block s, low nibble of qs[s*8 + j] is value s*16 + j and high nibble is s*16 + j + 8.
// Every block is 36 = 9 * 4 bytes, so block and row starts are always 4-byte aligned.
#define QK_NVFP4 64
#define QK_NVFP4_SUB 16
#define QR_NVFP4 2
#define QI_NVFP4 (QK_NVFP4 / (4 * QR_NVFP4))
struct block_nvfp4 {
    uint8_t d[QK_NVFP4 / QK_NVFP4_SUB]; // UE4M3 scales (bias 7, 0x7F/0xFF -> 0)
    uint8_t qs[QK_NVFP4 / 2];
};
static_assert(sizeof(block_nvfp4) == (QK_NVFP4 / QK_NVFP4_SUB) + QK_NVFP4 / 2);
static_assert(sizeof(block_nvfp4) == quant_block_bytes(QuantType::NVFP4));

// 0.5 * UE4M3(x), ggml's ggml_cuda_ue4m3_to_fp32(x), which with the doubled E2M1 table gives the stored value. The
// exponent and mantissa in half's place are the value / 256 exactly, subnormals included. The 0x7F -> 0 select is on the
// bits because on the float it compiles to a branch.
static __device__ __forceinline__ float nvfp4_scale_half(uint8_t x) {
    const uint32_t mag = x & 0x7Fu;
    const uint16_t bits = mag == 0x7Fu ? 0 : uint16_t(mag << 7);
    return __half2float(__ushort_as_half(bits)) * 128.0f;
}

struct block_q8_0 {
    half d;
    int8_t qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == sizeof(half) + QK8_0);

// Matmul and gathered: 1-bit values in {-1, +1} (bit 0 -> -d, bit 1 -> +d), 8 elements per byte (ggml's block_q1_0).
struct block_q1_0 {
    half d;
    uint8_t qs[QK1_0 / 8];
};
static_assert(sizeof(block_q1_0) == sizeof(half) + QK1_0 / 8);

// Matmul and gathered: 2-bit values in {-1, 0, +1, +2} (stored code c - 1), 4 elements per byte (ggml's block_q2_0).
struct block_q2_0 {
    half d;
    uint8_t qs[QK2_0 / 4];
};
static_assert(sizeof(block_q2_0) == sizeof(half) + QK2_0 / 4);

// Matmul and gathered: 4-bit values biased by 8, low nibble first (ggml's block_q4_0).
struct block_q4_0 {
    half d;
    uint8_t qs[QK4_0 / 2];
};
static_assert(sizeof(block_q4_0) == sizeof(half) + QK4_0 / 2);

// Matmul and gathered: 4-bit values with scale and min, low nibble first (ggml's block_q4_1).
struct block_q4_1 {
    half2 dm;
    uint8_t qs[QK4_1 / 2];
};
static_assert(sizeof(block_q4_1) == 2 * sizeof(half) + QK4_1 / 2);

// Matmul and gathered (token embeddings): 4-bit indices into kvalues_iq4nl.
struct block_iq4_nl {
    half d;
    uint8_t qs[QK4_NL / 2];
};
static_assert(sizeof(block_iq4_nl) == sizeof(half) + QK4_NL / 2);

// Matmul and routed banks: 4-bit indices into kvalues_iq4nl, one 6-bit scale (biased by 32) per 32 values. The low
// four scale bits of sub-block j are the nibble of scales_l[j / 2], the high two bits 2*j and 2*j + 1 of scales_h.
struct block_iq4_xs {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[QK_K / 64];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_iq4_xs) == sizeof(half) + sizeof(uint16_t) + QK_K / 64 + QK_K / 2);

// Matmul and routed banks: eight 32-value sub-blocks of eight 8-bit grid indices into iq3xxs_grid (the
// values are 3-bit). The 32 bytes
// after the indices hold, per sub-block, four 7-bit sign masks (the eighth sign is their parity) and a 4-bit ls.
struct block_iq3_xxs {
    half d;
    uint8_t qs[3 * QK_K / 8];
};
static_assert(sizeof(block_iq3_xxs) == sizeof(half) + 3 * QK_K / 8);

// Matmul and routed banks: per 32-value sub-block eight 8-bit indices into iq3s_grid (the ninth bit in qh; the
// values are 3-bit), eight
// sign bits in signs and one 4-bit scale ls; d * ls is the scale and the stored quant is 2*L+1.
struct block_iq3_s {
    half d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t signs[QK_K / 8];
    uint8_t scales[QK_K / 64];
};
static_assert(sizeof(block_iq3_s) == sizeof(half) + 13 * (QK_K / 32) + QK_K / 64);

// Matmul and routed banks: eight 32-value sub-blocks of four 8-value grid entries into iq2xxs_grid. Each sub-block is
// eight bytes: the four grid index bytes, then four 7-bit sign masks (the eighth sign is their parity) with the 4-bit
// scale ls in the top of the last byte. The stored quant is L and the sub-block scale is d * (2*ls + 1) / 8.
struct block_iq2_xxs {
    half d;
    uint16_t qs[QK_K / 8];
};
static_assert(sizeof(block_iq2_xxs) == sizeof(half) + QK_K / 8 * sizeof(uint16_t));

// Matmul and routed banks: per 32-value sub-block four 9-bit indices into iq2xs_grid and their four 7-bit sign masks
// packed into the same uint16, then one scale byte per sub-block: the low nibble scales the first 16 values and the
// high nibble the second.
struct block_iq2_xs {
    half d;
    uint16_t qs[QK_K / 8];
    uint8_t scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_xs) == sizeof(half) + QK_K / 8 * sizeof(uint16_t) + QK_K / 32);

// Matmul and routed banks: per 32-value sub-block four 8-bit indices into iq2s_grid (the two high bits in qh) and four
// full sign bytes, then one scale byte per sub-block: the low nibble scales the first 16 values and the high nibble
// the second.
struct block_iq2_s {
    half d;
    uint8_t qs[QK_K / 4];
    uint8_t qh[QK_K / 32];
    uint8_t scales[QK_K / 32];
};
static_assert(sizeof(block_iq2_s) == sizeof(half) + QK_K / 4 + QK_K / 16);

// Matmul and routed banks: per 32-value sub-block four 8-bit low bits of the grid indices in qs and one uint16 in qh:
// the entries' three high bits in bits 0..11, the 3-bit scale (the stored scale is 2*ls + 1) in bits 12..14 and the
// delta sign in bit 15. The codebook values are 0..2 and the stored value is d * (2*ls + 1) * (grid + delta), with
// delta -1 +/- 0.125.
struct block_iq1_s {
    half d;
    uint8_t qs[QK_K / 8];
    uint16_t qh[QK_K / 32];
};
static_assert(sizeof(block_iq1_s) == sizeof(half) + QK_K / 8 + QK_K / 32 * sizeof(uint16_t));

// Matmul and routed banks, no separate d: each of the four uint16 words of scales packs four 3-bit sub-block scales
// in its low 12 bits and one nibble of the fp16 d in bits 12..15; qh holds two 3-bit high index bits and two delta
// sign bits per byte, so the 16-value halves of a 32-value sub-block have their own scale and delta.
struct block_iq1_m {
    uint8_t qs[QK_K / 8];
    uint8_t qh[QK_K / 16];
    uint8_t scales[QK_K / 32];
};
static_assert(sizeof(block_iq1_m) == QK_K / 8 + QK_K / 16 + QK_K / 32);

// block_iq1_m's fp16 scale, assembled from the top nibbles of its four scale words.
union iq1m_scale_t {
    half f16;
    uint16_t u16;
};

// 5-bit quants, the fifth bit in qh: Q5_0 subtracts 16 (gathered PLE + matmuls), Q5_1 adds a min.
struct block_q5_0 {
    half d;
    uint8_t qh[4];
    uint8_t qs[QK5_0 / 2];
};
static_assert(sizeof(block_q5_0) == sizeof(half) + sizeof(uint32_t) + QK5_0 / 2);

struct block_q5_1 {
    half2 dm;
    uint8_t qh[4];
    uint8_t qs[QK5_1 / 2];
};
static_assert(sizeof(block_q5_1) == 2 * sizeof(half) + sizeof(uint32_t) + QK5_1 / 2);


// Activations: d and d * sum(qs).
struct block_q8_1 {
    half2 ds;
    int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_1) == 2 * sizeof(half) + QK8_1);

struct block_q2_K {
    uint8_t scales[QK_K / 16]; // scales and mins, quantized with 4 bits
    uint8_t qs[QK_K / 4];      // quants
    half2 dm;                  // super-block scale for quantized scales and mins
};
static_assert(sizeof(block_q2_K) == 2 * sizeof(half) + QK_K / 16 + QK_K / 4);

struct block_q3_K {
    uint8_t hmask[QK_K / 8]; // quants - high bit
    uint8_t qs[QK_K / 4];    // quants - low 2 bits
    uint8_t scales[12];      // scales, quantized with 6 bits
    half d;                  // super-block scale
};
static_assert(sizeof(block_q3_K) == sizeof(half) + QK_K / 4 + QK_K / 8 + 12);

struct block_q4_K {
    half2 dm; // super-block scale for the quantized scales and mins
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 2 * sizeof(half) + K_SCALE_SIZE + QK_K / 2);

struct block_q5_K {
    half2 dm;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 2 * sizeof(half) + K_SCALE_SIZE + QK_K / 2 + QK_K / 8);

struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    half d;
};
static_assert(sizeof(block_q6_K) == sizeof(half) + QK_K / 16 + 3 * QK_K / 4);


// Verify every block struct layout matches the single GGUF quant geometry table in gguf/quant.h.
static_assert(sizeof(block_q8_0) == quant_block_bytes(QuantType::Q8_0));
static_assert(sizeof(block_q8_1) == quant_block_bytes(QuantType::Q8_1));
static_assert(sizeof(block_q1_0) == quant_block_bytes(QuantType::Q1_0));
static_assert(sizeof(block_q2_0) == quant_block_bytes(QuantType::Q2_0));
static_assert(sizeof(block_q4_0) == quant_block_bytes(QuantType::Q4_0));
static_assert(sizeof(block_q4_1) == quant_block_bytes(QuantType::Q4_1));
static_assert(sizeof(block_q5_0) == quant_block_bytes(QuantType::Q5_0));
static_assert(sizeof(block_q5_1) == quant_block_bytes(QuantType::Q5_1));
static_assert(sizeof(block_q2_K) == quant_block_bytes(QuantType::Q2_K));
static_assert(sizeof(block_q3_K) == quant_block_bytes(QuantType::Q3_K));
static_assert(sizeof(block_q4_K) == quant_block_bytes(QuantType::Q4_K));
static_assert(sizeof(block_q5_K) == quant_block_bytes(QuantType::Q5_K));
static_assert(sizeof(block_q6_K) == quant_block_bytes(QuantType::Q6_K));
static_assert(sizeof(block_iq4_nl) == quant_block_bytes(QuantType::IQ4_NL));
static_assert(sizeof(block_iq4_xs) == quant_block_bytes(QuantType::IQ4_XS));
static_assert(sizeof(block_iq3_xxs) == quant_block_bytes(QuantType::IQ3_XXS));
static_assert(sizeof(block_iq3_s) == quant_block_bytes(QuantType::IQ3_S));
static_assert(sizeof(block_iq2_xxs) == quant_block_bytes(QuantType::IQ2_XXS));
static_assert(sizeof(block_iq2_xs) == quant_block_bytes(QuantType::IQ2_XS));
static_assert(sizeof(block_iq2_s) == quant_block_bytes(QuantType::IQ2_S));
static_assert(sizeof(block_iq1_s) == quant_block_bytes(QuantType::IQ1_S));
static_assert(sizeof(block_iq1_m) == quant_block_bytes(QuantType::IQ1_M));

} // namespace am::kernels
