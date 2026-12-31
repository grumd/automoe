#pragma once

// Everything the matmul kernels need to know about a weight type, in one place per type (quant_types.h lists them).
// The device functions are ported from llama.cpp c59af87cb (vecdotq.cuh, mmq_tiles.cuh, dequantize.cuh).

#include "kernels/quant/mmq_few_dot.cuh"
#include "kernels/quant/mmq_tiles.cuh"
#include "kernels/quant/quant_types.h"
#include "kernels/quant/vecdotq.cuh"

namespace am::kernels {

template <QuantType type>
struct QuantTraits;

// Members:
//   block, qk, qi: GGUF block, values per block, 32 bit ints of quants per block
//   vdr_mmvq: ints per thread per mmvq vec_dot call
//   ds_layout: how the MMQ activations store their scales (quantize_mmq_q8_1)
//   sram_layout: the shared memory row layout of the MMQ weight tile
//   vec_dot: one mmvq dot product step against q8_1 activations
//   load_tiles, vec_dot_mma: the MMQ tile loader and tile product (int8 tensor cores)
//   few_one_unit, few_nstages, few_tall: the few-row MMQ copies 1 (else up to 2) units of 256 values per stage
//     into a ring of few_nstages stages, and has 32-row tiles if few_tall
//   vec_dot_few: the few-row MMQ product of one unit of 256 values (Ampere+)
//   few_min_tokens: dense matmuls of this many tokens and more (up to 24) take the few-row MMQ on Ampere to
//     Blackwell (ggml_cuda_mmq_few_min_ncols at c59af87cb). Only the types of AM_GPU_FEW_TYPES have a few-row
//     kernel; the others (Q4_0) take mmvq or MMQ at every token count.
// Gather types (AM_GPU_GATHER_TYPES) also have:
//   qr, dequantize: dequantize(x, ib, iqs, v) sets v to the values at iqs and iqs + (qr == 1 ? 1 : qk / 2) of block
//     ib, as fp32 (get_rows)

template <>
struct QuantTraits<QuantType::Q8_0> {
    using block = block_q8_0;
    static constexpr int qk = QK8_0;
    static constexpr int qi = QI8_0;
    static constexpr int vdr_mmvq = VDR_Q8_0_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;
    static_assert(mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0) == mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_1),
                  "IQ1_S loads Q8_0 tiles but the MMA reads the Q8_1 stride");
    static constexpr int qr = QR8_0;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q8_0_q8_1(vx, y, kbx, iqs);
    }
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_q8_0* x = (const block_q8_0*)vx;
        const float d = x[ib].d;
        v.x = x[ib].qs[iqs + 0];
        v.y = x[ib].qs[iqs + 1];
        v.x *= d;
        v.y *= d;
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q8_0<QuantType::Q8_0, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::Q8_0, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 5;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = false;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q8_0<ncg>(x, yf, sum);
    }
};

template <>
struct QuantTraits<QuantType::Q4_0> {
    using block = block_q4_0;
    static constexpr int qk = QK4_0;
    static constexpr int qi = QI4_0;
    static constexpr int vdr_mmvq = VDR_Q4_0_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_DS4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;
    static constexpr int qr = QR4_0;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q4_0_q8_1(vx, y, kbx, iqs);
    }
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_q4_0* x = (const block_q4_0*)vx;
        const float d = x[ib].d;
        const int vui = x[ib].qs[iqs];
        v.x = vui & 0xF;
        v.y = vui >> 4;
        v.x = (v.x - 8.0f) * d;
        v.y = (v.y - 8.0f) * d;
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q4_0<QuantType::Q4_0, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::Q4_0, J, fallback, MMQ_Q8_1_DS_LAYOUT_DS4>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q4_0<ncg>(x, yf, sum);
    }
};

// Matmuls (mmvq, few-row MMQ, and MMQ) and gathered: 4-bit values with scale and min (iqs, iqs + qk/2).
template <>
struct QuantTraits<QuantType::Q4_1> {
    using block = block_q4_1;
    static constexpr int qk = QK4_1;
    static constexpr int qi = QI4_1;
    static constexpr int vdr_mmvq = VDR_Q4_1_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_DS4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_1;
    static constexpr int qr = QR4_1;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q4_1_q8_1(vx, y, kbx, iqs);
    }
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_q4_1* x = (const block_q4_1*)vx;
        const half* dm = reinterpret_cast<const half*>(&x[ib].dm);
        const float d = __half2float(dm[0]);
        const float m = __half2float(dm[1]);
        const int vui = x[ib].qs[iqs];
        v.x = vui & 0xF;
        v.y = vui >> 4;
        v.x = (v.x * d) + m;
        v.y = (v.y * d) + m;
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q4_1<QuantType::Q4_1, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_1_q8_1_mma<QuantType::Q4_1, J, fallback>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q45_1<QuantType::Q4_1, ncg>(x, yf, sum);
    }
};

// Matmuls (mmvq, few-row MMQ, and MMQ) and gathered: 1-bit values in {-1, +1}, 8 elements per byte (iqs, iqs + 1).
template <>
struct QuantTraits<QuantType::Q1_0> {
    using block = block_q1_0;
    static constexpr int qk = QK1_0;
    static constexpr int qi = QI1_0;
    static constexpr int vdr_mmvq = VDR_Q1_0_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;
    static constexpr int qr = QR1_0;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q1_0_q8_1(vx, y, kbx, iqs);
    }
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_q1_0* x = (const block_q1_0*)vx;
        const float d = x[ib].d;
        const uint8_t q = x[ib].qs[iqs / 8];
        const int shift = iqs % 8;
        const int b0 = (q >> shift) & 1;
        const int b1 = (q >> (shift + 1)) & 1;
        v.x = (2 * b0 - 1) * d;
        v.y = (2 * b1 - 1) * d;
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q1_0<QuantType::Q1_0, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::Q1_0, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q1_0<ncg>(x, yf, sum);
    }
};

// Matmuls (mmvq, few-row MMQ, and MMQ) and gathered: 2-bit values in {-1, 0, +1, +2}, 4 elements per byte (iqs, iqs + 1).
template <>
struct QuantTraits<QuantType::Q2_0> {
    using block = block_q2_0;
    static constexpr int qk = QK2_0;
    static constexpr int qi = QI2_0;
    static constexpr int vdr_mmvq = VDR_Q2_0_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;
    static constexpr int qr = QR2_0;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q2_0_q8_1(vx, y, kbx, iqs);
    }
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_q2_0* x = (const block_q2_0*)vx;
        const float d = x[ib].d;
        const uint8_t q = x[ib].qs[iqs / 4];
        const int shift = (iqs % 4) * 2;
        const int c0 = (q >> shift) & 0x3;
        const int c1 = (q >> (shift + 2)) & 0x3;
        v.x = (c0 - 1) * d;
        v.y = (c1 - 1) * d;
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q2_0<QuantType::Q2_0, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::Q2_0, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q2_0<ncg>(x, yf, sum);
    }
};

template <>
struct QuantTraits<QuantType::Q2_K> {
    using block = block_q2_K;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI2_K;
    static constexpr int vdr_mmvq = VDR_Q2_K_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;
    static constexpr int qr = 1;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q2_K_q8_1(vx, y, kbx, iqs);
    }
    // Adjacent pair (iqs, iqs + 1) in the same 16-element sub-block (dequantize_q2_K).
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_q2_K* x = (const block_q2_K*)vx;
        const half* dm = reinterpret_cast<const half*>(&x[ib].dm);
        const float dall = __half2float(dm[0]);
        const float dmin = __half2float(dm[1]);
        const uint8_t sc = x[ib].scales[iqs >> 4];
        const float dl = dall * (sc & 0xF);
        const float ml = dmin * (sc >> 4);
        const int qs_idx = 32 * (iqs >> 7) + (iqs & 31);
        const int shift = 2 * ((iqs >> 5) & 3);
        const int q0 = (x[ib].qs[qs_idx + 0] >> shift) & 3;
        const int q1 = (x[ib].qs[qs_idx + 1] >> shift) & 3;
        v.x = dl * q0 - ml;
        v.y = dl * q1 - ml;
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q2_K<QuantType::Q2_K, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::Q2_K, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q2_K<ncg>(x, yf, sum);
    }
};

template <>
struct QuantTraits<QuantType::Q3_K> {
    using block = block_q3_K;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI3_K;
    static constexpr int vdr_mmvq = VDR_Q3_K_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q3_K;
    static constexpr int qr = 1;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q3_K_q8_1(vx, y, kbx, iqs);
    }
    // Adjacent pair (iqs, iqs + 1) in the same 16-element sub-block (dequantize_q3_K).
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_q3_K* x = (const block_q3_K*)vx;
        const int is = iqs >> 4;
        const int8_t us = is < 4    ? (x[ib].scales[is - 0] & 0xF) | (((x[ib].scales[is + 8] >> 0) & 3) << 4)
                          : is < 8  ? (x[ib].scales[is - 0] & 0xF) | (((x[ib].scales[is + 4] >> 2) & 3) << 4)
                          : is < 12 ? (x[ib].scales[is - 8] >> 4) | (((x[ib].scales[is + 0] >> 4) & 3) << 4)
                                    : (x[ib].scales[is - 8] >> 4) | (((x[ib].scales[is - 4] >> 6) & 3) << 4);
        const float dl = float(x[ib].d) * (us - 32);
        const int n = iqs >> 7;
        const int j = (iqs >> 5) & 3;
        const int l = iqs & 31;
        const uint8_t m = uint8_t(1u << (4 * n + j));
        const int shift = 2 * j;
        const int qs_idx = 32 * n + l;
        const int q0 = ((x[ib].qs[qs_idx + 0] >> shift) & 3) - ((x[ib].hmask[l + 0] & m) ? 0 : 4);
        const int q1 = ((x[ib].qs[qs_idx + 1] >> shift) & 3) - ((x[ib].hmask[l + 1] & m) ? 0 : 4);
        v.x = dl * q0;
        v.y = dl * q1;
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q3_K<QuantType::Q3_K, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_16_q8_1_mma<QuantType::Q3_K, J, fallback>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 3;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q3_K<ncg>(x, yf, sum);
    }
};

template <>
struct QuantTraits<QuantType::Q4_K> {
    using block = block_q4_K;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI4_K;
    static constexpr int vdr_mmvq = VDR_Q4_K_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_DS4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_1;
    static constexpr int qr = QR4_K;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q4_K_q8_1(vx, y, kbx, iqs);
    }
    // The pair is 32-value chunks chunk and chunk + 4 (iqs, iqs + qk/2): chunk c reads the 32 bytes
    // qs[32 * (c / 2)], low nibble for even chunks and high nibble for odd ones, with scale-min pair c
    // (dequantize_row_q4_K).
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_q4_K* x = (const block_q4_K*)vx;
        const float2 dm = __half22float2(x[ib].dm);
        const int chunk0 = iqs / 32;
        const int l = iqs % 32;
        float vals[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int chunk = chunk0 + 4 * p;
            uint8_t sc, m;
            if (chunk < 4) {
                sc = x[ib].scales[chunk] & 63;
                m = x[ib].scales[chunk + 4] & 63;
            } else {
                sc = (x[ib].scales[chunk + 4] & 0xF) | ((x[ib].scales[chunk - 4] >> 6) << 4);
                m = (x[ib].scales[chunk + 4] >> 4) | ((x[ib].scales[chunk] >> 6) << 4);
            }
            const float d1 = dm.x * sc;
            const float m1 = dm.y * m;
            const int q = x[ib].qs[(chunk / 2) * 32 + l];
            const int qv = chunk % 2 ? q >> 4 : q & 0xF;
            vals[p] = d1 * qv - m1;
        }
        v.x = vals[0];
        v.y = vals[1];
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q4_K<QuantType::Q4_K, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_1_q8_1_mma<QuantType::Q4_K, J, fallback>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q45_K<QuantType::Q4_K, ncg>(x, yf, sum);
    }
};

template <>
struct QuantTraits<QuantType::Q5_K> {
    using block = block_q5_K;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI5_K;
    static constexpr int vdr_mmvq = VDR_Q5_K_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_DS4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_1;
    static constexpr int qr = QR5_K;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q5_K_q8_1(vx, y, kbx, iqs);
    }
    // The pair is 32-value chunks `chunk` and `chunk + 4` (iqs, iqs + qk/2): chunk c reads qh bit c of qh[l] and
    // scale-min pair c, low nibble for even chunks and high nibble for odd ones (dequantize_row_q5_K).
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_q5_K* x = (const block_q5_K*)vx;
        const float2 dm = __half22float2(x[ib].dm);
        const int chunk0 = iqs / 32;
        const int l = iqs % 32;
        float vals[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int chunk = chunk0 + 4 * p;
            uint8_t sc, m;
            if (chunk < 4) {
                sc = x[ib].scales[chunk] & 63;
                m = x[ib].scales[chunk + 4] & 63;
            } else {
                sc = (x[ib].scales[chunk + 4] & 0xF) | ((x[ib].scales[chunk - 4] >> 6) << 4);
                m = (x[ib].scales[chunk + 4] >> 4) | ((x[ib].scales[chunk] >> 6) << 4);
            }
            const float d1 = dm.x * sc;
            const float m1 = dm.y * m;
            const int q = x[ib].qs[(chunk / 2) * 32 + l];
            const int qv = (chunk % 2 ? q >> 4 : q & 0xF) + ((x[ib].qh[l] >> chunk) & 1 ? 16 : 0);
            vals[p] = d1 * qv - m1;
        }
        v.x = vals[0];
        v.y = vals[1];
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q5_K<QuantType::Q5_K, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_1_q8_1_mma<QuantType::Q5_K, J, fallback>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 3;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q45_K<QuantType::Q5_K, ncg>(x, yf, sum);
    }
};

template <>
struct QuantTraits<QuantType::Q6_K> {
    using block = block_q6_K;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI6_K;
    static constexpr int vdr_mmvq = VDR_Q6_K_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q6_K;
    static constexpr int qr = QR6_K;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q6_K_q8_1(vx, y, kbx, iqs);
    }
    // The pair is 32-value chunks `chunk` and `chunk + 4` (iqs, iqs + qk/2): chunk c is half c/4 of the block and
    // sub-chunk c%4 within it, reading qh bits 2*(c%4)..+1 and scale 8*(c/4) + l/16 + 2*(c%4) (dequantize_row_q6_K).
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_q6_K* x = (const block_q6_K*)vx;
        const float d = __half2float(x[ib].d);
        const int chunk0 = iqs / 32;
        const int l = iqs % 32;
        float vals[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int chunk = chunk0 + 4 * p;
            const int ip = chunk / 4;
            const int sub = chunk % 4;
            const int q = x[ib].ql[64 * ip + (sub % 2) * 32 + l];
            const int qv = ((sub < 2 ? q & 0xF : q >> 4) | (((x[ib].qh[32 * ip + l] >> (2 * sub)) & 3) << 4)) - 32;
            vals[p] = d * x[ib].scales[8 * ip + l / 16 + 2 * sub] * qv;
        }
        v.x = vals[0];
        v.y = vals[1];
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q6_K<QuantType::Q6_K, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q6_K_q8_1_mma<QuantType::Q6_K, J, fallback>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = true;
    static constexpr int few_nstages = 3;
    static constexpr bool few_tall = false;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q6_K<ncg>(x, yf, sum);
    }
};

// Bank and dense matmul: mmvq, the few-row MMQ and MMQ all as upstream (mmq_load_tiles_iq4_xs shares the Q8_0 tile
// layout and the Q8_0 int8 MMA, with one d * (ls - 32) per 32 values).
template <>
struct QuantTraits<QuantType::IQ4_XS> {
    using block = block_iq4_xs;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI4_XS;
    static constexpr int vdr_mmvq = VDR_IQ4_XS_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;
    static constexpr int qr = 1;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq4_xs_q8_1(vx, y, kbx, iqs);
    }
    // Adjacent pair (iqs, iqs + 1) in the same 16-element half of a 32-value sub-block (dequantize_iq4_xs).
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_iq4_xs* x = (const block_iq4_xs*)vx;
        const int ib32 = iqs >> 5;
        const int ls =
            ((x[ib].scales_l[ib32 / 2] >> (4 * (ib32 % 2))) & 0xf) | (((x[ib].scales_h >> (2 * ib32)) & 3) << 4);
        const float dl = float(x[ib].d) * (ls - 32);
        const int qs_idx = 16 * ib32 + (iqs & 15);
        const int shift = (iqs & 16) ? 4 : 0;
        v.x = dl * kvalues_iq4nl[(x[ib].qs[qs_idx + 0] >> shift) & 0xf];
        v.y = dl * kvalues_iq4nl[(x[ib].qs[qs_idx + 1] >> shift) & 0xf];
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_iq4_xs<QuantType::IQ4_XS, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::IQ4_XS, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 6;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_iq4_xs<ncg>(x, yf, sum);
    }
};

// Bank and dense matmul: mmvq, few-row MMQ, and MMQ (mmq_load_tiles_iq3_xxs shares the Q8_0 tile layout and the Q8_0
// int8 MMA, with one (ls*d + d/2)/2 per 32 values).
template <>
struct QuantTraits<QuantType::IQ3_XXS> {
    using block = block_iq3_xxs;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI3_XXS;
    static constexpr int vdr_mmvq = VDR_IQ3_XXS_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq3_xxs_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_iq3_xxs<QuantType::IQ3_XXS, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::IQ3_XXS, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_iq3_xxs<ncg>(x, yf, sum);
    }
};

// Bank and dense matmul: mmvq, the few-row MMQ and MMQ all as upstream (mmq_load_tiles_iq3_s shares the Q8_0 tile
// layout and the Q8_0 int8 MMA, with one ls*d per 32 values).
template <>
struct QuantTraits<QuantType::IQ3_S> {
    using block = block_iq3_s;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI3_S;
    static constexpr int vdr_mmvq = VDR_IQ3_S_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;
    static constexpr int qr = 1;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq3_s_q8_1(vx, y, kbx, iqs);
    }
    // Adjacent pair (iqs, iqs + 1) from the same 4-value iq3s_grid entry (dequantize_iq3_s).
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_iq3_s* x = (const block_iq3_s*)vx;
        const int ib32 = iqs >> 5;
        const int k = (iqs >> 2) & 7;
        const int j = iqs & 3;
        const uint32_t grid = iq3s_grid[x[ib].qs[iqs >> 2] | (((x[ib].qh[ib32] >> k) & 1) << 8)];
        const uint8_t g0 = uint8_t(grid >> (8 * j));
        const uint8_t g1 = uint8_t(grid >> (8 * (j + 1)));
        const float d = float(x[ib].d) * (1 + 2 * ((x[ib].scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0xf));
        const uint8_t signs = x[ib].signs[iqs >> 3];
        const int sbit = iqs & 7;
        v.x = d * g0 * ((signs & (1u << (sbit + 0))) ? -1.f : 1.f);
        v.y = d * g1 * ((signs & (1u << (sbit + 1))) ? -1.f : 1.f);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_iq3_s<QuantType::IQ3_S, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::IQ3_S, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 5;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_iq3_s<ncg>(x, yf, sum);
    }
};

// Bank and dense matmul: mmvq, few-row MMQ, and MMQ (mmq_load_tiles_iq2_xxs shares the Q8_0 tile layout and the Q8_0
// int8 MMA, with one d * (2*ls + 1) / 8 per 32 values).
template <>
struct QuantTraits<QuantType::IQ2_XXS> {
    using block = block_iq2_xxs;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI2_XXS;
    static constexpr int vdr_mmvq = VDR_IQ2_XXS_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq2_xxs_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_iq2_xxs<QuantType::IQ2_XXS, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::IQ2_XXS, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_iq2_xxs<ncg>(x, yf, sum);
    }
};

// Bank and dense matmul: mmvq, few-row MMQ, and MMQ. IQ2_XS scales each 16 values, so its tile uses the Q3_K layout and
// the 16-value MMA step.
template <>
struct QuantTraits<QuantType::IQ2_XS> {
    using block = block_iq2_xs;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI2_XS;
    static constexpr int vdr_mmvq = VDR_IQ2_XS_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q3_K;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq2_xs_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_iq2_xs<QuantType::IQ2_XS, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_16_q8_1_mma<QuantType::IQ2_XS, J, fallback>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_iq2_xs<ncg>(x, yf, sum);
    }
};

// Bank and dense matmul: mmvq, few-row MMQ, and MMQ, with the same 16-value scale layout and MMA step as IQ2_XS.
template <>
struct QuantTraits<QuantType::IQ2_S> {
    using block = block_iq2_s;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI2_S;
    static constexpr int vdr_mmvq = VDR_IQ2_S_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q3_K;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq2_s_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_iq2_s<QuantType::IQ2_S, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_16_q8_1_mma<QuantType::IQ2_S, J, fallback>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_iq2_s<ncg>(x, yf, sum);
    }
};

// Bank and dense matmul: mmvq, few-row MMQ, and MMQ (mmq_load_tiles_iq1_s shares the Q8_0 tile layout and the Q8_1 MMA
// with the DS4 scale/sum layout, so the sub-block delta multiplies the activation sum).
template <>
struct QuantTraits<QuantType::IQ1_S> {
    using block = block_iq1_s;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI1_S;
    static constexpr int vdr_mmvq = VDR_IQ1_S_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_DS4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq1_s_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_iq1_s<QuantType::IQ1_S, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_1_q8_1_mma<QuantType::IQ1_S, J, fallback>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_iq1_s<ncg>(x, yf, sum);
    }
};

// Bank and dense matmul: mmvq, few-row MMQ, and our own MMQ (upstream has no loader for IQ1_M and excludes it from
// MMQ). The tile folds the per-8-value delta into the int8 values, leaving one scale per 16 values: the Q3_K tile
// layout and the 16-value MMA, with the delta not costing an extra term (see mmq_load_tiles_iq1_m).
template <>
struct QuantTraits<QuantType::IQ1_M> {
    using block = block_iq1_m;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI1_M;
    static constexpr int vdr_mmvq = VDR_IQ1_M_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q3_K;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq1_m_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_iq1_m<QuantType::IQ1_M, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_16_q8_1_mma<QuantType::IQ1_M, J, fallback>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_iq1_m<ncg>(x, yf, sum);
    }
};

template <>
struct QuantTraits<QuantType::IQ4_NL> {
    using block = block_iq4_nl;
    static constexpr int qk = QK4_NL;
    static constexpr int qi = QI4_NL;
    static constexpr int vdr_mmvq = VDR_IQ4_NL_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;
    static constexpr int qr = QR4_NL;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_iq4_nl_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_iq4_nl<QuantType::IQ4_NL, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::IQ4_NL, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_iq4_nl<ncg>(x, yf, sum);
    }

    // ggml's get_rows dequantizes IQ4_NL with a per-super-block kernel (dequantize_iq4_nl); the values are the same
    // product d * kvalue in either layout.
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_iq4_nl* x = (const block_iq4_nl*)vx;
        const float d = x[ib].d;
        const int q = x[ib].qs[iqs];
        v.x = d * kvalues_iq4nl[q & 0xf];
        v.y = d * kvalues_iq4nl[q >> 4];
    }
};

// qh bits 0..15 hold the fifth bit of the low values, bits 16..31 of the high values (iqs, iqs + qk/2); the byte
// assembly is the little-endian load ggml does with memcpy. Matmuls: mmvq, few-row MMQ, and MMQ (subtracts 16 into
// Q8_0 tiles).
template <>
struct QuantTraits<QuantType::Q5_0> {
    using block = block_q5_0;
    static constexpr int qk = QK5_0;
    static constexpr int qi = QI5_0;
    static constexpr int vdr_mmvq = VDR_Q5_0_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;
    static constexpr int qr = QR5_0;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q5_0_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q5_0<QuantType::Q5_0, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::Q5_0, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q5_0<ncg>(x, yf, sum);
    }

    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_q5_0* x = (const block_q5_0*)vx;
        const float d = x[ib].d;
        const uint32_t qh = uint32_t(x[ib].qh[0]) | (uint32_t(x[ib].qh[1]) << 8) | (uint32_t(x[ib].qh[2]) << 16) |
                            (uint32_t(x[ib].qh[3]) << 24);
        const int xh_0 = int((qh >> iqs) << 4) & 0x10;
        const int xh_1 = int(qh >> (iqs + 12)) & 0x10;
        v.x = ((x[ib].qs[iqs] & 0xF) | xh_0);
        v.y = ((x[ib].qs[iqs] >> 4) | xh_1);
        v.x = (v.x - 16.0f) * d;
        v.y = (v.y - 16.0f) * d;
    }
};

// qh bit j is the fifth bit of value j (low values j < 16, high values 16 + j), as in Q5_0. Matmuls: mmvq, few-row
// MMQ, and MMQ.
template <>
struct QuantTraits<QuantType::Q5_1> {
    using block = block_q5_1;
    static constexpr int qk = QK5_1;
    static constexpr int qi = QI5_1;
    static constexpr int vdr_mmvq = VDR_Q5_1_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_DS4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_1;
    static constexpr int qr = QR5_1;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q5_1_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q5_1<QuantType::Q5_1, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_1_q8_1_mma<QuantType::Q5_1, J, fallback>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 5;
    static constexpr bool few_one_unit = true;
    static constexpr int few_nstages = 3;
    static constexpr bool few_tall = false;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q45_1<QuantType::Q5_1, ncg>(x, yf, sum);
    }

    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_q5_1* x = (const block_q5_1*)vx;
        const float2 dm = __half22float2(x[ib].dm);
        const uint32_t qh = uint32_t(x[ib].qh[0]) | (uint32_t(x[ib].qh[1]) << 8) | (uint32_t(x[ib].qh[2]) << 16) |
                            (uint32_t(x[ib].qh[3]) << 24);
        const int xh_0 = int((qh >> iqs) << 4) & 0x10;
        const int xh_1 = int(qh >> (iqs + 12)) & 0x10;
        v.x = ((x[ib].qs[iqs] & 0xF) | xh_0);
        v.y = ((x[ib].qs[iqs] >> 4) | xh_1);
        v.x = (v.x * dm.x) + dm.y;
        v.y = (v.y * dm.x) + dm.y;
    }
};

// Gather only: the full precision tables (engram/PLE grafts, and token_embd in some files). There is no block header,
// so a "block" is the pair of values the gather kernel reads per call. As a matmul and bank type, BF16 takes the
// float path (matmul/matmul_ids in matmul.cu), not a quantized one.
template <>
struct QuantTraits<QuantType::BF16> {
    static constexpr int qk = 2;
    static constexpr int qr = 2;

    // bf16 -> f32 is the stored bits shifted into the high half; exact for every value.
    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const uint16_t* x = (const uint16_t*)vx;
        const int64_t i = qk * ib + iqs;
        v.x = __uint_as_float(uint32_t(x[i + 0]) << 16);
        v.y = __uint_as_float(uint32_t(x[i + 1]) << 16);
    }
};

// Gather only: FP8 E4M3FN tables (e.g. Hy4.1-flash Engram tables in AngelSlim GGUFs).
template <>
struct QuantTraits<QuantType::F8_E4M3> {
    static constexpr int qk = 2;
    static constexpr int qr = 2;

    static __device__ __forceinline__ float decode(uint8_t b) {
        const uint8_t mag = b & 0x7Fu;
        if (mag == 0x7Fu)
            return __uint_as_float(0x7fc00000u);
        const int exp = (mag >> 3) & 0x0Fu;
        const int man = mag & 0x07u;
        const float val = exp == 0 ? ldexpf(float(man), -9) : ldexpf(1.0f + float(man) * 0.125f, exp - 7);
        return (b & 0x80u) ? -val : val;
    }

    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const uint8_t* x = (const uint8_t*)vx;
        const int64_t i = qk * ib + iqs;
        v.x = decode(x[i + 0]);
        v.y = decode(x[i + 1]);
    }
};

template <>
struct QuantTraits<QuantType::MXFP4> {
    using block = block_mxfp4;
    static constexpr int qk = QK_MXFP4;
    static constexpr int qi = QI_MXFP4;
    static constexpr int vdr_mmvq = VDR_MXFP4_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;
    static constexpr int qr = QR_MXFP4;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_mxfp4_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_mxfp4<QuantType::MXFP4, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::MXFP4, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 4;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_mxfp4<ncg>(x, yf, sum);
    }
};

// NVFP4: ggml q8_1 MMVQ/mmq_few/MMQ traits plus gather dequantize (e.g. Qwen4-FP4-Local n-gram PLE table).
template <>
struct QuantTraits<QuantType::NVFP4> {
    using block = block_nvfp4;
    static constexpr int qk = QK_NVFP4;
    static constexpr int qi = QI_NVFP4;
    static constexpr int vdr_mmvq = VDR_NVFP4_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q3_K;
    static constexpr int qr = 1;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_nvfp4_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_nvfp4<QuantType::NVFP4, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_16_q8_1_mma<QuantType::NVFP4, J, fallback>(x, y, sum, k00);
    }
    static constexpr int few_min_tokens = 7;
    static constexpr bool few_one_unit = false;
    static constexpr int few_nstages = 2;
    static constexpr bool few_tall = true;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_nvfp4<ncg>(x, yf, sum);
    }

    static __device__ __forceinline__ void dequantize(const void* vx, int64_t ib, int iqs, float2& v) {
        const block_nvfp4& b = static_cast<const block_nvfp4*>(vx)[ib];
        const int sub = iqs >> 4;
        const int in_sub = iqs & 15;
        const float d = nvfp4_scale_half(b.d[sub]);
        const uint8_t* qs = b.qs + sub * (QK_NVFP4_SUB / 2);
        if (in_sub < 8) {
            v.x = float(kMxfp4Values[qs[in_sub + 0] & 0x0Fu]) * d;
            v.y = float(kMxfp4Values[qs[in_sub + 1] & 0x0Fu]) * d;
        } else {
            v.x = float(kMxfp4Values[qs[in_sub - 8] >> 4]) * d;
            v.y = float(kMxfp4Values[qs[in_sub - 7] >> 4]) * d;
        }
    }
};

// Compile-time completeness checks tying quant_types.h dispatch lists to QuantTraits and gguf::quant_block_*.
#define AM_ASSERT_GPU_MMQ_TRAITS_(name)                                                                                \
    static_assert(QuantTraits<QuantType::name>::qk == int(quant_block_elems(QuantType::name)),                         \
                  "QuantTraits<" #name ">::qk must match AM_QUANT_TYPES");                                             \
    static_assert(sizeof(typename QuantTraits<QuantType::name>::block) == quant_block_bytes(QuantType::name),          \
                  "QuantTraits<" #name ">::block size must match AM_QUANT_TYPES");                                     \
    static_assert(QuantTraits<QuantType::name>::qi > 0 && QuantTraits<QuantType::name>::vdr_mmvq > 0,                  \
                  "QuantTraits<" #name "> missing qi or vdr_mmvq");
AM_GPU_QUANT_TYPES(AM_ASSERT_GPU_MMQ_TRAITS_)
AM_GPU_MMQ_TYPES(AM_ASSERT_GPU_MMQ_TRAITS_)
#undef AM_ASSERT_GPU_MMQ_TRAITS_

#define AM_ASSERT_GPU_FEW_TRAITS_(name)                                                                                \
    static_assert(QuantTraits<QuantType::name>::few_min_tokens > 0 && QuantTraits<QuantType::name>::few_nstages > 0,   \
                  "QuantTraits<" #name "> missing few-row MMQ traits");
AM_GPU_FEW_TYPES(AM_ASSERT_GPU_FEW_TRAITS_)
#undef AM_ASSERT_GPU_FEW_TRAITS_

#define AM_ASSERT_GPU_GATHER_TRAITS_(name)                                                                             \
    static_assert(QuantTraits<QuantType::name>::qk > 0 && QuantTraits<QuantType::name>::qr > 0,                        \
                  "QuantTraits<" #name "> missing gather qk/qr traits");
AM_GPU_GATHER_TYPES(AM_ASSERT_GPU_GATHER_TRAITS_)
#undef AM_ASSERT_GPU_GATHER_TRAITS_

// The activation layout that a type's vec_dot_few reads.
template <QuantType type>
constexpr MmqFewLayout mmq_few_layout() {
    if (type == QuantType::NVFP4)
        return MmqFewLayout::d4_nvfp4;
    return QuantTraits<type>::ds_layout == MMQ_Q8_1_DS_LAYOUT_D4 ? MmqFewLayout::d4 : MmqFewLayout::ds4;
}

} // namespace am::kernels
