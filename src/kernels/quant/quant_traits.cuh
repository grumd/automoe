#pragma once

// Everything the matmul kernels need to know about a weight type, in one place per type (quant_types.h lists them).
// The device functions are ported from llama.cpp c59af87cb (vecdotq.cuh, mmq_tiles.cuh, dequantize.cuh).

#include "kernels/quant/mmq_few_dot.cuh"
#include "kernels/quant/mmq_tiles.cuh"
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
//     Blackwell (ggml_cuda_mmq_few_min_ncols at c59af87cb)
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
struct QuantTraits<QuantType::Q4_K> {
    using block = block_q4_K;
    static constexpr int qk = QK_K;
    static constexpr int qi = QI4_K;
    static constexpr int vdr_mmvq = VDR_Q4_K_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_DS4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_1;

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q4_K_q8_1(vx, y, kbx, iqs);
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

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q5_K_q8_1(vx, y, kbx, iqs);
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

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q6_K_q8_1(vx, y, kbx, iqs);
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

// Gather only: no matmul kernels.
template <>
struct QuantTraits<QuantType::IQ4_NL> {
    using block = block_iq4_nl;
    static constexpr int qk = QK4_NL;
    static constexpr int qr = QR4_NL;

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

// Gather only: the full precision tables (engram/PLE grafts, and token_embd in some files). There is no block header,
// so a "block" is the pair of values the gather kernel reads per call.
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

} // namespace am::kernels
