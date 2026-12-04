#pragma once

// Everything the matmul kernels need to know about a weight type, in one place per type (quant_types.h lists them).
// The device functions are ported from llama.cpp c59af87cb (vecdotq.cuh, mmq_tiles.cuh).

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
//   sram_layout, dp4a_tile_sizes(I): the shared memory weight tile in the mma and dp4a data layouts
//   vec_dot: one mmvq dot product step against q8_1 activations
//   load_tiles, vec_dot_dp4a, vec_dot_mma: the MMQ tile loader and tile products (SM < 7.5 and SM >= 7.5)
//   few_one_unit, few_nstages, few_tall: the few-row MMQ copies 1 (else up to 2) units of 256 values per stage
//     into a ring of few_nstages stages, and has 32-row tiles if few_tall
//   vec_dot_few: the few-row MMQ product of one unit of 256 values (Ampere+)

template <>
struct QuantTraits<QuantType::Q8_0> {
    using block = block_q8_0;
    static constexpr int qk = QK8_0;
    static constexpr int qi = QI8_0;
    static constexpr int vdr_mmvq = VDR_Q8_0_Q8_1_MMVQ;
    static constexpr MmqDsLayout ds_layout = MMQ_Q8_1_DS_LAYOUT_D4;
    static constexpr MmqSramLayout sram_layout = MMQ_SRAM_LAYOUT_Q8_0;
    static constexpr tile_x_sizes dp4a_tile_sizes(int I) { return MMQ_DP4A_TXS_Q8_0; }

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q8_0_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q8_0<QuantType::Q8_0, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_dp4a(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_dp4a<QuantType::Q8_0, J, fallback>(x, y, sum, k00);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_0_q8_1_mma<QuantType::Q8_0, J, fallback, MMQ_Q8_1_DS_LAYOUT_D4>(x, y, sum, k00);
    }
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
    static constexpr tile_x_sizes dp4a_tile_sizes(int I) { return MMQ_DP4A_TXS_Q4_K; }

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q4_K_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q4_K<QuantType::Q4_K, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_dp4a(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q4_K_q8_1_dp4a<QuantType::Q4_K, J, fallback>(x, y, sum, k00);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_1_q8_1_mma<QuantType::Q4_K, J, fallback>(x, y, sum, k00);
    }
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
    static constexpr tile_x_sizes dp4a_tile_sizes(int I) { return MMQ_DP4A_TXS_Q5_K; }

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q5_K_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q5_K<QuantType::Q5_K, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_dp4a(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q5_K_q8_1_dp4a<QuantType::Q5_K, J, fallback>(x, y, sum, k00);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q8_1_q8_1_mma<QuantType::Q5_K, J, fallback>(x, y, sum, k00);
    }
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
    static constexpr tile_x_sizes dp4a_tile_sizes(int I) { return MMQ_DP4A_TXS_Q6_K; }

    static __device__ __forceinline__ float vec_dot(const void* vx, const block_q8_1* y, int kbx, int iqs) {
        return vec_dot_q6_K_q8_1(vx, y, kbx, iqs);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void load_tiles(const char* x, int* tile, int kbx0, int i_max, int stride) {
        mmq_load_tiles_q6_K<QuantType::Q6_K, J, fallback>(x, tile, kbx0, i_max, stride);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_dp4a(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q6_K_q8_1_dp4a<QuantType::Q6_K, J, fallback>(x, y, sum, k00);
    }
    template <int J, bool fallback>
    static __device__ __forceinline__ void vec_dot_mma(const int* x, const int* y, float* sum, int k00) {
        mmq_vec_dot_q6_K_q8_1_mma<QuantType::Q6_K, J, fallback>(x, y, sum, k00);
    }
    static constexpr bool few_one_unit = true;
    static constexpr int few_nstages = 3;
    static constexpr bool few_tall = false;
    template <int ncg>
    static __device__ __forceinline__ void vec_dot_few(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg],
                                                       float (&sum)[ncg][4]) {
        mmq_few_vec_dot_q6_K<ncg>(x, yf, sum);
    }
};

} // namespace am::kernels
