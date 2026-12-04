#pragma once

// Quantized matrix multiplication for many tokens (MMQ, tensor cores or dp4a), ported from llama.cpp
// (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c, files
// ggml/src/ggml-cuda/mmq.cuh and mmq.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.
// Trimmed to NVIDIA SM 6.1+, 2D activations and the quant types of quant_types.h; no fused gate/up, no FP4.
// The mul_mat_q kernel implements "stream-k" work partitioning (https://arxiv.org/abs/2301.03598).

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/quant/mmid.cuh"
#include "kernels/quant/quant_traits.cuh"
#include "kernels/quant/quant_types.h"

#include <algorithm>

namespace am::kernels {

// dst[c, o] = sum_i x[o, i] * y[c, i] for the ncols_dst columns c of y (block_q8_1_mmq layout, quantize_mmq_q8_1).
// With ids_dst (routed), column tile jt uses matrix tile_spec[jt].expert and writes compact column c to dst row
// ids_dst[c].
struct MmqArgs {
    QuantType type;
    const char* x;                 // weights, matrix 0 of the bank with ids
    const int* y;                  // activations
    const int32_t* ids_dst;        // nullptr for a plain matmul
    const MmidTileSpec* tile_spec; // ids only
    float* dst;
    float* tmp_fixup; // stream-k partial tiles, mmq_fixup_bytes()
    int64_t ncols_x;  // n_in
    int64_t nrows_x;  // n_out
    int64_t ncols_dst;
    int64_t stride_row_x; // in blocks
    int64_t ncols_y;
    int64_t stride_col_dst;   // in floats
    int64_t stride_channel_x; // in blocks, between matrices of the bank (ids only)
    int64_t ntj;              // column tiles
    int J;                    // tile width, mmq_tile_width()
};

// The tile width that covers ncols columns in the fewest tiles and fits into shared memory (ggml's J_best).
int mmq_tile_width(QuantType type, int64_t ncols, bool fallback);

// Bytes of activations for nrows rows of n_in values (padded), with the over-read of a tile of any width.
size_t mmq_y_bytes(QuantType type, int64_t n_in, int64_t nrows);

// Bytes of the stream-k fixup buffer, enough for any launch on the current device.
size_t mmq_fixup_bytes(QuantType type);

void mul_mat_q(const MmqArgs& args, cudaStream_t stream);

// Lets every MMQ kernel use all of the device's shared memory; once per device at startup.
void mmq_init();

// ---------------------------------------------------------------------------------------------------------------------
// Device code, compiled in mmq.cu.

template <QuantType type>
size_t mmq_nbytes_shared(const MmqConfig& config, int arch) {
    using T = QuantTraits<type>;
    const size_t nbs_ids = size_t(config.J) * sizeof(int);
    size_t nbs_x = 0;
    if (mmq_use_mma_data_layout(arch)) {
        nbs_x = size_t(config.I) * mmq_sram_stride(T::sram_layout) * 4;
    } else {
        const tile_x_sizes txs = T::dp4a_tile_sizes(config.I);
        nbs_x = size_t(txs.qs + txs.dm + txs.sc) * 4;
    }
    const size_t nbs_y = size_t(config.J) * sizeof(block_q8_1_mmq);
    return nbs_ids + nbs_x + AM_PAD(nbs_y, size_t(config.nthreads) * sizeof(int));
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_write_back_dp4a(const float* __restrict__ sum,
                                                           const int32_t* __restrict__ ids_dst, float* __restrict__ dst,
                                                           const int stride, const int i_max, const int j_sup) {
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int I = mmq_get_config(type, J, fallback).I;
    static_assert(I % warp_size == 0, "DP4A MMQ tile height must be a multiple of the warp size");

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps) {
        const int j = j0 + threadIdx.y;

        if (j >= j_sup) {
            return;
        }

#pragma unroll
        for (int i0 = 0; i0 < I; i0 += warp_size) {
            const int i = i0 + threadIdx.x;

            if (fallback && i > i_max) {
                continue;
            }

            dst[ids_dst[j] * stride + i] = sum[(j0 / nwarps) * (I / warp_size) + i0 / warp_size];
        }
    }
}

template <QuantType type, int J, bool fallback>
static __device__ __forceinline__ void mmq_write_back_mma(const float* __restrict__ sum, const int* __restrict__ ids_dst,
                                                          float* __restrict__ dst, const int stride, const int i_max,
                                                          const int j_sup) {
    typedef mma::tile<16, 8, int> tile_C;

    constexpr int rows_per_warp = mmq_get_config(type, J, fallback).rows_per_warp();
    constexpr int ntx = rows_per_warp / tile_C::I; // Number of x minitiles per warp.

    const int i0 = (threadIdx.y / ntx) * (ntx * tile_C::I);

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < tile_C::ne; ++l) {
                const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);

                if (j >= j_sup) {
                    continue;
                }

                const int i = i0 + n * tile_C::I + tile_C::get_i(l);

                if (fallback && i > i_max) {
                    continue;
                }

                dst[ids_dst[j] * stride + i] = sum[(j0 / tile_C::J + n) * tile_C::ne + l];
            }
        }
    }
}

template <QuantType type, int J, bool fallback, bool fixup>
static __device__ __forceinline__ void mul_mat_q_process_tile(const char* __restrict__ x, const int offset_x,
                                                              const int* __restrict__ y,
                                                              const int* __restrict__ ids_dst, float* __restrict__ dst,
                                                              float* __restrict__ tmp_fixup, const int stride_row_x,
                                                              const int ncols_y, const int stride_col_dst,
                                                              const int tile_x_i_max, const int tile_y_j_sup,
                                                              const int kb0_start, const int kb0_stop) {
    using T = QuantTraits<type>;
    constexpr int warp_size = WARP_SIZE;
    constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
    constexpr int qk = T::qk;
    constexpr int I = mmq_get_config(type, J, fallback).I;

    extern __shared__ int data_mul_mat_q[];
    int* tile_y = data_mul_mat_q + J;
    int* tile_x = tile_y + AM_PAD(J * MMQ_TILE_Y_K, nwarps * warp_size);

    constexpr int ne_block = QK8_1_MMQ;
    constexpr int blocks_per_iter = MMQ_ITER_K / qk;

    float sum[J * I / (nwarps * warp_size)] = {0.0f};

    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);

    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        T::template load_tiles<J, fallback>(x, tile_x, offset_x + kb0, tile_x_i_max, stride_row_x);
        {
            const int* by0 = y + ncols_y * (kb0 * qk / ne_block) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y * warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        if constexpr (mmq_use_mma_data_layout())
            T::template vec_dot_mma<J, fallback>(tile_x, tile_y, sum, 0);
        else
            T::template vec_dot_dp4a<J, fallback>(tile_x, tile_y, sum, 0);

        __syncthreads();

        {
            const int* by0 = y + ncols_y * ((kb0 * qk / ne_block) * sz + sz);
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += nwarps * warp_size) {
                int l = l0 + threadIdx.y * warp_size + threadIdx.x;

                tile_y[l] = by0[l];
            }
        }

        __syncthreads();

        if constexpr (mmq_use_mma_data_layout())
            T::template vec_dot_mma<J, fallback>(tile_x, tile_y, sum, MMQ_TILE_NE_K);
        else
            T::template vec_dot_dp4a<J, fallback>(tile_x, tile_y, sum, MMQ_TILE_NE_K);

        __syncthreads();
    }

    float* out = fixup ? tmp_fixup + blockIdx.x * (J * I) : dst;
    const int stride = fixup ? I : stride_col_dst;
    const int i_max = fixup ? I : tile_x_i_max;
    const int j_sup = fixup ? J : tile_y_j_sup;
    if constexpr (mmq_use_mma_data_layout())
        mmq_write_back_mma<type, J, fallback>(sum, ids_dst, out, stride, i_max, j_sup);
    else
        mmq_write_back_dp4a<type, J, fallback>(sum, ids_dst, out, stride, i_max, j_sup);
}

template <QuantType type, int J, bool fallback>
__launch_bounds__(mmq_get_config(type, J, fallback).nthreads, mmq_get_config(type, J, fallback).occupancy) __global__
    void mul_mat_q(const char* __restrict__ x, const int* __restrict__ y, const int32_t* __restrict__ ids_dst,
                   const MmidTileSpec* __restrict__ tile_spec, float* __restrict__ dst, float* __restrict__ tmp_fixup,
                   const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst, const int stride_row_x,
                   const int ncols_y, const int stride_col_dst, const int stride_channel_x, const uint3 ntj) {
    // Skip configs this architecture doesn't use, for faster compilation.
    if constexpr (mmq_get_config(type, J, fallback).J == 0) {
        NO_DEVICE_CODE;
        return;
    } else {
        constexpr int warp_size = WARP_SIZE;
        constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / warp_size;
        constexpr int qk = QuantTraits<type>::qk;
        constexpr int I = mmq_get_config(type, J, fallback).I;

        const uint32_t nti = (nrows_x + I - 1) / I; // Number of tiles in I direction

        // Initialize the ids for writing back data with just the index.
        // For regular matrix multiplications this is never changed.
        // For MoE the correct indices are loaded from ids_dst.
        extern __shared__ int ids_dst_shared[]; // Stored at beginning of shared memory.
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps * warp_size) {
            const int j = j0 + threadIdx.y * warp_size + threadIdx.x;

            if (j0 + nwarps * warp_size > J && j >= J) {
                break;
            }

            ids_dst_shared[j] = j;
        }
        __syncthreads();

        if constexpr (!mmq_get_config(type, J, fallback).stream_k) {
            const int jt = blockIdx.x;
            const int it = blockIdx.y;

            // Defaults for regular matrix multiplication:
            int zt = 0;
            int col_low = jt * J;
            int col_high = min(col_low + J, ncols_dst);
            int64_t offset_dst = (int64_t)jt * J * stride_col_dst;

            if (ids_dst) {
                const MmidTileSpec tsj = tile_spec[jt];
                zt = tsj.expert;
                col_low = tsj.col_low;
                col_high = tsj.col_high;
                offset_dst = 0;

                if (col_low == col_high) {
                    return;
                }

#pragma unroll
                for (int j0 = 0; j0 < J; j0 += nwarps * warp_size) {
                    const int j = j0 + threadIdx.y * warp_size + threadIdx.x;

                    if (j0 + nwarps * warp_size > J && j >= J) {
                        break;
                    }

                    ids_dst_shared[j] = ids_dst[col_low + j];
                }
                __syncthreads();
            }

            const int offset_y = col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
            offset_dst += it * I;

            const int tile_x_i_max = nrows_x - it * I - 1;
            const int offset_x = zt * stride_channel_x + it * I * stride_row_x;

            mul_mat_q_process_tile<type, J, fallback, false>(x, offset_x, y + offset_y, ids_dst_shared,
                                                             dst + offset_dst, tmp_fixup, stride_row_x, ncols_y,
                                                             stride_col_dst, tile_x_i_max, col_high - col_low, 0,
                                                             blocks_per_ne00.z);
            return;
        }

        constexpr int blocks_per_iter = MMQ_ITER_K / qk;

        // kbc == k block continuous, current index in continuous ijk space.
        int kbc = int64_t(blockIdx.x) * (ntj.z * nti * blocks_per_ne00.z) / gridDim.x;
        int kbc_stop = int64_t(blockIdx.x + 1) * (ntj.z * nti * blocks_per_ne00.z) / gridDim.x;

        kbc -= fastmodulo(kbc, blocks_per_ne00) % blocks_per_iter;
        kbc_stop -= fastmodulo(kbc_stop, blocks_per_ne00) % blocks_per_iter;

        // kb0 == k index when doing the matrix multiplication for an output tile.
        int kb0_start = fastmodulo(kbc, blocks_per_ne00);
        int kb0_stop = min(blocks_per_ne00.z, uint32_t(kb0_start + kbc_stop - kbc));
        while (kbc < kbc_stop && kb0_stop == int(blocks_per_ne00.z)) {
            const uint2 tmp2 = fast_div_modulo(fastdiv(kbc, blocks_per_ne00), ntj);
            const int jt = tmp2.y;
            const int it = tmp2.x;

            // Defaults for regular matrix multiplication:
            int zt = 0;
            int col_low = jt * J;
            int col_high = min(col_low + J, ncols_dst);
            int64_t offset_dst = (int64_t)jt * J * stride_col_dst;

            if (ids_dst) {
                const MmidTileSpec tsj = tile_spec[jt];
                zt = tsj.expert;
                col_low = tsj.col_low;
                col_high = tsj.col_high;
                offset_dst = 0;

                if (col_low == col_high) {
                    kbc += blocks_per_ne00.z;
                    kbc -= fastmodulo(kbc, blocks_per_ne00);

                    kb0_start = 0;
                    kb0_stop = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));

                    continue;
                }

                __syncthreads();
#pragma unroll
                for (int j0 = 0; j0 < J; j0 += nwarps * warp_size) {
                    const int j = j0 + threadIdx.y * warp_size + threadIdx.x;

                    if (j0 + nwarps * warp_size > J && j >= J) {
                        break;
                    }

                    ids_dst_shared[j] = ids_dst[col_low + j];
                }
                __syncthreads();
            }

            const int offset_y = col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
            offset_dst += it * I;

            const int tile_x_i_max = nrows_x - it * I - 1;
            const int offset_x = zt * stride_channel_x + it * I * stride_row_x;

            // All but (potentially) the last iterations write their data to dst rather than the fixup buffer.
            mul_mat_q_process_tile<type, J, fallback, false>(x, offset_x, y + offset_y, ids_dst_shared,
                                                             dst + offset_dst, tmp_fixup, stride_row_x, ncols_y,
                                                             stride_col_dst, tile_x_i_max, col_high - col_low,
                                                             kb0_start, kb0_stop);

            kbc += blocks_per_ne00.z;
            kbc -= fastmodulo(kbc, blocks_per_ne00);

            kb0_start = 0;
            kb0_stop = min(blocks_per_ne00.z, uint32_t(kbc_stop - kbc));
        }

        if (kbc >= kbc_stop) {
            return;
        }

        const uint2 tmp2 = fast_div_modulo(fastdiv(kbc, blocks_per_ne00), ntj);
        const int jt = tmp2.y;
        const int it = tmp2.x;

        // Defaults for regular matrix multiplication:
        int zt = 0;
        int col_low = jt * J;
        int col_high = min(col_low + J, ncols_dst);
        int64_t offset_dst = (int64_t)jt * J * stride_col_dst;

        if (ids_dst) {
            const MmidTileSpec tsj = tile_spec[jt];
            zt = tsj.expert;
            col_low = tsj.col_low;
            col_high = tsj.col_high;
            offset_dst = 0;

            if (col_low == col_high) {
                return;
            }

            // The memory layout for the fixup buffer is always contiguous, therefore reset ids:
            __syncthreads();
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps * warp_size) {
                const int j = j0 + threadIdx.y * warp_size + threadIdx.x;

                if (j0 + nwarps * warp_size > J && j >= J) {
                    break;
                }

                ids_dst_shared[j] = j;
            }
            __syncthreads();
        }

        const int offset_y = col_low * (sizeof(block_q8_1_mmq) / sizeof(int));
        offset_dst += it * I;

        const int tile_x_i_max = nrows_x - it * I - 1;
        const int offset_x = zt * stride_channel_x + it * I * stride_row_x;

        // The last index writes its data to the fixup buffer to avoid data races with other blocks.
        mul_mat_q_process_tile<type, J, fallback, true>(x, offset_x, y + offset_y, ids_dst_shared, dst + offset_dst,
                                                        tmp_fixup, stride_row_x, ncols_y, stride_col_dst,
                                                        tile_x_i_max, col_high - col_low, kb0_start, kb0_stop);
    }
}

template <QuantType type, int J, bool fallback>
__launch_bounds__(mmq_get_config(type, J, fallback).nthreads / 2, 1) __global__
    void mul_mat_q_stream_k_fixup(const int32_t* __restrict__ ids_dst, const MmidTileSpec* __restrict__ tile_spec,
                                  float* __restrict__ dst, const float* __restrict__ tmp_last_tile,
                                  const uint3 blocks_per_ne00, const int nrows_x, const int ncols_dst,
                                  const int stride_col_dst, const uint3 ntj) {
    if constexpr (mmq_get_config(type, J, fallback).J == 0 || !mmq_get_config(type, J, fallback).stream_k) {
        NO_DEVICE_CODE;
        return;
    } else {
        constexpr int warp_size = WARP_SIZE;
        constexpr int nwarps = mmq_get_config(type, J, fallback).nthreads / 2 / warp_size;
        constexpr int I = mmq_get_config(type, J, fallback).I;
        constexpr int qk = QuantTraits<type>::qk;
        constexpr int blocks_per_iter = MMQ_ITER_K / qk;

        float sum[J / nwarps] = {0.0f};
        const int i = blockIdx.y * warp_size + threadIdx.x;

        const int nti = (nrows_x + I - 1) / I;

        const int bidx0 = blockIdx.x;

        // kbc == k block continuous, current index in continuous ijk space.
        int kbc0 = int64_t(blockIdx.x) * (ntj.z * nti * blocks_per_ne00.z) / gridDim.x;
        int kbc0_stop = int64_t(blockIdx.x + 1) * (ntj.z * nti * blocks_per_ne00.z) / gridDim.x;

        kbc0 -= fastmodulo(kbc0, blocks_per_ne00) % blocks_per_iter;
        kbc0_stop -= fastmodulo(kbc0_stop, blocks_per_ne00) % blocks_per_iter;

        const bool did_not_have_any_data = kbc0 == kbc0_stop;
        const bool wrote_beginning_of_tile = fastmodulo(kbc0, blocks_per_ne00) == 0;
        const bool did_not_write_last = fastdiv(kbc0, blocks_per_ne00) == fastdiv(kbc0_stop, blocks_per_ne00) &&
                                        fastmodulo(kbc0_stop, blocks_per_ne00) != 0;
        if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last) {
            return;
        }

        bool any_fixup = false;

        // Iterate over previous blocks and sum up partial sums written to fixup buffer.
        // All CUDA blocks that get here must have a previous block that needs a fixup.
        int bidx = bidx0 - 1;
        int kbc_stop = kbc0;
        while (true) {
            int kbc = int64_t(bidx) * (ntj.z * nti * blocks_per_ne00.z) / gridDim.x;
            kbc -= fastmodulo(kbc, blocks_per_ne00) % blocks_per_iter;

            if (kbc == kbc_stop) { // Did not have any data.
                bidx--;
                kbc_stop = kbc;
                continue;
            }

            any_fixup = true;

#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps) {
                const int j = j0 + threadIdx.y;

                sum[j0 / nwarps] += tmp_last_tile[bidx * (J * I) + j * I + i];
            }

            // If this block started in a previous tile we are done and don't need to combine additional partial
            // results.
            if (fastmodulo(kbc, blocks_per_ne00) == 0 || fastdiv(kbc, blocks_per_ne00) < fastdiv(kbc0, blocks_per_ne00)) {
                break;
            }
            bidx--;
            kbc_stop = kbc;
        }

        if (!any_fixup) {
            return;
        }

        const uint2 tmp2 = fast_div_modulo(fastdiv(kbc0, blocks_per_ne00), ntj);
        const int jt = tmp2.y;
        const int it = tmp2.x;

        if (!ids_dst) {
            const int64_t offset_dst = (int64_t)jt * J * stride_col_dst + it * I;
            dst += offset_dst;

            const int i_max = nrows_x - it * I - 1;
            const int j_sup = ncols_dst - jt * J;
            if (fallback && i > i_max) {
                return;
            }

#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps) {
                const int j = j0 + threadIdx.y;

                if (j >= j_sup) {
                    return;
                }

                dst[j * stride_col_dst + i] += sum[j0 / nwarps];
            }
            return;
        }

        __shared__ int ids_dst_shared[J];
        const MmidTileSpec tsj = tile_spec[jt];
        const int col_low = tsj.col_low;
        const int col_high = tsj.col_high;
        const int j_sup = col_high - col_low;

        if (j_sup <= 0) {
            return;
        }

        for (int j = threadIdx.y * warp_size + threadIdx.x; j < J; j += nwarps * warp_size) {
            ids_dst_shared[j] = ids_dst[col_low + j];
        }
        __syncthreads();

        const int offset_dst = it * I;
        dst += offset_dst;

        const int i_max = nrows_x - it * I - 1;
        if (fallback && i > i_max) {
            return;
        }

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;

            if (j >= j_sup) {
                return;
            }

            dst[ids_dst_shared[j] * stride_col_dst + i] += sum[j0 / nwarps];
        }
    }
}

// The tile widths with a config on some architecture: all of them without the fallback, the powers of 2 with it.
#define AM_MMQ_TILE_WIDTHS(X) X(8) X(16) X(24) X(32) X(40) X(48) X(64) X(80) X(96) X(112) X(128)
#define AM_MMQ_TILE_WIDTHS_FALLBACK(X) X(8) X(16) X(32) X(64) X(128)

template <QuantType type, int J, bool fallback>
void launch_mul_mat_q(const MmqArgs& args, cudaStream_t stream) {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const int arch = highest_compiled_arch(info.cc_major * 100 + info.cc_minor * 10);
    const int nsm = info.sm_count;

    const MmqConfig config = mmq_config_for_arch(arch, type, J, fallback);
    const int nwarps = config.nthreads / WARP_SIZE;
    const size_t nbytes_shared = mmq_nbytes_shared<type>(config, arch);

    const dim3 block_dims(WARP_SIZE, unsigned(nwarps), 1);

    const int nti = int((args.nrows_x + config.I - 1) / config.I);
    const dim3 block_nums_xy_tiling(unsigned(args.ntj), unsigned(nti), 1);

    const uint3 blocks_per_ne00_fd = init_fastdiv_values(uint64_t(args.ncols_x / QuantTraits<type>::qk));
    const uint3 ntj_fd = init_fastdiv_values(uint64_t(args.ntj));

    if (!config.stream_k) {
        if (nti > 65535)
            fatal("mul_mat_q: {} row tiles exceed the grid's y limit", nti);
        mul_mat_q<type, J, fallback><<<block_nums_xy_tiling, block_dims, nbytes_shared, stream>>>(
            args.x, args.y, args.ids_dst, args.tile_spec, args.dst, nullptr, blocks_per_ne00_fd, int(args.nrows_x),
            int(args.ncols_dst), int(args.stride_row_x), int(args.ncols_y), int(args.stride_col_dst),
            int(args.stride_channel_x), ntj_fd);
        return;
    }

    // Stream-K adds scheduling and fixup overhead when regular tiling already provides enough parallel work.
    const int ntiles_dst = int(args.ntj) * nti;
    const int tiles_nwaves = (ntiles_dst + nsm - 1) / nsm;
    const int tiles_efficiency_percent = 100 * ntiles_dst / (nsm * tiles_nwaves);
    const int k_chunks = int((args.ncols_x + MMQ_ITER_K - 1) / MMQ_ITER_K);

    if (int64_t(ntiles_dst) * blocks_per_ne00_fd.z >= (int64_t(1) << 30))
        fatal("mul_mat_q: {} tiles x {} blocks overflow the stream-k index", ntiles_dst, blocks_per_ne00_fd.z);

    const int nwork = ntiles_dst * k_chunks; // Maximum number of CUDA blocks that can do useful work.
    const int nblocks_stream_k = tiles_efficiency_percent >= 90 ? ntiles_dst : std::min(nsm, nwork);
    const dim3 block_nums_stream_k(unsigned(nblocks_stream_k), 1, 1);

    const bool fixup_needed = ntiles_dst % nblocks_stream_k != 0;

    mul_mat_q<type, J, fallback><<<block_nums_stream_k, block_dims, nbytes_shared, stream>>>(
        args.x, args.y, args.ids_dst, args.tile_spec, args.dst, args.tmp_fixup, blocks_per_ne00_fd, int(args.nrows_x),
        int(args.ncols_dst), int(args.stride_row_x), int(args.ncols_y), int(args.stride_col_dst),
        int(args.stride_channel_x), ntj_fd);

    if (!fixup_needed) {
        return;
    }

    const dim3 block_nums_fixup(block_nums_stream_k.x, unsigned(config.I / WARP_SIZE), 1);
    const dim3 block_dims_fixup(block_dims.x, unsigned(nwarps / 2), block_dims.z);
    gpu::check_last_error("mul_mat_q");
    mul_mat_q_stream_k_fixup<type, J, fallback><<<block_nums_fixup, block_dims_fixup, 0, stream>>>(
        args.ids_dst, args.tile_spec, args.dst, args.tmp_fixup, blocks_per_ne00_fd, int(args.nrows_x),
        int(args.ncols_dst), int(args.stride_col_dst), ntj_fd);
}

template <QuantType type>
void mul_mat_q_case(const MmqArgs& args, cudaStream_t stream) {
    if (mmq_needs_fallback(args.nrows_x)) {
        switch (args.J) {
#define AM_CASE_(J)                                                                                                    \
    case J:                                                                                                            \
        launch_mul_mat_q<type, J, true>(args, stream);                                                                 \
        return;
            AM_MMQ_TILE_WIDTHS_FALLBACK(AM_CASE_)
#undef AM_CASE_
        }
    } else {
        switch (args.J) {
#define AM_CASE_(J)                                                                                                    \
    case J:                                                                                                            \
        launch_mul_mat_q<type, J, false>(args, stream);                                                                \
        return;
            AM_MMQ_TILE_WIDTHS(AM_CASE_)
#undef AM_CASE_
        }
    }
    fatal("mul_mat_q: no kernel for tile width {}", args.J);
}

template <QuantType type>
void mmq_init_type() {
    const int smpbo = int(gpu::current_device_info().smem_per_block_optin);
#define AM_INIT_(J)                                                                                                    \
    cudaFuncSetAttribute(mul_mat_q<type, J, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smpbo);
    AM_MMQ_TILE_WIDTHS(AM_INIT_)
#undef AM_INIT_
#define AM_INIT_(J)                                                                                                    \
    cudaFuncSetAttribute(mul_mat_q<type, J, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smpbo);
    AM_MMQ_TILE_WIDTHS_FALLBACK(AM_INIT_)
#undef AM_INIT_
}

} // namespace am::kernels
