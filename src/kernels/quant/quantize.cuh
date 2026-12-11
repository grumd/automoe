#pragma once

// Activation quantization to q8_1, ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, files ggml/src/ggml-cuda/quantize.cu and quantize.cuh. MIT license,
// Copyright (c) 2023-2026 The ggml authors. Trimmed to fp32 activations in 2D and the int8 MMA few-row layout.

#include "kernels/quant/mmq_common.cuh"
#include "kernels/quant/mmq_few_dot.cuh"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

#define CUDA_QUANTIZE_BLOCK_SIZE 256
#define CUDA_QUANTIZE_BLOCK_SIZE_MMQ 128

static_assert(MATRIX_ROW_PADDING % CUDA_QUANTIZE_BLOCK_SIZE == 0);
static_assert(MATRIX_ROW_PADDING % (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ) == 0);

// The mmvq layout: nrows rows of ne0 (padded) values as block_q8_1, from x rows of ne00 values with row stride s01.
void quantize_row_q8_1(const float* x, void* vy, int64_t ne00, int64_t s01, int64_t ne0, int64_t nrows,
                       cudaStream_t stream);

// Device side of the same bytes, for a producer that writes its activation's q8_1 copy in the same launch (Q8_1Out).
// `lane` is the value's position in its 32-value block (all lanes of a warp must call this together).
static __device__ __forceinline__ void q8_1_store_block(float v, int lane, block_q8_1* dst) {
    const float amax = warp_reduce_max<QK8_1>(fabsf(v));
    const float d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : int8_t(roundf(v / d));
    const int sum = warp_reduce_sum<QK8_1, true>(int(q));
    dst->qs[lane] = q;
    if (lane == 0)
        dst->ds = make_half2(d, d * float(sum));
}

// One value of a flat producer whose output is [n_tokens, n_in]: thread `idx` holds value `idx`, and every warp
// covers one 32-value block. n_in must be a multiple of 32; a row shorter than MATRIX_ROW_PADDING gets its tail
// blocks written as zeros by the warp that holds the row's first blocks.
static __device__ __forceinline__ void q8_1_store_flat(float v, int64_t idx, int64_t n_in, void* q8_1) {
    const int64_t t = idx / n_in;
    const int64_t i = idx - t * n_in;
    const int64_t blocks = n_in / QK8_1;
    const int64_t padded = AM_PAD(n_in, int64_t(MATRIX_ROW_PADDING)) / QK8_1;
    block_q8_1* row = static_cast<block_q8_1*>(q8_1) + t * padded;
    const int lane = int(i & (QK8_1 - 1));
    const int64_t b = i / QK8_1;
    q8_1_store_block(v, lane, row + b);
    if (padded > blocks && b < padded - blocks)
        q8_1_store_block(0.0f, lane, row + blocks + b);
}

// A norm block's whole row of `ncols` values into the q8_1 copy of the consumer's [n_tokens, n_in] activation:
// output row `row_index` starts at value row_index * ncols. ncols must be a multiple of 32 and n_in a multiple of
// ncols; `n_warps` is the block's warp count.
static __device__ __forceinline__ void q8_1_store_norm_row(const float* row, int64_t row_index, int ncols, int64_t n_in,
                                                           void* q8_1, int n_warps) {
    const int64_t first = row_index * ncols;
    const int64_t t = first / n_in;
    const int64_t off = first - t * n_in;
    const int64_t padded = AM_PAD(n_in, int64_t(MATRIX_ROW_PADDING)) / QK8_1;
    block_q8_1* dst = static_cast<block_q8_1*>(q8_1) + t * padded + off / QK8_1;
    const int warp = int(threadIdx.x) / WARP_SIZE;
    const int lane = int(threadIdx.x) % WARP_SIZE;
    const int nb = ncols / QK8_1;
    for (int b = warp; b < nb; b += n_warps)
        q8_1_store_block(row[b * QK8_1 + lane], lane, dst + b);
}

// The mmq layout (block_q8_1_mmq, transposed by blocks of 128 values) of nrows rows of x.
void quantize_mmq_q8_1(const float* x, void* vy, MmqDsLayout ds_layout, int64_t ne00, int64_t s01, int64_t ne0,
                       int64_t nrows, cudaStream_t stream);

// The mmq layout for routed matmuls: quantizes each of n_tokens rows of x once and writes it to the n_routes compact
// rows ids_inv[t * n_routes + j] of the nrows_dst rows of vy.
void quantize_scatter_mmq_q8_1(const float* x, const int32_t* ids_inv, void* vy, MmqDsLayout ds_layout, int64_t ne00,
                               int64_t stride_token, int64_t ne0, int64_t n_tokens, int64_t nrows_dst, int n_routes,
                               cudaStream_t stream);

// The few-row MMQ layout (mmq_few_dot.cuh) of ne1 rows of x; columns up to the next multiple of MMQ_FEW_NCOLS are
// zero.
void quantize_mmq_few_q8_1(const float* x, void* vy, MmqDsLayout ds_layout, int64_t ne00, int64_t s01, int64_t ne1,
                           cudaStream_t stream);

// Routed few-row MMQ: sorts the n_tokens * n_routes entries of ids into pairs (mmq_few_dot.cuh) and quantizes the
// token row of each entry into its pair's column. Entries with an id outside [0, n_matrices) are skipped. Needs
// n_tokens <= 32 (a bit per token).
void quantize_mmq_few_id_q8_1(const float* x, const int32_t* ids, void* vy, int* pairs, MmqDsLayout ds_layout,
                              int64_t ne00, int64_t stride_token, int n_matrices, int n_routes, int n_tokens,
                              int npairs_max, cudaStream_t stream);

} // namespace am::kernels
