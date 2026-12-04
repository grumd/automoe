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
