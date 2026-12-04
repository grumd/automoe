#pragma once

// Activation quantization to q8_1, ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, files ggml/src/ggml-cuda/quantize.cu and quantize.cuh. MIT license,
// Copyright (c) 2023-2026 The ggml authors. Trimmed to fp32 activations in 2D.

#include "kernels/quant/mmq_common.cuh"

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

} // namespace am::kernels
