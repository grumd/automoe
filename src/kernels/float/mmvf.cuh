#pragma once

// Matrix-vector products of float weights for few tokens (mmvf), ported from llama.cpp
// (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c, file
// ggml/src/ggml-cuda/mmvf.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "gguf/quant.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

#define MMVF_MAX_BATCH_SIZE 8        // most tokens per mmvf launch (ggml's kernel, a block per row)
#define MMVF_MULTI_ROWS 4            // rows per block of the multi-row variant
#define MMVF_MULTI_MAX_BATCH_SIZE 16 // most tokens per multi-row launch

// dst[t, o] = sum_i x[o, i] * y[t, i] for t < ncols_dst, with F32 or BF16 weights and fp32 activations. Any row
// count; ncols_x must be even. multi_row takes MMVF_MULTI_ROWS rows per block instead of one: it re-reads y that many
// times less, but it is not ggml's kernel (its sums meet in another order).
struct MmvfArgs {
    QuantType type; // F32 or BF16
    const void* x;
    const float* y;
    float* dst;
    int64_t ncols_x;        // n_in
    int64_t nrows_x;        // n_out
    int ncols_dst;          // tokens, <= MMVF_MAX_BATCH_SIZE (MMVF_MULTI_MAX_BATCH_SIZE with multi_row)
    int64_t stride_row_x;   // in elements
    int64_t stride_col_y;   // in floats, between tokens
    int64_t stride_col_dst; // in floats, between tokens
    bool multi_row = false;
};

void mul_mat_vec_f(const MmvfArgs& args, cudaStream_t stream);

} // namespace am::kernels
