#pragma once

// Matrix-vector products of float weights for few tokens (mmvf), ported from llama.cpp
// (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c, file
// ggml/src/ggml-cuda/mmvf.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "gguf/quant.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

#define MMVF_ONE_ROW_MAX_BATCH_SIZE 8 // ggml's MMVF_MAX_BATCH_SIZE: up to here a block per row, ggml's kernel
#define MMVF_MAX_BATCH_SIZE 32        // most tokens per launch

// dst[t, o] = sum_i x[o, i] * y[t, i] for t < ncols_dst, with F32, F16 or BF16 weights and fp32 activations. Any row
// count; ncols_x must be even. Up to MMVF_ONE_ROW_MAX_BATCH_SIZE tokens this is ggml's kernel. Past that, each block
// takes several rows and a chunk of the tokens, so that the rows share each load of y; that variant is automoe's own
// and its sums meet in another order than ggml's.
struct MmvfArgs {
    QuantType type; // F32, F16 or BF16
    const void* x;
    const float* y;
    float* dst;
    int64_t ncols_x;        // n_in
    int64_t nrows_x;        // n_out
    int ncols_dst;          // tokens, <= MMVF_MAX_BATCH_SIZE
    int64_t stride_row_x;   // in elements
    int64_t stride_col_y;   // in floats, between tokens
    int64_t stride_col_dst; // in floats, between tokens
};

void mul_mat_vec_f(const MmvfArgs& args, cudaStream_t stream);

// The blocks a call with these sizes launches.
int64_t mul_mat_vec_f_blocks(int64_t nrows_x, int ncols_dst);

} // namespace am::kernels
