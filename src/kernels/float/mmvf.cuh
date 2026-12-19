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
#define MMVF_MAX_MATRICES 6           // most matrices sharing one input vector in one fused launch

// dst[t, o] = sum_i x[o, i] * y[t, i] for t < ncols_dst, with F32, F16 or BF16 weights and fp32 activations. Any row
// count; ncols_x must be even. Up to MMVF_ONE_ROW_MAX_BATCH_SIZE tokens this is ggml's kernel. Past that, each block
// takes several rows and a chunk of the tokens, so that the rows share each load of y; that variant is automoe's own
// and its sums meet in another order than ggml's.
//
// With ids (an expert bank), each (token, route) column t * n_routes + j reads matrix ids[t * ids_stride + j] of the
// bank, the activations of token t, and writes n_out floats at (t * n_routes + j) * n_out. A negative id skips the
// column. The routed launch takes several rows per block like the multi-token variant; its sums meet in another order
// than ggml's per-row routed kernel.
struct MmvfArgs {
    QuantType type; // F32, F16 or BF16
    const void* x;
    const int64_t* x_offsets = nullptr; // optional device array [n_matrices] of byte offsets from x (ids only)
    const float* y;
    const int32_t* ids; // nullptr for a plain matmul
    float* dst;
    int64_t ncols_x;        // n_in
    int64_t nrows_x;        // n_out
    int ncols_dst;          // tokens, <= MMVF_MAX_BATCH_SIZE without ids
    int64_t stride_row_x;   // in elements
    int64_t stride_col_y;   // in floats, between tokens
    int64_t stride_col_dst; // in floats, between tokens
    // ids only:
    int64_t stride_channel_x;   // in elements, between matrices of the bank
    int64_t stride_channel_dst; // in floats, between routes (n_out)
    int64_t ids_stride;         // between tokens in ids (n_routes)
};

void mul_mat_vec_f(const MmvfArgs& args, cudaStream_t stream);

// The blocks a call with these sizes launches.
int64_t mul_mat_vec_f_blocks(int64_t nrows_x, int ncols_dst);

// The same float matvec for up to MMVF_MAX_MATRICES matrices of one type sharing the activation columns y (ncols_dst
// <= MMVF_ONE_ROW_MAX_BATCH_SIZE). The matrix rows are concatenated into one output-row space; each block computes
// several rows from any of the matrices, loading each y fragment once for all of them. The grid is fixed by the
// shapes (no values), so it captures in CUDA graphs.
struct MmvfMultiArgs {
    QuantType type; // F32, F16 or BF16, the same for every matrix
    const void* const* x;        // [n_matrices] device pointers to weight matrices
    const int64_t* nrows_x;      // [n_matrices] output rows (n_out)
    const int64_t* stride_row_x; // [n_matrices] in elements
    float* const* dst;           // [n_matrices] dst[t, o] at t * nrows_x[m] + o
    const float* y;              // [ncols_dst, ncols_x], stride_col_y floats between tokens
    int64_t ncols_x;             // n_in (even)
    int n_matrices;              // 1..MMVF_MAX_MATRICES
    int ncols_dst;               // tokens, 1..MMVF_ONE_ROW_MAX_BATCH_SIZE
    int64_t stride_col_y;        // in floats, between tokens
};

void mul_mat_vec_f_multi(const MmvfMultiArgs& args, cudaStream_t stream);

} // namespace am::kernels
