#pragma once

// Matrix-vector products for few tokens (mmvq), ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at
// commit c59af87cb91392d754ec61674829e3cd2644682c, file ggml/src/ggml-cuda/mmvq.cu. MIT license,
// Copyright (c) 2023-2026 The ggml authors.

#include "gguf/quant.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

#define MMVQ_MAX_BATCH_SIZE 8 // most tokens per mmvq launch

// dst[t, o] = sum_i x[o, i] * y[t, i] for t < ncols_dst, with y in the q8_1 row layout (quantize_row_q8_1).
// With ids (routed), token t and route j use matrix ids[t * ids_stride + j] of the bank and write row
// t * stride_col_dst + j * stride_channel_dst; routes with a negative id are skipped.
struct MmvqArgs {
    QuantType type;
    const void* x;      // weights, matrix 0 of the bank with ids
    const void* y;      // q8_1 activations
    const int32_t* ids; // nullptr for a plain matmul
    float* dst;
    int ncols_x;        // n_in
    int nrows_x;        // n_out
    int ncols_dst;      // tokens, <= MMVQ_MAX_BATCH_SIZE
    int stride_row_x;   // in blocks
    int stride_col_y;   // in q8_1 blocks, between tokens
    int stride_col_dst; // in floats, between tokens
    // ids only:
    int nchannels_dst;      // routes per token
    int stride_channel_x;   // in blocks, between matrices of the bank
    int stride_channel_dst; // in floats, between routes
    int ids_stride;         // between tokens in ids
};

void mul_mat_vec_q(const MmvqArgs& args, cudaStream_t stream);

} // namespace am::kernels
