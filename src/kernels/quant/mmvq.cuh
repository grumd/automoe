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
// With ids (routed), token t and route j use matrix ids[t * ids_stride + j] of the bank, read activation row
// t * stride_col_y + j * stride_channel_y, and write row t * stride_col_dst + j * stride_channel_dst; routes with
// a negative id are skipped.
struct MmvqArgs {
    QuantType type;
    const void* x;                      // weights, matrix 0 of the bank with ids
    const int64_t* x_offsets = nullptr; // optional device array [n_matrices] of byte offsets from x (ids only)
    const void* y;                      // q8_1 activations
    const int32_t* ids; // nullptr for a plain matmul
    float* dst;
    int ncols_x;        // n_in
    int nrows_x;        // n_out
    int ncols_dst;      // tokens, <= MMVQ_MAX_BATCH_SIZE
    int stride_row_x;   // in blocks
    int stride_col_y;   // in q8_1 blocks, between tokens
    int stride_col_dst; // in floats, between tokens
    // ids only:
    int nchannels_dst;        // routes per token
    int stride_channel_x;     // in blocks, between matrices of the bank
    int stride_channel_dst;   // in floats, between routes
    int ids_stride;           // between tokens in ids
    int stride_channel_y = 0; // in q8_1 blocks, between routes of one token (0 when shared across routes)
    float out_scale = 1.0f;   // dense output multiplier (NVFP4 .scale)
    const float* scales = nullptr;      // routed per-expert output multipliers
    const int32_t* scale_ids = nullptr; // optional logical expert ids for `scales`
};

// How one mmvq launch divides its work. nwarps warps per block split each row's K; a block computes rows_per_block
// consecutive rows, and every thread accumulates all of them. The exception is the one-token plan whose
// rows_per_block is the block's warp count (a row a single warp's K pass spans): each warp then owns one row, which
// leaves no warp idle and sums each row with exactly the lanes the one-row plan uses - the old layout's other warps
// added exact zeros, so the output bits do not change. rows_per_block need not divide nwarps. Both are compile-time
// kernel parameters and only reassign work, never the per-row formula.
struct MmvqPlan {
    int nwarps = 0;
    int rows_per_block = 0;
};

// The plan the shape takes from its type, token count and row length (the routed multi-token kernel has its own fixed
// layout).
MmvqPlan mmvq_plan(QuantType type, int ncols_dst, int64_t n_in);

// `plan` overrides the shape's plan; the default carries it. Only the shape gate and the schedule-parity test pass
// one: the model takes the plan mmvq_plan picks.
void mul_mat_vec_q(const MmvqArgs& args, cudaStream_t stream, MmvqPlan plan = {});

// The kernel's contract for the paired launch: same type, n_in, tokens, weight row stride and activation stride, the
// same q8_1 buffer (only one is read), and no routed ids. `tests/kernels/mmvq_schedule_test.cu` checks it.
bool mmvq_pair_fits(const MmvqArgs& a, const MmvqArgs& b);

// Two dense calls that read the same q8_1 activations, in one launch (the model's gate/up, k/v and qkv/beta pairs;
// the second matrix may have its own n_out and output stride). Every row is computed by the single call's code.
void mul_mat_vec_q_pair(const MmvqArgs& a, const MmvqArgs& b, cudaStream_t stream);

constexpr int kMmvqMultiMax = 6;

// Up to kMmvqMultiMax dense calls that share the same type, n_in, token count, weight row stride and q8_1 activations,
// in one launch. Every row is computed by the single call's code, so outputs are bit-identical to individual launches.
struct MmvqMultiArgs {
    QuantType type = QuantType::F32;
    const void* y = nullptr;
    int ncols_x = 0;
    int ncols_dst = 0;
    int stride_row_x = 0;
    int stride_col_y = 0;
    int n_matrices = 0;
    const void* x[kMmvqMultiMax] = {};
    float* dst[kMmvqMultiMax] = {};
    int nrows_x[kMmvqMultiMax] = {};
    int stride_col_dst[kMmvqMultiMax] = {};
    float out_scale[kMmvqMultiMax] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
};

void mul_mat_vec_q_multi(const MmvqMultiArgs& args, cudaStream_t stream);

} // namespace am::kernels
