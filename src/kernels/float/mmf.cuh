#pragma once

// Small-batch matmul of BF16 weights on tensor cores (mmf), ported from llama.cpp
// (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c, files
// ggml/src/ggml-cuda/mmf.cuh and mmf.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "gguf/quant.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

#define MMF_ROWS_PER_BLOCK 32 // rows per block; the row count must be a multiple
#define MMF_MAX_COLS 16       // most tokens per mmf launch

// dst[t, o] = sum_i x[o, i] * y[t, i] for t < ncols_dst, with BF16 or F16 weights and fp32 activations (converted to
// the weight's type on the fly). Ampere+ only.
struct MmfArgs {
    QuantType type; // BF16 or F16
    const void* x;
    const float* y;
    float* dst;
    int64_t ncols_x;        // n_in, a multiple of 64
    int64_t nrows_x;        // n_out, a multiple of MMF_ROWS_PER_BLOCK
    int ncols_dst;          // tokens, <= MMF_MAX_COLS
    int64_t stride_row_x;   // in elements, even
    int64_t stride_col_y;   // in floats, even
    int64_t stride_col_dst; // in floats
};

// The shapes the kernel takes (ggml_cuda_should_use_mmf for BF16 and F16 on NVIDIA).
bool mmf_fits(int64_t n_in, int64_t n_out, int64_t n_tokens);

void mul_mat_f(const MmfArgs& args, cudaStream_t stream);

} // namespace am::kernels
