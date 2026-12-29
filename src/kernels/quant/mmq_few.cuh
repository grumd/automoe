#pragma once

// Few-row MMQ for 2 to 24 activation columns (Ampere+), ported from llama.cpp (https://github.com/ggml-org/llama.cpp)
// at commit c59af87cb91392d754ec61674829e3cd2644682c, file ggml/src/ggml-cuda/mmq-few.cu. MIT license,
// Copyright (c) 2023-2026 The ggml authors.

#include "gguf/quant.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>
#include <vector_types.h>

namespace am::kernels {

// dst[c, o] = sum_i x[o, i] * y[c, i] for the ncols_dst columns c of y (quantize_mmq_few_q8_1). Routed, with pairs:
// entry e = t * n_routes + j of pair p uses its matrix and writes row t * stride_channel_dst + j * stride_col_dst.
struct MmqFewArgs {
    QuantType type;
    const char* x;    // weights, matrix 0 of the bank when routed
    const int4* y;    // activations
    const int* pairs; // routed: from quantize_mmq_few_id_q8_1, else nullptr
    float* dst;
    int n_in;
    int nrows_x;              // n_out
    int ncols_dst;            // tokens; routed: n_routes
    int64_t stride_row_x;     // in bytes
    int stride_col_dst;       // in floats
    int64_t stride_channel_x; // routed: bytes between matrices
    int stride_channel_dst;   // routed: floats between tokens
    int npairs_max;           // routed
    float out_scale = 1.0f;   // dense output multiplier (NVFP4 .scale)
    const float* scales = nullptr;      // routed per-expert output multipliers
    const int32_t* scale_ids = nullptr; // optional logical expert ids for `scales`
};

// Whether the few-row MMQ can multiply this weight with ncols columns (routed: tokens), apart from the device and
// the per-type thresholds (matmul.cu): row length, whole ring stages, alignment.
bool mmq_few_fits(QuantType type, int64_t n_in, int64_t n_out, int64_t ncols, bool routed, const void* x,
                  uint64_t row_bytes, uint64_t matrix_bytes);

// Bytes of activations for ncols dense columns.
size_t mmq_few_y_bytes(int64_t n_in, int64_t ncols);

// Routed: most pairs that n_tokens tokens with n_routes routes over n_matrices can need, and their activation bytes.
int mmq_few_npairs_max(int64_t n_matrices, int64_t n_tokens, int n_routes);
size_t mmq_few_id_y_bytes(int64_t n_in, int npairs_max);

void mul_mat_q_few(const MmqFewArgs& args, cudaStream_t stream);

// Lets every few-row kernel use the shared memory it needs; once per device at startup, on Ampere+ devices only.
void mmq_few_init();

} // namespace am::kernels
