#pragma once

// Tiled GEMMs of float weights for prefill-sized batches. ggml uses cuBLAS here, which automoe doesn't depend on.

#include "gguf/quant.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// y[t, o] = sum_i w[o, i] * x[t, i] for t < n_tokens, fp32 accumulation, deterministic.
// With tensor_cores, F16 and BF16 run on the mma kernel with x rounded to the weight's type per tile and the tail of a
// K tile past n_in zero-filled; otherwise (and always for F32) they run in fp32 on the SIMT cores. Weights and x
// 16-byte aligned, n_in a multiple of 16, any n_out and n_tokens.
struct GemmArgs {
    QuantType type; // F32, F16 or BF16
    const void* w;
    const float* x;
    float* y;
    int64_t n_in;
    int64_t n_out;
    int64_t n_tokens;
    int64_t stride_row_w; // in elements
    bool tensor_cores;    // F16/BF16 on the mma kernel (Ampere+ only); else the SIMT kernel
};

void gemm(const GemmArgs& args, cudaStream_t stream);

} // namespace am::kernels
