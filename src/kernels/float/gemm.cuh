#pragma once

// Tiled GEMMs of float weights for prefill-sized batches. ggml uses cuBLAS here, which doesn't allow.

#include "base/result.h"
#include "gguf/quant.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// y[t, o] = sum_i w[o, i] * x[t, i] for t < n_tokens, fp32 accumulation, deterministic.
// BF16 runs on tensor cores (Ampere+) with x rounded to bf16 per tile; F32 (and BF16 before Ampere) runs in fp32 on
// the SIMT cores. Weights and x 16-byte aligned, n_in a multiple of 32, any n_out and n_tokens.
struct GemmArgs {
    QuantType type; // F32 or BF16
    const void* w;
    const float* x;
    float* y;
    int64_t n_in;
    int64_t n_out;
    int64_t n_tokens;
    int64_t stride_row_w; // in elements
};

// Once per device at startup (kernels::init): the shared memory opt-ins of the GEMM kernels.
Status gemm_init();

void gemm(const GemmArgs& args, cudaStream_t stream);

} // namespace am::kernels
