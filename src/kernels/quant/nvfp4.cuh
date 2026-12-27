#pragma once

// Native NVFP4 (UE4M3-scaled E2M1 nibbles, 36 bytes per 64 values) dense/routed matmuls (quant/nvfp4.cu).
// NVFP4 stays off the int8 mmvq/MMQ dispatch lists: small batches use fp32 activations (higher precision than
// Q8_1) and larger batches decode weights into BF16 (sm_80+) or FP16 (sm_75) tensor-core tiles with fp32
// accumulation.

#include "kernels/kernels.h"

#include <cstddef>
#include <cstdint>

namespace am::kernels {

inline constexpr int64_t kNvfp4RoutedSmallMaxRows = 128;

// Caches per-device kernel occupancy for NVFP4 launches; once per device at startup.
void nvfp4_init();

// Recomputed on the host and in the workspace query; both must agree.
size_t nvfp4_matmul_ids_workspace_bytes(int64_t n_matrices, int64_t n_rows);

// x: [n_tokens, n_in], y: [n_tokens, n_out].
void nvfp4_matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, cudaStream_t stream);

// x: [n_tokens, n_in]; ids: [n_tokens, n_routes]; y: [(t * n_routes + j), n_out]. Routes with id < 0 are skipped.
void nvfp4_matmul_ids(const BankView& bank, const float* x, const int32_t* ids, int64_t n_tokens, int n_routes,
                      float* y, Workspace ws, cudaStream_t stream);

} // namespace am::kernels
