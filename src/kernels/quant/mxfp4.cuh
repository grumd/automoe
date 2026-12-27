#pragma once

// Native MXFP4 dense/routed matmuls (quant/mxfp4.cu). MXFP4 is kept off the int8 mmvq/MMQ dispatch lists because its
// 17-byte blocks make row and matrix starts unaligned for bf16/int8 tile loads; these kernels decode the packed
// blocks on the fly and are called directly from matmul.cu.

#include "kernels/kernels.h"

#include <cstddef>
#include <cstdint>

namespace am::kernels {

// Routed calls with at most this many (token, route) rows use the fp32 small-batch kernels (with expert deduplication
// into groups of up to 4 routes when n_rows exceeds the single-token threshold); larger calls sort routes by matrix and
// share each decoded weight tile across a 128-row token tile.
inline constexpr int64_t kMxfp4RoutedSmallMaxRows = 128;

// Caches per-device kernel occupancy for MXFP4 launches; once per device at startup.
void mxfp4_init();

// Recomputed on the host and in the workspace query; both must agree.
size_t mxfp4_matmul_ids_workspace_bytes(int64_t n_matrices, int64_t n_rows);

// x: [n_tokens, n_in], y: [n_tokens, n_out].
void mxfp4_matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, cudaStream_t stream);

// x: [n_tokens, n_in]; ids: [n_tokens, n_routes]; y: [(t * n_routes + j), n_out]. Routes with id < 0 are skipped.
void mxfp4_matmul_ids(const BankView& bank, const float* x, const int32_t* ids, int64_t n_tokens, int n_routes,
                      float* y, Workspace ws, cudaStream_t stream);

} // namespace am::kernels
