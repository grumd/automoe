#pragma once

// RMS norm family: plain, per-head (Q/K, indexer), per-stream (HC, PLE), gated (GDN out norm),
// and scaled without gamma (GDN q/k L2 norm).

#include "kernels/q8_1_out.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

struct RmsNormEpilogue {
    // Optional [n_rows, row_size] gate: multiply the normed output by sigmoid(gate).
    const float* gate = nullptr;
    // Optional constant output scale (e.g. 1/sqrt(G) for the GDN q/k L2 norm).
    float scale = 1.0f;
    // Element stride between rows of x; 0 means contiguous (row_size).
    int64_t x_stride = 0;
    // Optional 2D outer stride for x and gate when rows are packed in groups of `group_rows`
    // (e.g. n_k_heads Q/K rows inside [T, conv_dim], or n_v_heads Z rows inside [T, conv_dim + value_dim]):
    // for group g = row / group_rows and inner r = row % group_rows:
    //   x_row    = x    + g * x_group_stride    + r * x_stride
    //   gate_row = gate + g * gate_group_stride + r * row_size
    // When group_rows == 0, indexing is flat: x + row * x_stride, gate + row * row_size.
    int64_t group_rows = 0;
    int64_t x_group_stride = 0;
    int64_t gate_group_stride = 0;
};

// RMS norm over n_rows rows of length row_size:
//   out[r, c] = (x[r, c] * rsqrt(mean(x[r, :]^2) + eps)) * gamma[r % gamma_rows, c] * sigmoid(gate[r, c]) * scale
// - gamma may be nullptr (no learned weight); when non-null, gamma_rows >= 1.
// - out is contiguous [n_rows, row_size] and may alias x when x is contiguous.
// - q8_1, when set, is the mmvq copy of out as [n_rows * row_size / q8_1.n_in, q8_1.n_in] (the consumer's layout).
void rms_norm(const float* x, const float* gamma, float* out, int64_t n_rows, int64_t row_size, int64_t gamma_rows,
              float eps, cudaStream_t stream, const Q8_1Out& q8_1 = {});
void rms_norm(const float* x, const float* gamma, float* out, int64_t n_rows, int64_t row_size, int64_t gamma_rows,
              float eps, const RmsNormEpilogue& epilogue, cudaStream_t stream, const Q8_1Out& q8_1 = {});

// Residual add + RMS norm in one pass: residual[r, c] += add[r, c], then out = rms_norm(residual) * gamma, with an
// optional q8_1 copy of out. Bit-identical to add_inplace(residual, add) followed by rms_norm.
void rms_norm_add(float* residual, const float* add, const float* gamma, float* out, int64_t n_rows,
                  int64_t row_size, int64_t gamma_rows, float eps, cudaStream_t stream, const Q8_1Out& q8_1 = {});
// Two RMS norms of the same x with different gamma vectors: out0 = norm(x) * gamma0, out1 = norm(x) * gamma1 *
// scale1. Bit-identical to two rms_norm calls (the second with RmsNormEpilogue{.scale = scale1}).
void rms_norm_dual(const float* x, const float* gamma0, float* out0, const float* gamma1, float* out1,
                   int64_t n_rows, int64_t row_size, int64_t gamma_rows, float eps, float scale1,
                   cudaStream_t stream);

// Two norms of the same shape and epilogue in one launch (the GDN q and k L2 norms): out0 = norm(x0), out1 = norm(x1).
void rms_norm_pair(const float* x0, const float* x1, const float* gamma, float* out0, float* out1, int64_t n_rows,
                   int64_t row_size, int64_t gamma_rows, float eps, const RmsNormEpilogue& epilogue,
                   cudaStream_t stream);

// One-row in-place RMS norm fused with the two-rank P2P FP32 LL all-reduce of `x` (x first becomes the reduced sum,
// then is replaced by norm(sum) * gamma). Requires row_size <= slot_lines and is bit-identical to all_reduce_f32(x)
// followed by rms_norm(x, gamma, x, 1, ...).
void rms_norm_allreduce_f32_ll(float* x, const float* gamma, int64_t row_size, float eps, uint64_t* seq_dev,
                               const void* my_lines, void* peer_lines, int64_t slot_lines, cudaStream_t stream);

// One-row in-place RMS norm fused with the N-rank host-backed FP32 all-reduce of `x` through mapped pinned memory.
// Bit-identical to comm_allreduce_f32_host(x, ...) followed by rms_norm(x, gamma, x, 1, ...).
void rms_norm_allreduce_f32_host(float* x, const float* gamma, int64_t row_size, float eps, int rank, int world_size,
                                 uint64_t* seq_dev, float* host_data, uint64_t* host_flags, int64_t slot_stride,
                                 cudaStream_t stream);

} // namespace am::kernels
