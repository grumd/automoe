#pragma once

// RMS norm family: plain, per-head (Q/K, indexer), per-stream (HC, PLE), gated (GDN out norm),
// and scaled without gamma (GDN q/k L2 norm).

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
void rms_norm(const float* x, const float* gamma, float* out, int64_t n_rows, int64_t row_size, int64_t gamma_rows,
              float eps, cudaStream_t stream);
void rms_norm(const float* x, const float* gamma, float* out, int64_t n_rows, int64_t row_size, int64_t gamma_rows,
              float eps, const RmsNormEpilogue& epilogue, cudaStream_t stream);

} // namespace am::kernels
