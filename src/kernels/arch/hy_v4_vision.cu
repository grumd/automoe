// kernels::hy_v4_vision: Hy4.1-flash SigLIP2 + Conv2d projector kernels matching llama.cpp's hunyuanvl_pos_embd
// (tools/mtmd/mtmd-subcontext.cpp) and mtmd_graph_hy_v4::build (tools/mtmd/models/hy-v4.cpp).

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/hy_v4_vision.h"

#include <climits>
#include <cmath>

namespace am::kernels {

namespace {

constexpr int kBlockSize = 256;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

__global__ void k_hy_v4_gelu_erf(const float* __restrict__ x, float* __restrict__ out, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * kBlockSize + int64_t(threadIdx.x);
    if (i >= n)
        return;
    const float v = x[i];
    out[i] = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
}

__device__ __forceinline__ int clamp_int(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float clamp_f32(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__global__ void k_hy_v4_pos_embed_resize(const float* __restrict__ pos_table, float* __restrict__ out, int n_grid,
                                         int n_embd, int pw, float sx, float sy, bool add_inplace) {
    const int pos = int(blockIdx.x);
    const int y = pos / pw;
    const int x = pos - y * pw;

    const float fy = (float(y) + 0.5f) / sy - 0.5f;
    const int y0 = clamp_int(int(floorf(fy)), 0, n_grid - 1);
    const int y1 = clamp_int(y0 + 1, 0, n_grid - 1);
    const float wy1 = clamp_f32(fy - float(y0), 0.0f, 1.0f);
    const float wy0 = 1.0f - wy1;

    const float fx = (float(x) + 0.5f) / sx - 0.5f;
    const int x0 = clamp_int(int(floorf(fx)), 0, n_grid - 1);
    const int x1 = clamp_int(x0 + 1, 0, n_grid - 1);
    const float wx1 = clamp_f32(fx - float(x0), 0.0f, 1.0f);
    const float wx0 = 1.0f - wx1;

    const float w00 = wy0 * wx0;
    const float w01 = wy0 * wx1;
    const float w10 = wy1 * wx0;
    const float w11 = wy1 * wx1;

    const float* s00 = pos_table + (int64_t(y0) * n_grid + x0) * n_embd;
    const float* s01 = pos_table + (int64_t(y0) * n_grid + x1) * n_embd;
    const float* s10 = pos_table + (int64_t(y1) * n_grid + x0) * n_embd;
    const float* s11 = pos_table + (int64_t(y1) * n_grid + x1) * n_embd;
    float* d = out + int64_t(pos) * n_embd;

    for (int c = int(threadIdx.x); c < n_embd; c += kBlockSize) {
        const float v = w00 * s00[c] + w01 * s01[c] + w10 * s10[c] + w11 * s11[c];
        d[c] = add_inplace ? (d[c] + v) : v;
    }
}

__global__ void k_hy_v4_conv2x2_gather(const float* __restrict__ x, float* __restrict__ out, int pw, int ow, int n_embd,
                                       int merge) {
    const int out_row = int(blockIdx.x);
    const int oy = out_row / ow;
    const int ox = out_row - oy * ow;
    const int mm = merge * merge;
    const int cols = n_embd * mm;
    const int col = int(blockIdx.y) * kBlockSize + int(threadIdx.x);
    if (col >= cols)
        return;
    const int c = col / mm;
    const int sub = col - c * mm;
    const int dy = sub / merge;
    const int dx = sub - dy * merge;
    const int64_t src_row = int64_t(oy * merge + dy) * pw + (ox * merge + dx);
    out[int64_t(out_row) * cols + col] = x[src_row * n_embd + c];
}

__global__ void k_hy_v4_append_newline(const float* __restrict__ x, const float* __restrict__ image_newline,
                                       float* __restrict__ out, int ow, int dim) {
    const int y = int(blockIdx.x);
    const int ox = int(blockIdx.y);
    const int64_t dst_base = (int64_t(y) * (ow + 1) + ox) * dim;
    if (ox < ow) {
        const int64_t src_base = (int64_t(y) * ow + ox) * dim;
        for (int c = int(threadIdx.x); c < dim; c += kBlockSize)
            out[dst_base + c] = x[src_base + c];
    } else {
        for (int c = int(threadIdx.x); c < dim; c += kBlockSize)
            out[dst_base + c] = image_newline[c];
    }
}

} // namespace

void hy_v4_gelu_erf(const float* x, float* out, int64_t n, cudaStream_t stream) {
    if (n <= 0)
        return;
    const int64_t blocks = (n + kBlockSize - 1) / kBlockSize;
    k_hy_v4_gelu_erf<<<unsigned(blocks), kBlockSize, 0, stream>>>(x, out, n);
    gpu::check_last_error("hy_v4_gelu_erf");
}

void hy_v4_pos_embed_resize(const float* pos_table, int64_t n_grid, int64_t n_embd, int64_t ph, int64_t pw, float* out,
                            bool add_inplace, cudaStream_t stream) {
    if (ph <= 0 || pw <= 0 || n_embd <= 0)
        return;
    if (n_grid <= 0)
        fatal("hy_v4_pos_embed_resize: invalid n_grid {}", n_grid);
    if (n_grid > INT32_MAX || n_embd > INT32_MAX || ph > INT32_MAX || pw > INT32_MAX || ph * pw > INT32_MAX)
        fatal("hy_v4_pos_embed_resize: sizes exceed int");
    const float sx = (float(pw) + 0.1f) / float(n_grid);
    const float sy = (float(ph) + 0.1f) / float(n_grid);
    k_hy_v4_pos_embed_resize<<<unsigned(ph * pw), kBlockSize, 0, stream>>>(pos_table, out, int(n_grid), int(n_embd),
                                                                           int(pw), sx, sy, add_inplace);
    gpu::check_last_error("hy_v4_pos_embed_resize");
}

void hy_v4_conv2x2_gather(const float* x, float* out, int64_t ph, int64_t pw, int64_t n_embd, int64_t merge,
                          cudaStream_t stream) {
    if (ph <= 0 || pw <= 0 || n_embd <= 0)
        return;
    if (merge <= 0 || ph % merge != 0 || pw % merge != 0)
        fatal("hy_v4_conv2x2_gather: invalid grid {}x{} for merge {}", ph, pw, merge);
    if (ph > INT32_MAX || pw > INT32_MAX || n_embd > INT32_MAX || merge > INT32_MAX || merge * merge > INT32_MAX ||
        n_embd * merge * merge > INT32_MAX)
        fatal("hy_v4_conv2x2_gather: sizes exceed int");
    const int64_t oh = ph / merge;
    const int64_t ow = pw / merge;
    const int64_t cols = n_embd * merge * merge;
    const dim3 grid(unsigned(oh * ow), unsigned((cols + kBlockSize - 1) / kBlockSize), 1);
    k_hy_v4_conv2x2_gather<<<grid, kBlockSize, 0, stream>>>(x, out, int(pw), int(ow), int(n_embd), int(merge));
    gpu::check_last_error("hy_v4_conv2x2_gather");
}

void hy_v4_append_newline(const float* x, const float* image_newline, float* out, int64_t oh, int64_t ow, int64_t dim,
                          cudaStream_t stream) {
    if (oh <= 0 || ow <= 0 || dim <= 0)
        return;
    if (oh > INT32_MAX || ow > INT32_MAX || ow == INT32_MAX || dim > INT32_MAX)
        fatal("hy_v4_append_newline: sizes exceed int");
    const dim3 grid(unsigned(oh), unsigned(ow + 1), 1);
    k_hy_v4_append_newline<<<grid, kBlockSize, 0, stream>>>(x, image_newline, out, int(ow), int(dim));
    gpu::check_last_error("hy_v4_append_newline");
}

} // namespace am::kernels
