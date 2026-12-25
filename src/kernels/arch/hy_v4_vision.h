#pragma once

// Hy4.1-flash (SigLIP2 + Conv2d projector) vision-tower ops: exact erf GELU, align_corners=false bilinear
// position-embedding resize, stride-merge conv2d patch gather, and image-newline column append.
// Patch embedding, LayerNorm, tanh GELU, bias add, f32->f16 cast, and 72-wide dense attention reuse
// pixtral_patch_embed and kernels::vision ops.
//
// Every op takes contiguous device memory and a stream (kernels.h), allocates nothing and synchronizes nothing.

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Exact erf GELU used by the Hy4.1-flash projector:
//   out[i] = 0.5f * x[i] * (1.0f + erff(x[i] * 0.70710678118654752440f))
// out may alias x. n <= 0 is a no-op.
void hy_v4_gelu_erf(const float* x, float* out, int64_t n, cudaStream_t stream);

// Bilinear resize of the learned [n_grid, n_grid, n_embd] F32 position embedding table to [ph, pw, n_embd],
// matching llama.cpp hunyuanvl_pos_embd (align_corners = false, scale = (out + 0.1f) / float(n_grid)):
//   fy = (y + 0.5f) / sy - 0.5f,  y0 = clamp(floor(fy), 0, n_grid - 1),  y1 = clamp(y0 + 1, 0, n_grid - 1)
//   wy1 = clamp(fy - y0, 0, 1),   wy0 = 1 - wy1   (same for x)
// When add_inplace is true, adds into out[ph * pw, n_embd]; otherwise writes out. ph <= 0, pw <= 0, or n_embd <= 0
// is a no-op.
void hy_v4_pos_embed_resize(const float* pos_table, int64_t n_grid, int64_t n_embd, int64_t ph, int64_t pw, float* out,
                            bool add_inplace, cudaStream_t stream);

// Non-overlapping merge x merge spatial gather from row-major [ph, pw, n_embd] into [oh * ow, n_embd * merge * merge]
// where oh = ph / merge and ow = pw / merge. Matches ggml_conv_2d im2col row order for GGUF weights shaped
// [kw=merge, kh=merge, C_in=n_embd, C_out]:
//   out[(oy * ow + ox), c * (merge * merge) + dy * merge + dx] = x[((oy * merge + dy) * pw + (ox * merge + dx)), c]
// ph and pw must be multiples of merge. Zero-size inputs are a no-op.
void hy_v4_conv2x2_gather(const float* x, float* out, int64_t ph, int64_t pw, int64_t n_embd, int64_t merge,
                          cudaStream_t stream);

// Copies [oh, ow, dim] rows from x into [oh, ow + 1, dim] out and fills column ow of every row y in [0, oh) with
// image_newline[dim]. Zero-size inputs are a no-op.
void hy_v4_append_newline(const float* x, const float* image_newline, float* out, int64_t oh, int64_t ow, int64_t dim,
                          cudaStream_t stream);

} // namespace am::kernels
