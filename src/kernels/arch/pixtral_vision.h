#pragma once

// Pixtral-style vision-tower ops (NemoChonk's vision encoder): patch embedding from a planar image, 2D RoPE,
// dense bidirectional attention on tensor cores, and the 2x2 patch merge reorder. RMS norm, SwiGLU and tanh GELU
// reuse kernels::rms_norm, kernels::glu(GluAct::Silu) and vision::gelu_tanh where their semantics match.
//
// Every op takes contiguous device memory and a stream (kernels.h), allocates nothing and synchronizes nothing.

#include "gguf/quant.h"
#include "kernels/arch/vision.h"
#include "kernels/kernels.h"

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <driver_types.h>

namespace am::kernels {

// Logs once per process from arch_init(): the Pixtral tower's launch shape / attention head size.
Status pixtral_vision_init();

// Pixtral vision attention head size (hidden 2048 / 16 heads).
constexpr int64_t kPixtralVisionHeadDim = 128;

// Patch embed: out[t, o] = bias[o] + sum_k w[o, k] * patch(t)[k] over the single patch conv.
// - t = y * nx + x enumerates the nx * ny patches in raster order.
// - raw is the planar f32 image [3, ny*patch, nx*patch]: raw[ic][y*patch+kh][x*patch+kw].
// - patch(t)[k], k = (ic * patch + kh) * patch + kw, is that pixel; weight is a WeightView with
//   n_in = 3 * patch * patch and n_out = hidden, row_bytes as stored. Accepted weight types: F32, F16, BF16.
// - bias may be nullptr. out is [nx*ny, n_out] f32.
void pixtral_patch_embed(const float* raw, const WeightView& weight, const float* bias, float* out, int64_t nx,
                         int64_t ny, int64_t patch, cudaStream_t stream);

// Pixtral 2D RoPE: positions is [2, n_tokens] (y plane, then x plane). Head pairs p = 0..head_dim/2-1 are rotated
// adjacent dims (2p, 2p+1):
//   p < head_dim/4: angle = y * freq_base^(-4p/head_dim)
//   p >= head_dim/4: j = p - head_dim/4, angle = x * freq_base^(-(4j+2)/head_dim)
// x and out are [n_tokens, n_heads, head_dim] f32 and may alias. head_dim is a positive multiple of 4.
void pixtral_rope_2d(const float* x, const int32_t* positions, float* out, int64_t n_tokens, int64_t n_heads,
                     int64_t head_dim, float freq_base, cudaStream_t stream);

// The 2x2 (merge x merge) patch merge reorder: src is [nx*ny, hidden] raster patch features; dst is
// [(nx/merge)*(ny/merge), feature_count*merge*merge] with merged token i = ty*(nx/merge) + tx and
//   dst[i, cl*merge*merge + dy*merge + dx] = src[(ty*merge+dy)*nx + tx*merge+dx, feature_begin + cl]
// (the PatchMerger unfold order, feature slowest then dy, dx). feature_begin/count select a contiguous feature slice
// for TP=2; nx and ny must be multiples of merge.
void pixtral_patch_merge_reorder(const float* src, float* dst, int64_t nx, int64_t ny, int64_t hidden,
                                 int64_t feature_begin, int64_t feature_count, int64_t merge, cudaStream_t stream);

// Dense, non-causal attention over F16 q/k/v for the Pixtral tower's 128-wide head, out F32:
// out[t, h, :] = softmax_j(q[t,h,:] . k[j,h,:] * scale) v[j,h,:]. q/k/v/out are [n_tokens, n_heads, 128].
// Tensor-core online softmax (attention_dense_tc-style), SM 8.0+, no workspace and graph-capturable.
void pixtral_attention_dense_tc(const __half* q, const __half* k, const __half* v, float* out, int64_t n_tokens,
                                int64_t n_heads, int64_t head_dim, float scale, cudaStream_t stream);

} // namespace am::kernels
