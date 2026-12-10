#pragma once

// Qwen4 vision-tower ops (the qwen3vl_merger vision encoder): LayerNorm, tanh GELU, the patch conv, the learned
// position-embedding resize, vision RoPE and dense (bidirectional) attention. The tower assembles them; the
// semantics are copied from llama.cpp's mtmd/clip path, not its graph code.
//
// Every op takes contiguous device memory and a stream (kernels.h), allocates nothing and synchronizes nothing.

#include "gguf/quant.h"
#include "kernels/kernels.h"

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <driver_types.h>

namespace am::kernels {

// Logs once per process, from the first kernels::init() call: whether the current device has the vision tower's
// tensor cores. The launches read vision_tc_supported().
Status vision_init();

// The vision tower's floor: true when this build has Ampere-or-newer code and the device is SM 8.0+, which the patch
// conv's f16 mma and the tensor-core attention both need. Model::load refuses the tower below it (there is no fp32
// patch conv any more), so a rank without it fails at load rather than on its first image.
bool vision_tc_supported();

// F32 to F16, round to nearest even: the tower's one cast into the attention's F16 q/k/v.
void f32_to_f16(const float* x, __half* out, int64_t n, cudaStream_t stream);

// out[r, c] = (x[r, c] - mean_r) * rsqrt(var_r + eps) * weight[c] + bias[c] over the contiguous [n_rows, n_cols] x,
// with mean_r and var_r = E[x^2] - mean_r^2 of row r (ggml's norm_f32, i.e. layer_norm, not RMS norm). weight and bias
// are [n_cols]; bias may be nullptr. out may alias x.
void layer_norm(const float* x, const float* weight, const float* bias, float* out, int64_t n_rows, int64_t n_cols,
                float eps, cudaStream_t stream);

// out[i] = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))) over n contiguous elements: ggml's ggml_gelu_f32, the
// tanh approximation of the vision FFN and the merger. out may alias x.
void gelu_tanh(const float* x, float* out, int64_t n, cudaStream_t stream);

// out[r, c] += bias[c] over the contiguous [n_rows, n_cols] out: ggml_add of a matmul result and its bias row (the
// qkv, attention-out, FFN and merger biases). The bias is [n_cols].
void add_bias(float* out, const float* bias, int64_t n_rows, int64_t n_cols, cudaStream_t stream);

// One temporal half of the 3-D patch conv, packed to F16 at load for the reference's F16 GEMM: dst[i] = f16(src[i])
// over n_out * patch * patch * 3 values. The source is F32, F16 or BF16 in ggml ne order [patch, patch, 3, n_out].
// llama.cpp's ggml_conv_2d im2cols to F16 (the kernels are F32 in the BF16 and Q8_0 projectors) and that F16 im2col
// is the cuBLAS operand whose type sets the compute type, CUBLAS_COMPUTE_16F, which converts the F32 kernels to F16
// too. Both temporal halves go through this one path, whatever the file stores.
void patch_embed_pack(QuantType type, const void* src, __half* dst, int64_t n, cudaStream_t stream);

// Bytes patch_embed needs: one chunk of gathered patch vectors ([kPatchEmbedChunk, patch*patch*3] F16) plus the two
// F16 conv outputs of that chunk, reused.
size_t patch_embed_workspace_bytes(int64_t patch, int64_t n_tokens, int64_t n_out);

// Patch embed plus the patch bias, the reference's patch conv path:
//   out[t, o] = bias[o] + f32(conv1[t, o]) + f32(conv0[t, o])
// where convX[t, o] = f16(sum_k patch_vec(t)[k] * wX[o, k]) is one F16 GEMM over f16 im2col columns with f16
// accumulation (CUBLAS_COMPUTE_16F), the two temporal convolutions of a still image summed in f32 like the
// reference's two ggml_conv_2d nodes and their ggml_add.
// - t = y * nx + x enumerates the nx * ny patches in raster order (the order of ggml's im2col over [W, H, 3]).
// - raw is the planar f32 image of vision_image.cpp: raw[c * (ny*patch) * (nx*patch) + gy * (nx*patch) + gx].
// - patch_vec(t)[k], k = (ic * patch + kh) * patch + kw, is raw[ic][y*patch + kh][x*patch + kw] -- ggml's im2col
//   column order for a patch-sized kernel.
// - w0 and w1 are the two patch_embed_pack'd [n_out, patch*patch*3] F16 kernels; bias is [n_out] f32.
// The gather runs in chunks of at most kPatchEmbedChunk tokens (patch_embed_workspace_bytes).
// patch*patch*3 must be a multiple of 16.
void patch_embed(const float* raw, const __half* w0, const __half* w1, const float* bias, float* out, int64_t nx,
                 int64_t ny, int64_t patch, int64_t n_out, Workspace ws, cudaStream_t stream);

// The tower's 2x2 spatial-merge reorder (qwen3vl's spatial-merge permute, which 0066 left to the tower), a pure row
// permutation: dst[4*i + 2*dy + dx][:] = src[(2*ty + dy) * 2*nx + 2*tx + dx][:] for image token i = ty*nx + tx, so the
// four rows of every merged token are the 2x2 patch block in (dy, dx) order (0,0), (0,1), (1,0), (1,1) of its token.
// src is the [4*nx*ny, n_embd] patch grid the patch conv produces in raster order (x fastest), dst the merge order
// the blocks, the RoPE positions and the merger's [4*n_embd] rows run on.
void patch_merge_reorder(const float* src, float* dst, int64_t nx, int64_t ny, int64_t n_embd, cudaStream_t stream);

// Bilinear resize of the learned [grid, grid, n_embd] position grid to [nx, ny, n_embd] with align-corners, matching
// ggml_interpolate on the CPU (mtmd_graph::resize_position_embeddings): out[x + nx*y][c] samples pos at
// (x * (grid-1)/(nx-1), y * (grid-1)/(ny-1)), landing exactly on the source when nx == grid (a per-axis size of 1
// samples position 0). Position (x, y) of pos is at (y * grid + x) * n_embd.
void position_embed_resize(const float* pos, float* out, int64_t grid, int64_t nx, int64_t ny, int64_t n_embd,
                           cudaStream_t stream);

// Vision RoPE (GGML_ROPE_TYPE_VISION) of qwen3vl.cpp: the head is rotated as rope_dims NEOX pairs (p, p + rope_dims)
// over the whole head, so rope_dims must be head_dim / 2 (ggml asserts the same). Pair p's angle is
// positions_at(pos, t, p) * freq_base^(-2 * (p % rope_dims) / rope_dims), with theta's exponent restarting per
// section: pairs [0, section_y) take the patch's y position, [section_y, rope_dims) its x (qwen3vl passes
// sections {head_dim/4, head_dim/4, head_dim/4, head_dim/4}; the last two are ignored, as in ggml).
// - x is [n_tokens, n_heads, head_dim]; positions is [2, n_tokens]: positions[t] = y, positions[n_tokens + t] = x.
// - out may alias x.
void rope_vision(const float* x, const int32_t* positions, float* out, int64_t n_tokens, int64_t n_heads,
                 int64_t head_dim, int64_t rope_dims, int64_t section_y, float freq_base, cudaStream_t stream);

// Full, non-causal attention within one image: out[t, h, :] = softmax_j(q[t,h,:] . k[j,h,:] * scale) v[j,h,:] over all
// n_tokens keys, for the contiguous q/k/v/out [n_tokens, n_heads, head_dim]. No mask, no [n_tokens, n_tokens] scores.
//
// attention_dense_tc is the production path (SM 8.0+): llama.cpp's fattn-mma-f16 tensor-core online softmax over F16
// q/k/v with a half2 VKQ accumulator, scale folded into Q in f16 and per-K-tile rescaling (see vision_attn.cuh).
// head_dim must be 72; scale <= 0 means 1 / sqrt(head_dim). It needs no workspace and makes no host call, so it is
// CUDA-graph capturable. attention_dense is the fp32 reference kernel, which the kernel tests check the tensor-core
// kernel against; the tower itself only runs attention_dense_tc (its load fails on SM 7.5). Each block stages a tile
// of K and V in shared memory (2 * key_tile * head_dim floats plus 32 of slack, at most 48 KB) and every warp runs the
// online softmax of a few queries in registers, merging each tile's partial (max, sum, weighted V) into the running
// one. head_dim is positive and at most 128; scale <= 0 means 1 / sqrt(head_dim).
constexpr int64_t kAttentionMaxHeadDim = 128;
void attention_dense(const float* q, const float* k, const float* v, float* out, int64_t n_tokens, int64_t n_heads,
                     int64_t head_dim, float scale, cudaStream_t stream);
void attention_dense_tc(const __half* q, const __half* k, const __half* v, float* out, int64_t n_tokens,
                        int64_t n_heads, int64_t head_dim, float scale, cudaStream_t stream);

// Patch tokens gathered per patch_embed chunk: 2048 * (768 im2col + 2 * 1152 conv output) f16 (12 MiB) at the
// tower's 16 x 16 x 3 patch.
constexpr int64_t kPatchEmbedChunk = 2048;

} // namespace am::kernels
