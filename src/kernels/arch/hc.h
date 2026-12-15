#pragma once

// Hyper-connection (HC) pre/post mixers for qwen4exp:
// residual stream init, down+inject SiLU epilogue, pre-mixer gated stream mean,
// post-mixer combine, and fused post-mixer combine + grouped RMS norm.
//
// All residual tensors have layout [n_embd, hc, n_tokens] (row-major by token, then stream s in [0, hc),
// then hidden dim i in [0, n_embd)), matching GGUF/ggml ne = {n_embd, hc, n_tokens}.

#include "kernels/q8_1_out.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Copies each token's [n_embd] embedding into all hc streams of residual [n_embd, hc, n_tokens].
void hc_init(const float* embd, float* residual, int64_t n_embd, int64_t hc, int64_t n_tokens, cudaStream_t stream);

// Reads the first low_rank values of each strided row (in_stride == 0 means low_rank, else in_stride >= low_rank),
// scales by scale (1.0f / hc), applies SiLU, and writes contiguous [low_rank, n_tokens] to lo_out.
// lo_out may alias in when in_stride == low_rank. q8_1, when set, is the mmvq copy of lo_out (n_in == low_rank).
void hc_down_silu(const float* in, int64_t in_stride, float* lo_out, int64_t low_rank, float scale, int64_t n_tokens,
                  cudaStream_t stream, const Q8_1Out& q8_1 = {});

// Pre-mixer gated stream mean:
//   out[t, i] = (1.0f / hc) * sum_{s=0}^{hc-1} xn[t, s, i] * sigmoid(gate[t, s, i])
// q8_1, when set, is the mmvq copy of out (n_in == n_embd).
void hc_pre_gated(const float* xn, const float* gate, float* out, int64_t n_embd, int64_t hc, int64_t n_tokens,
                  cudaStream_t stream, const Q8_1Out& q8_1 = {});

// Post-mixer combine (in-place update on residual):
//   residual[t, s, i] += (block_out[t, i] + block_out_peer[t, i]) * 2.0f * sigmoid(inject[t * inject_stride + s] *
//   inject_scale)
// `block_out_peer` (when non-null) is this rank's FP16 slot of the peer's all-reduce partial, widened and summed in
// FP32 here instead of in a separate pass. inject_stride == 0 means contiguous (hc); otherwise inject_stride >= hc.
void hc_post(float* residual, const float* block_out, const float* inject, int64_t inject_stride, float inject_scale,
             int64_t n_embd, int64_t hc, int64_t n_tokens, cudaStream_t stream,
             const uint16_t* block_out_peer = nullptr);

// Fused post-mixer combine + grouped RMS norm:
// Updates residual in-place as hc_post and writes the per-stream RMS norm of the updated residual to xn_out,
// scaled by gamma[s * n_embd + i] when gamma != nullptr. `block_out_peer` as in hc_post.
// inject_stride == 0 means contiguous (hc); otherwise inject_stride >= hc. q8_1, when set, is the mmvq copy of
// xn_out (n_in == hc * n_embd).
void hc_post_rms_norm(float* residual, const float* block_out, const float* inject, int64_t inject_stride,
                      float inject_scale, const float* gamma, float eps, float* xn_out, int64_t n_embd, int64_t hc,
                      int64_t n_tokens, cudaStream_t stream, const uint16_t* block_out_peer = nullptr,
                      const Q8_1Out& q8_1 = {});

// Builds MTP eh_proj input [n_tokens * hc, 2 * n_embd]:
//   out[(t * hc + s) * 2 * n_embd + i]          = e_norm[t * n_embd + i]
//   out[(t * hc + s) * 2 * n_embd + n_embd + i] = h_norm[(t * hc + s) * n_embd + i]
void mtp_concat_eh(const float* e_norm, const float* h_norm, float* out, int64_t n_embd, int64_t hc, int64_t n_tokens,
                   cudaStream_t stream);

} // namespace am::kernels
