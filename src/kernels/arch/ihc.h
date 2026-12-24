#pragma once

// Identity hyper-connection (iHC) kernels for hy_v4_flash:
// residual streams keep their own identity (no cross-stream combine), with pre/post gates computed from
// hc_fn mixes and reductions over the streams.
//
// Layouts follow the token-major fp32 convention: residual/x are contiguous [n_tokens, hc, n_embd]
// (stream-major flattened [hc * n_embd] per token, matching GGUF [n_embd, hc, n_tokens]); gate mixes are
// contiguous [n_tokens, 2 * hc] or [n_tokens, hc] (GGUF [2 * hc, n_tokens] / [hc, n_tokens] transposed).
//
// Equations match llama.cpp src/models/hy-v4-flash.cpp (build_hc_pre/post/head) and
// ggml/src/ggml-cuda/dsv4-hc.cu at the pinned oracle commit:
//   pre[t, s]  = sigmoid(mixes[t, s] * scale_pre + base[s]) + hc_eps
//   post[t, s] = hc_magnitude * sigmoid(mixes[t, hc + s] * scale_post + base[hc + s]) + hc_eps

#include "kernels/q8_1_out.h"

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Replicates each token's embedding embd [n_tokens, n_embd] into all hc streams of residual
// [n_tokens, hc, n_embd]; delegates to hc_init.
void ihc_init(const float* embd, float* residual, int64_t n_embd, int64_t hc, int64_t n_tokens, cudaStream_t stream);

// Pre-mixer gates and stream reduction:
// - x: contiguous [n_tokens, hc, n_embd].
// - mixes: contiguous [n_tokens, 2 * hc]; first hc entries per token are pre, second hc are post.
// - scale: [2] (scale_pre, scale_post); base: [2 * hc] (base_pre, base_post).
// - out: contiguous [n_tokens, n_embd] = sum_s x[t, s, i] * pre[t, s].
// - post_out: contiguous [n_tokens, hc] post gates for ihc_post_add (written when non-null).
// - q8_1, when set, is the mmvq copy of out: n_in must equal n_embd (which must be a multiple of 32).
void ihc_pre_reduce(const float* x, const float* mixes, const float* scale, const float* base, float* out,
                    float* post_out, int64_t n_embd, int64_t hc, int64_t n_tokens, float hc_eps, float hc_magnitude,
                    cudaStream_t stream, const Q8_1Out& q8_1 = {});

// Final head reduction:
// - x: contiguous [n_tokens, hc, n_embd].
// - mixes: contiguous [n_tokens, hc]; scalar scale; base: [hc].
// - pre[t, s] = sigmoid(mixes[t, s] * scale + base[s]) + hc_eps.
// - out: contiguous [n_tokens, n_embd] = sum_s x[t, s, i] * pre[t, s].
void ihc_head_reduce(const float* x, const float* mixes, float scale, const float* base, float hc_eps, float* out,
                     int64_t n_embd, int64_t hc, int64_t n_tokens, cudaStream_t stream);

// Post-mixer identity combine in place:
//   residual[t, s, i] += (block_out[t, i] + block_out_peer[t, i]) * post[t, s]
// - residual: contiguous [n_tokens, hc, n_embd] (updated in place).
// - block_out: [n_tokens, n_embd]; post: [n_tokens, hc].
// - block_out_peer (when non-null): [n_tokens, n_embd] FP16 low-latency all-reduce partial, widened in fp32.
// - norm_out (when non-null): contiguous [n_tokens, hc * n_embd] receives the flat RMS norm of the updated
//   residual over row length hc * n_embd with no gamma and epsilon eps, matching kernels::rms_norm over the
//   flattened residual (row_size = hc * n_embd).
void ihc_post_add(float* residual, const float* block_out, const float* post, float* norm_out, float eps,
                  int64_t n_embd, int64_t hc, int64_t n_tokens, cudaStream_t stream,
                  const uint16_t* block_out_peer = nullptr);

} // namespace am::kernels
