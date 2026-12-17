#pragma once

// Wide-residual stream kernels (NemoChonk / Mistral Large 5):
// - wide_residual_init: copy token embeddings into every residual stream (init).
// - wide_residual_read / wide_residual_read_norm: mix streams with sigmoid(read_logit) (read / readout) and
//   optionally RMS-normalize the mixed row with a learned weight.
// - wide_residual_write: apply per-stream retention and write discount to an update (in place).
//
// Residual layout is [n_tokens, n_streams, n_embd] (token-major, then stream, hidden dim contiguous), matching the
// reference's flattened [tokens, n_streams * n_embd]. All buffers are fp32, matching automoe's step buffers.

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// residual[t, s, i] = embd[t, i] for every stream s.
void wide_residual_init(const float* embd, float* residual, int64_t n_embd, int64_t n_streams, int64_t n_tokens,
                        cudaStream_t stream);

// out[t, i] = sum_s sigmoid(read_logit[s]) * residual[t, s, i].
// read_logit is [n_streams] fp32; out is contiguous [n_tokens, n_embd] and must not alias residual.
void wide_residual_read(const float* residual, const float* read_logit, float* out, int64_t n_embd,
                        int64_t n_streams, int64_t n_tokens, cudaStream_t stream);

// wide_residual_read followed by RMS norm: out[t, i] = rms_norm(mix[t, :])[i] * (gamma ? gamma[i] : 1).
void wide_residual_read_norm(const float* residual, const float* read_logit, const float* gamma, float eps, float* out,
                             int64_t n_embd, int64_t n_streams, int64_t n_tokens, cudaStream_t stream);

// Final model readout (same math as wide_residual_read; named for the pre-norm readout).
void wide_residual_readout(const float* residual, const float* read_logit, float* out, int64_t n_embd,
                           int64_t n_streams, int64_t n_tokens, cudaStream_t stream);

// In-place write: update[t, i] may add extra_update[t, i] first, then
//   residual[t, s, i] = residual[t, s, i] * (1 - max_forget * sigmoid(-retention_logit[s]))
//                     + update[t, i] * (2 * sigmoid(write_logit[s])).
// write_logit, retention_logit are [n_streams] fp32; update and optional extra_update are [n_tokens, n_embd].
void wide_residual_write(float* residual, const float* update, const float* extra_update, const float* write_logit,
                         const float* retention_logit, float max_forget, int64_t n_embd, int64_t n_streams,
                         int64_t n_tokens, cudaStream_t stream);

} // namespace am::kernels
