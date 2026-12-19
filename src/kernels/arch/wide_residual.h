#pragma once

// Wide-residual stream kernels (NemoChonk / Mistral Large 5):
// - wide_residual_init: copy token embeddings into every residual stream (init).
// - wide_residual_read / wide_residual_read_norm: mix streams with stored per-stream read scales (read / readout)
//   and optionally RMS-normalize the mixed row with a learned weight.
// - wide_residual_write: apply per-stream stored retention factors and write scales to an update (in place).
//
// The llama.cpp NemoChonk converter applies the logit transforms when writing GGUF: hc_*_read is sigmoid(read_logit),
// hc_*_write is 2*sigmoid(write_logit), and hc_*_mix is the diagonal matrix diag(1 - max_forget*sigmoid(-logit)).
// The kernels therefore consume those stored scales directly; callers pass the diagonal of hc_*_mix as `retention`.
//
// Residual layout is [n_tokens, n_streams, n_embd] (token-major, then stream, hidden dim contiguous), matching the
// reference's flattened [tokens, n_streams * n_embd]. All buffers are fp32, matching automoe's step buffers.

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// residual[t, s, i] = embd[t, i] for every stream s.
void wide_residual_init(const float* embd, float* residual, int64_t n_embd, int64_t n_streams, int64_t n_tokens,
                        cudaStream_t stream);

// out[t, i] = sum_s read_scale[s] * residual[t, s, i].
// read_scale is [n_streams] fp32 already sigmoid-transformed by conversion; out is contiguous [n_tokens, n_embd] and
// must not alias residual.
void wide_residual_read(const float* residual, const float* read_scale, float* out, int64_t n_embd,
                        int64_t n_streams, int64_t n_tokens, cudaStream_t stream);

// wide_residual_read followed by RMS norm: out[t, i] = rms_norm(mix[t, :])[i] * (gamma ? gamma[i] : 1).
void wide_residual_read_norm(const float* residual, const float* read_scale, const float* gamma, float eps, float* out,
                             int64_t n_embd, int64_t n_streams, int64_t n_tokens, cudaStream_t stream);

// Final model readout (same math as wide_residual_read; named for the pre-norm readout).
void wide_residual_readout(const float* residual, const float* read_scale, float* out, int64_t n_embd,
                           int64_t n_streams, int64_t n_tokens, cudaStream_t stream);

// In-place write: update[t, i] may add extra_update[t, i] first, then
//   residual[t, s, i] = residual[t, s, i] * retention[s] + update[t, i] * write_scale[s].
// write_scale is [n_streams] fp32 already 2*sigmoid-transformed; retention is [n_streams] fp32 already
// 1 - max_forget*sigmoid(-logit) (the diagonal of hc_*_mix); update and optional extra_update are [n_tokens, n_embd].
void wide_residual_write(float* residual, const float* update, const float* extra_update, const float* write_scale,
                         const float* retention, int64_t n_embd, int64_t n_streams, int64_t n_tokens,
                         cudaStream_t stream);

// Fused wide_residual_write followed by wide_residual_read_norm in one launch; bit-identical to the two calls
// (residual holds the written streams and out the normed mixed read).
void wide_residual_write_read_norm(float* residual, const float* update, const float* extra_update,
                                   const float* write_scale, const float* retention, const float* read_scale,
                                   const float* gamma, float eps, float* out, int64_t n_embd, int64_t n_streams,
                                   int64_t n_tokens, cudaStream_t stream);

// Fused two-rank FP32 LL all-reduce of update[n_tokens, n_embd] followed by wide_residual_write_read_norm;
// bit-identical to all_reduce_f32 + wide_residual_write + wide_residual_read_norm. Requires
// n_tokens * n_embd <= slot_lines and the P2P inbox slot of this rank (`seq_dev`/`my_lines`/`peer_lines` from
// TpComm::ll_slot).
void wide_residual_write_allreduce_ll_read_norm(float* residual, float* update, const float* extra_update,
                                                const float* write_scale, const float* retention,
                                                const float* read_scale, const float* gamma, float eps, float* out,
                                                int64_t n_embd, int64_t n_streams, int64_t n_tokens,
                                                uint64_t* seq_dev, const void* my_lines, void* peer_lines,
                                                int64_t slot_lines, cudaStream_t stream);

// Fused two-rank FP32 LL all-reduce of update[n_tokens, n_embd] followed by wide_residual_write (which also
// overwrites update with the reduced sum, matching all_reduce_f32 + wide_residual_write). Requires
// n_tokens * n_embd <= slot_lines and the P2P inbox slot of this rank (`seq_dev`/`my_lines`/`peer_lines` from
// TpComm::ll_slot); bit-identical to the two separate kernels.
void wide_residual_write_allreduce_ll(float* residual, float* update, const float* extra_update,
                                      const float* write_scale, const float* retention, int64_t n_embd,
                                      int64_t n_streams, int64_t n_tokens, uint64_t* seq_dev, const void* my_lines,
                                      void* peer_lines, int64_t slot_lines, cudaStream_t stream);

} // namespace am::kernels
