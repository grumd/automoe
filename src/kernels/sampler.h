#pragma once

// GPU token sampling: greedy argmax and stochastic sampling (temperature, min_p, top_k, top_p)
// with deterministic counter-based RNG. Capturable in a CUDA graph; writes sampled token ids directly
// to device or mapped-pinned memory with no host sync.

#include <cstddef>
#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

struct SamplingParams {
    float temperature = 0.0f; // <= 0.0f means greedy argmax
    int32_t top_k = 0;        // <= 0 means disabled (full vocab)
    float top_p = 1.0f;       // >= 1.0f means disabled
    float min_p = 0.0f;       // <= 0.0f means disabled
    uint64_t seed = 0;
    uint64_t step = 0; // with seed, keys the draw: the same (seed, step) gives the same token in any batch row
};

// Scratch bytes needed by sample_tokens() for up to n_seqs sequences over n_vocab logits.
size_t sample_workspace_bytes(int64_t n_seqs, int64_t n_vocab);

// Samples one token per sequence from logits [n_seqs, n_vocab] (fp32, row-major) using per-sequence
// device params_dev [n_seqs]. Writes int32 token ids to out_ids [n_seqs] (device or mapped-pinned).
// - Greedy (temperature <= 0): exact argmax, ties broken to lower token id.
// - Stochastic (temperature > 0): divide by temperature, apply min_p (relative to max prob), top_k,
//   and top_p (nucleus, keeping >= 1 token), renormalize in fp32, and draw from deterministic RNG
//   keyed by (seed, step).
void sample_tokens(const float* logits, int64_t n_seqs, int64_t n_vocab, const SamplingParams* params_dev,
                   int32_t* out_ids, void* workspace, size_t workspace_bytes, cudaStream_t stream);

// Convenience greedy argmax over logits [n_seqs, n_vocab] (ties broken to lower token id),
// requiring no device SamplingParams buffer or workspace.
void sample_greedy(const float* logits, int64_t n_seqs, int64_t n_vocab, int32_t* out_ids, cudaStream_t stream);

// Scratch bytes needed by speculative_accept() for n_seqs sequences, verify width W >= 1 (1 pending + W-1 drafts).
size_t speculative_accept_workspace_bytes(int64_t n_seqs, int64_t W, int64_t n_vocab);

// Exact speculative acceptance (greedy + rejection sampling for point-mass drafts) over logits [n_seqs * W, n_vocab].
// - params_dev: [n_seqs] per-sequence SamplingParams (position j uses step + j).
// - draft_ids_dev: [n_seqs * (W - 1)] candidate draft token ids (may be nullptr when W == 1).
// - out_tokens_dev: [n_seqs * W] committed tokens per sequence (first out_n_accepted[seq] entries are valid:
//   L - 1 accepted drafts followed by 1 bonus token).
// - out_n_accepted_dev: [n_seqs] number of committed tokens L in [1, W] per sequence (feeds StateSlots::commit).
// CUDA-graph capturable with no host sync.
void speculative_accept(const float* logits, int64_t n_seqs, int64_t W, int64_t n_vocab,
                        const SamplingParams* params_dev, const int32_t* draft_ids_dev, int32_t* out_tokens_dev,
                        int32_t* out_n_accepted_dev, void* workspace, size_t workspace_bytes, cudaStream_t stream);

} // namespace am::kernels
