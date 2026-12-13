#pragma once

#include "base/result.h"
#include "kernels/arch/dflash.h"
#include "kernels/kernels.h"
#include "kernels/sampler.h"
#include "model/qwen4/dflash_weights.h"
#include "model/qwen4/qwen4.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>
#include <memory>
#include <utility>
#include <vector>

namespace am {

// The target model's token embeddings and LM head, which the draft reads and never owns. A thin view over
// Qwen4::embed_tokens / Qwen4::project_logits, keeping the draft's own interface.
class DflashHead {
public:
    // `target` must outlive the head; the target's fixed decode logits buffers must be reserved. `rt` is copied
    // (the engine's runtime() returns by value). `max_tokens` bounds one projection (the draft block's size), and
    // `draft_vocab` must fit the target's table. In TP=2, `peer` is rank 1's model with its runtime and stream:
    // project_logits drives both halves of the sharded LM head (rank 0 first, as Qwen4::project_logits requires).
    static Result<DflashHead> create(Qwen4& target, ModelRuntime rt, int max_tokens, int64_t draft_vocab,
                                     Qwen4* peer = nullptr, ModelRuntime peer_rt = {},
                                     cudaStream_t peer_stream = nullptr, int target_device = -1);

    // out[t, :] = token_embd[ids[t], :] dequantized to fp32, [n_tokens, n_embd].
    void embed_tokens(const int32_t* ids, float* out, int n_tokens, cudaStream_t stream) const;
    // Raw logits before logit_scale or a softcap: [n_tokens, n_vocab] on rank 0, this rank's shard on rank 1.
    // Returns the target's fixed device buffer, valid until the next call.
    Result<const float*> project_logits(const float* h, int n_tokens, cudaStream_t stream);

private:
    Qwen4* target_ = nullptr;
    ModelRuntime rt_{};
    int max_tokens_ = 0;
    Qwen4* peer_ = nullptr; // rank 1 in TP=2; null otherwise
    ModelRuntime peer_rt_{};
    cudaStream_t peer_stream_ = nullptr;
    int device_ = 0; // rank 0's device, restored after driving the peer
};

// One draft layer's activations, in the order the block produces them.
// Every pointer is a caller-owned device buffer sized for one call and [block_size, width] like the fixture:
// noise_norm/attn_conv_in/attn_conv_out/ffn_inp/ffn_norm/ffn_conv_in/ffn_out/ffn_conv_out/l_out are n_embd wide,
// q is n_head * head_dim, k and v are n_kv_heads * head_dim.
struct DflashLayerDump {
    float* noise_norm = nullptr;
    float* attn_conv_in = nullptr;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* attn_conv_out = nullptr;
    float* ffn_inp = nullptr;
    float* ffn_norm = nullptr;
    float* ffn_conv_in = nullptr;
    float* ffn_out = nullptr;
    float* ffn_conv_out = nullptr;
    float* l_out = nullptr;
};

// Optional activation capture for dflash_parity. A null field is skipped; the layer arrays hold n_layer entries.
struct DflashDump {
    float* g = nullptr;                // after_step: [n, n_embd], after enc.output_norm
    float** k_injected = nullptr;      // after_step: [n_layer] x [n, kv_dim], after the K norm and RoPE
    float** v_injected = nullptr;      // after_step: [n_layer] x [n, kv_dim]
    float* inp_noise = nullptr;        // draft: [block, n_embd], the target embedding gather
    DflashLayerDump* layers = nullptr; // draft: [n_layer]
    float* result_norm = nullptr;      // draft: [block, n_embd]
    float* logits = nullptr;           // draft: [block, n_vocab], raw
    float* lattice = nullptr;          // draft: [n_embd, block], the fixture's packed layout (row 0 zero, tail zero)
};

struct DflashTiming {
    double block_ms = 0;    // the draft block forward, target embedding gather to selector score
    double selector_ms = 0; // the host selector walk (score download, lattice, proposals)
};

// One draft round's proposals, host memory, valid until the next draft() call. cand_ids/cand_q are row-major
// [tokens.size(), selector_top_k]. Greedy rounds carry a one-hot cand_q row; a sampled round carries the
// softmax(scores / temperature) the driver hands the verifier. token_p is the row's max q, the p_min gate input.
struct DflashProposal {
    std::vector<int32_t> tokens;
    std::vector<int32_t> cand_ids;
    std::vector<float> cand_q;
    std::vector<float> token_p;
};

// The DFlash2 draft's rank-0 device state and forward: the uploaded weights, the per-slot F16
// KV ring, the [block, n_vocab] logits and the block scratch. The draft runs eagerly: the selector walk is
// host-side, so draft() synchronizes the stream once. The DflashDraft and its GgufModel must outlive the model.
class DflashModel {
public:
    struct Options {
        int device = 0;
        int max_seqs = 1;
        int max_inject_rows = 2048; // the largest target step after_step is given
    };

    static Result<DflashModel> create(const DflashDraft& draft, const Options& opts);
    DflashModel(DflashModel&&) noexcept;
    DflashModel& operator=(DflashModel&&) noexcept;
    ~DflashModel();

    const DflashConfig& config() const;
    // Required before draft().
    void set_head(DflashHead head);
    bool has_head() const;
    void set_dump(const DflashDump& dump);
    const DflashTiming& timing() const;

    // Injection for one target step: rows [first_row, first_row + n) of `features` [rows, tap_dim] fp32
    // (tap-major inside a row: k * n_embd + c) are the five target taps of positions [pos0, pos0 + n). Runs
    // fc -> enc.output_norm, writes every draft layer's normed+rotated K and raw V into the slot's F16 ring, and
    // advances the slot's committed range. A gap (pos0 past the committed end) drops the stale prefix.
    Status after_step(int slot, int64_t pos0, int n, int64_t first_row, const float* features, cudaStream_t stream);

    // The [anchor, MASK x (block_size - 1)] block at positions [n_done, n_done + block_size), the selector lattice and
    // up to `k` proposals. The slot must hold exactly n_done committed positions. Stops before a proposal whose max q
    // is below p_min. Greedy (sampling.temperature <= 0) takes each row's score argmax and reports one-hot cand_q; a
    // sampled round draws from softmax(scores / temperature) with the generator seeded by (seed, step).
    Status draft(int slot, int64_t n_done, int32_t anchor, int k, const kernels::SamplingParams& sampling, float p_min,
                 DflashProposal& out, cudaStream_t stream);

    // Clears a slot's committed range when a sequence starts there (the engine calls it when a request acquires the
    // slot, including a prefix-cache hit whose first after_step starts past 0). after_step also resets a slot whose
    // first rows start at 0, so reusing one for a new prompt never reads the old ring.
    Status reset_slot(int slot, cudaStream_t stream);

    size_t ring_bytes() const;
    size_t scratch_bytes() const;
    uint64_t weight_bytes() const;
    int ring_tokens() const;
    int max_seqs() const;

private:
    struct Impl;
    explicit DflashModel(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> impl_;
};

} // namespace am