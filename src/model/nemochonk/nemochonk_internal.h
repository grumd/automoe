#pragma once

#include "gpu/stream.h"
#include "model/activation_dump.h"
#include "model/carver.h"
#include "model/nemochonk/nemochonk.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace am {

namespace nemochonk_detail {

// Sub-chunk cap for KV RAM tier block-cache resolution (decode/verify and short prefills).
constexpr int64_t kKvTierCachedStepMaxTokens = 16;
// Prefills longer than this stage one full layer's active pages into the contiguous KV slab.
constexpr int64_t kKvTierStageMinTokens = 128;
// Layer-major span prefill: steps at or above kSpanMinTokens use the span path (so an exact 4096-token prompt does
// not bypass it); intra-layer activations are sized for at most kSpanSubchunkTokens, while the wide residuals span
// the whole step. 4128 keeps a 16k span in four balanced sub-chunks.
constexpr int64_t kSpanMinTokens = 4096;
constexpr int64_t kSpanSubchunkTokens = 4128;

// Balanced sub-chunk size for `tokens`: the fewest parts of at most kSpanSubchunkTokens, split evenly so no tail
// token runs a tiny activation sub-chunk of its own.
inline int64_t span_subchunk_size(int64_t tokens) {
    if (tokens <= kSpanSubchunkTokens)
        return tokens;
    const int64_t n_parts = (tokens + kSpanSubchunkTokens - 1) / kSpanSubchunkTokens;
    return (tokens + n_parts - 1) / n_parts;
}

// Pointers into one set of step buffers, carved by layout_step_buffers().
struct StepBuffers {
    float* residual = nullptr; // [T, n_stream, n_embd] trunk wide-residual streams (full span)
    float* xn = nullptr;       // [T, n_embd]: attention normed input, then FFN normed input (sub-chunk)
    float* x = nullptr;        // [T, n_embd]: token embeddings, then final readout scratch (sub-chunk)
    float* shortcut = nullptr; // [T, n_embd]: MoE routed shortcut input, then shared-expert output (sub-chunk)
    float* blk_out = nullptr;  // [T, n_embd]: mixer update, then FFN routed update (sub-chunk)
    float* head_h = nullptr;   // full-span final normed readout / shared-expert output [T, n_embd] (span mode)
    float* span_latent = nullptr; // [T, moe_latent] full-span routed latent input (span mode)
    int32_t* span_topk_ids = nullptr; // [T, n_expert_used] full-span routed expert ids (span mode)
    float* span_topk_weights = nullptr; // [T, n_expert_used] full-span routing weights (span mode)

    // Shared scratch region: attention, FFN and MTP staging never overlap within a layer.
    std::byte* scratch = nullptr;
    size_t scratch_bytes = 0;

    // GDP scratch (aliases into scratch)
    float* gdp_qkv = nullptr;        // [T, conv_dim] packed [Q | K | V] conv input
    float* gdp_conv = nullptr;       // [T, conv_dim] conv output
    float* gdp_tmp = nullptr;        // [T, max(gdp q/k/v width)]: projections, then gate
    float* gdp_alpha = nullptr;      // [T, n_v_heads]
    float* gdp_beta_logit = nullptr; // [T, n_v_heads * householder]
    float* gdp_g = nullptr;          // [T, n_v_heads]
    float* gdp_beta = nullptr;       // [T, n_v_heads * householder]
    float* gdp_rec = nullptr;        // [T, ssm_inner] (aliases gdp_qkv after the conv)

    // Sparse-MQA scratch (aliases into scratch)
    float* mqa_q = nullptr;       // [T, mqa_q_dim]
    float* mqa_k = nullptr;       // [T, mqa_kv_dim]
    float* mqa_v = nullptr;       // [T, mqa_kv_dim]
    float* mqa_attn = nullptr;    // [T, mqa_q_dim]
    float* idx_q_in = nullptr;    // [T, n_embd] LayerNorm input of the indexer query
    float* idx_q = nullptr;       // [T, index_q_dim]
    float* idx_k_raw = nullptr;   // [T, index_head_dim] pre-LayerNorm indexer key
    float* idx_weights = nullptr; // [T, index_n_head]
    int32_t* sel_pos = nullptr;   // [T, index_top_k]
    int32_t* sel_cnt = nullptr;   // [T]

    // FFN / MoE scratch (aliases into scratch unless can_overlap_moe keeps routing inputs live across the mixer)
    bool can_overlap_moe = false;
    float* ffn_tmp = nullptr;        // [T, max(dense_ffn, expert_ffn)] (aliases scratch base)
    float* moe_latent_in = nullptr;  // [T, moe_latent]
    float* moe_latent_out = nullptr; // [T, moe_latent]
    float* router_logits = nullptr;  // [T, n_expert]
    int32_t* topk_ids = nullptr;     // [T, n_expert_used]
    float* topk_weights = nullptr;   // [T, n_expert_used]

    // MTP EH projection input: [T, 2 * n_embd] (aliases scratch base)
    float* mtp_eh = nullptr;

    void* ws = nullptr;
    size_t ws_bytes = 0;
    float* lm_in = nullptr;  // [max_logit_rows, n_embd]
    float* logits = nullptr; // [max_logit_rows, n_vocab] (rank 0 or tp_size == 1)
    float* local_logits = nullptr; // sharded [max_logit_rows, local_vocab] (tp_size > 1 only)

    std::byte* meta_dev = nullptr;
    size_t meta_bytes = 0;
    std::byte* meta_host = nullptr;
};

// Step buffers, allocated once by reserve() or reserve_elastic(); a step never allocates.
struct StepScratch {
    StepLimits limits;
    StepLimits prefill_max_limits;
    int prefill_mapped_tokens = 0;
    size_t prefill_chunk_bytes = 0;
    int64_t max_pages = 0;
    std::optional<gpu::DeviceBuffer> device;
    std::optional<gpu::VirtualBuffer> prefill_device;
    std::optional<gpu::PinnedBuffer> host;
    std::optional<gpu::PinnedBuffer> span_route_host; // pinned host staging for span routing ids/weights
    int64_t span_route_tokens = 0;                    // token capacity of span_route_host
    StepBuffers b;
    StepBuffers prefill_b;

    // Image rows to copy into the step's token embeddings after get_rows: prompt row dst <- image row src.
    struct ImageCopy {
        int64_t dst_row = 0;
        int64_t src_row = 0;
        int64_t n_rows = 0;
        const float* embeddings = nullptr;
    };
    std::vector<ImageCopy> image_copies;

    std::optional<gpu::Event> host_staging_done;
    bool host_staging_pending = false;
};

// A step's launch configuration and its metadata on the device.
struct StepMeta {
    int64_t T = 0;
    int64_t n_seqs = 0;
    int64_t n_seq_tokens = 0;
    int64_t max_context = 0;
    int64_t page_table_stride = 1;
    int64_t n_out = 0;
    bool all_logits = false;
    const int32_t* d_tokens = nullptr;
    const int32_t* d_cells = nullptr;
    const int32_t* d_seq_ids = nullptr;
    const int32_t* d_slot_ids = nullptr;
    const int32_t* d_page_table = nullptr;
    int snapshot_slot = -1;
    int64_t snapshot_tokens = -1;
};

size_t compute_step_ws(const NemochonkConfig& c, const NemochonkWeights& w, const StepLimits& L);
size_t layout_meta(std::byte* base, int64_t T, int64_t n_seqs, int64_t page_stride, int32_t** tokens, int32_t** cells,
                   int32_t** seq_ids, int32_t** slot_ids, int32_t** page_table);
Result<std::pair<size_t, size_t>> layout_step_buffers(const NemochonkConfig& c, const StepLimits& L, int64_t max_pages,
                                                      size_t ws_bytes, std::byte* dev, std::byte* host, StepBuffers& b,
                                                      bool reuse_fixed_logits, int tp_rank = 0, int tp_size = 1,
                                                      int64_t local_vocab = 0);
Status check_limits(const StepLimits& L);

inline int64_t max_pages_of(const StepLimits& L) {
    return (L.max_context + L.page_tokens - 1) / L.page_tokens;
}

} // namespace nemochonk_detail

struct Nemochonk::Impl {
    int device = 0;
    int tp_rank = 0;
    int tp_size = 1;
    int64_t local_vocab = 0;
    int64_t vocab_offset = 0;
    ModelSpec spec;
    NemochonkConfig config;
    NemochonkWeights weights;
    std::optional<DenseArena> arena;
    std::optional<gpu::DeviceBuffer> hc_diag; // [n_layer, 2, n_stream] retention diagonals of hc_*_mix
    std::optional<nemochonk::vision::Model> vision;
    nemochonk_detail::StepScratch scratch;
    const float* last_residual_dev = nullptr; // streams [T, n_stream, n_embd] after the last eager step
    const float* last_h_nextn_dev = nullptr;  // final normed readout [T, n_embd] before the LM head

    // Retention diagonal of one trunk HC connection (attn = true selects hc_attn_mix, false hc_ffn_mix).
    const float* hc_retention(int il, bool attn) const {
        return static_cast<const float*>(hc_diag->data()) + (size_t(il) * 2 + (attn ? 0 : 1)) * size_t(config.n_stream);
    }

    Result<const nemochonk_detail::StepBuffers*> select_buffers(const StepShape& shape, bool need_logits) const;
    Result<StepShape> stage(const StepPlan& plan, const ModelRuntime* rt, bool need_logits);
    Status check_runtime(const ModelRuntime& rt, int64_t T) const;
    nemochonk_detail::StepMeta upload_meta(const nemochonk_detail::StepBuffers& b, const StepShape& shape,
                                           cudaStream_t stream) const;
    Status embed(const nemochonk_detail::StepBuffers& b, const nemochonk_detail::StepMeta& meta, cudaStream_t stream,
                 ActivationDumper* dumper) const;
    Result<const float*> enqueue_span(const StepShape& shape, const nemochonk_detail::StepBuffers& b,
                                      const nemochonk_detail::StepMeta& meta, const ModelRuntime& rt,
                                      cudaStream_t stream);
    const float* run_head_span(const nemochonk_detail::StepBuffers& b, const nemochonk_detail::StepMeta& meta,
                               const ModelRuntime* rt, cudaStream_t stream);
    Status run_layer(const nemochonk_detail::StepBuffers& b, int il, int gdp_idx, int sparse_idx, bool reset_tier_cache,
                     const ModelRuntime& rt, const nemochonk_detail::StepMeta& meta, cudaStream_t stream,
                     ActivationDumper* dumper, int32_t* router_ids_out = nullptr,
                     float* router_weights_out = nullptr) const;
    Status run_layer_span_mixer(const nemochonk_detail::StepBuffers& b, int il, int gdp_idx, int sparse_idx,
                                bool reset_tier_cache, const ModelRuntime& rt,
                                const nemochonk_detail::StepMeta& meta, cudaStream_t stream) const;
    Status run_layer_span_shared(const nemochonk_detail::StepBuffers& b, int il,
                                 const nemochonk_detail::StepMeta& meta, int64_t token_offset,
                                 cudaStream_t stream) const;
    Status run_layer_span_moe(const nemochonk_detail::StepBuffers& b, int il,
                              const nemochonk_detail::StepMeta& meta, int64_t token_offset,
                              const float* latent_in, const int32_t* topk_ids, const float* topk_weights,
                              const ModelRuntime& rt, cudaStream_t stream) const;
    Status run_gdp(const NemochonkGdpWeights& gw, const nemochonk_detail::StepBuffers& b, const ModelRuntime& rt,
                   const nemochonk_detail::StepMeta& meta, int gdp_idx, int il, cudaStream_t stream,
                   ActivationDumper* dumper) const;
    Status run_mqa(const NemochonkSparseMqaWeights& qw, const nemochonk_detail::StepBuffers& b, const ModelRuntime& rt,
                   const nemochonk_detail::StepMeta& meta, int sparse_idx, bool reset_tier_cache,
                   cudaStream_t stream) const;
    Status run_moe(const NemochonkMoeWeights& mw, int layer, const nemochonk_detail::StepBuffers& b, int64_t T,
                   const float* ffn_input, const float* routed_input, const ModelRuntime& rt, cudaStream_t stream,
                   ActivationDumper* dumper, int32_t* router_ids_out, float* router_weights_out,
                   bool pre_routed = false) const;
    const float* lm_head(const nemochonk_detail::StepBuffers& b, const float* lm_in, int64_t n_out,
                         const ModelRuntime* rt, cudaStream_t stream, const DenseWeight* weight = nullptr) const;
    const float* run_head(const nemochonk_detail::StepBuffers& b, const nemochonk_detail::StepMeta& meta,
                          const ModelRuntime* rt, cudaStream_t stream, ActivationDumper* dumper);
};

} // namespace am
