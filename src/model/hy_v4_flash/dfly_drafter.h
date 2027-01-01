#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "model/drafter.h"
#include "model/hy_v4_flash/dfly_config.h"
#include "model/hy_v4_flash/dfly_weights.h"
#include "model/hy_v4_flash/hy_v4_flash.h"
#include "runtime/tp_comm.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace am {

// Checkpoint-native DFly2.1 5-layer speculative drafter (--spec dfly / --spec dfly,ngram) for Hy4.1-Flash.
// Reuses the target model's sparse MLA KV slabs and top-k indexer positions with zero extra KV cache allocation.
class DflyDrafter final : public Drafter {
public:
    // Validates hy_v4_flash.dfly.* config, binds and uploads DFly weights to every TP rank, and enables target taps
    // on each HyV4Flash rank. Must be called before HyV4Flash::reserve().
    static Result<std::unique_ptr<DflyDrafter>> create(const GgufModel& gguf, const DraftConfig& cfg,
                                                       std::span<HyV4Flash* const> ranks,
                                                       std::span<const int> devices);

    std::string_view name() const override { return "dfly"; }
    std::string config_text() const override;
    DraftRequirements requirements() const override;
    Result<size_t> reserve_fixed(const DraftCapacity& cap) override;
    Status bind(const BoundTarget& target) override;
    Status on_admit(int seq, int64_t cached_cells) override;
    Status on_target_step(const TargetStep& step) override;
    bool supports_batched_propose() const override { return true; }
    Proposal propose(const DraftQuery& query, const DraftStaging& staging) override;
    void on_finish(int seq) override;

private:
    struct RankScratch {
        std::optional<gpu::DeviceBuffer> dev;
        std::optional<gpu::PinnedBuffer> host;

        // Per-sequence GPU state
        float* seq_hidden = nullptr; // [max_seqs, E]
        int32_t* seq_topk = nullptr; // [max_seqs, n_dfly_layers, target_top_k]

        // Step activations (for W = block_size)
        float* blocks = nullptr;    // [W, E]
        float* x = nullptr;         // [W, E]
        float* blk_out = nullptr;   // [W, E]
        float* fused_in = nullptr;  // [2 * E]
        float* fused_out = nullptr; // [E]

        // MLA attention scratch
        float* mla_q_resid = nullptr;     // [W, q_lora]
        float* mla_q_b = nullptr;         // [W, max_local_head * head_dim_k]
        float* mla_q_nope = nullptr;      // [W, max_local_head * n_nope]
        float* mla_q_pe = nullptr;        // [W, max_local_head * n_rot]
        float* mla_kv_a = nullptr;        // [W, kv_lora + n_rot]
        float* mla_kv_cmpr = nullptr;     // [W, kv_lora]
        float* mla_k_pe = nullptr;        // [W, n_rot]
        float* mla_q_cur = nullptr;       // [W, max_local_head * (kv_lora + n_rot)]
        float* mla_attn_latent = nullptr; // [W, max_local_head * kv_lora]
        float* mla_gate = nullptr;        // [W, max_local_head * head_dim_v]
        float* mla_attn_gated = nullptr;  // [W, max_local_head * head_dim_v]
        int32_t* sparse_pos = nullptr;    // [W, out_stride]

        // Dense SwiGLU FFN scratch
        float* ffn_gate = nullptr; // [W, local_ff]
        float* ffn_up = nullptr;   // [W, local_ff]
        float* ffn_act = nullptr;  // [W, local_ff]

        // Base logits + logit correction + confidence head
        float* base_logits = nullptr; // [max_drafts, local_vocab]
        float* prev_embed = nullptr;  // [E]
        float* lc_gate = nullptr;     // [local_lc_inter]
        float* lc_up = nullptr;       // [local_lc_inter]
        float* lc_act = nullptr;      // [local_lc_inter]
        float* lc_low = nullptr;      // [lc_rank]
        float* lc_delta = nullptr;    // [local_vocab]
        float* conf_prob = nullptr;   // [1]

        // Device metadata + shared workspace
        int32_t* d_block_ids = nullptr;  // [W]
        int32_t* d_cells = nullptr;      // [W]
        int32_t* d_pos = nullptr;        // [4 * W]
        int32_t* d_page_table = nullptr; // [max_pages]
        int32_t* d_prev_tok = nullptr;   // [1]
        int32_t* d_next_tok = nullptr;   // [1]
        void* ws = nullptr;
        size_t ws_bytes = 0;

        // Pinned host staging
        int32_t* h_block_ids = nullptr;  // [W]
        int32_t* h_cells = nullptr;      // [W]
        int32_t* h_pos = nullptr;        // [4 * W]
        int32_t* h_page_table = nullptr; // [max_pages]
        int32_t* h_prev_tok = nullptr;   // [1]
        int32_t* h_next_tok = nullptr;   // [1]
        float* h_conf_prob = nullptr;    // [1]
    };

    DflyDrafter(DflyConfig dc, std::vector<DflyWeights> weights, std::vector<HyV4Flash*> ranks,
                std::vector<int> devices, const DraftConfig& cfg);
    int max_drafts() const;
    size_t compute_rank_ws(int r, int max_local_head, int out_stride) const;
    Status run_layer(int r, int l, int seq, int64_t n_done, int width, int out_stride, int64_t page_table_stride,
                     const ModelRuntime& rt, cudaStream_t stream);

    DflyConfig dc_;
    std::vector<DflyWeights> weights_;
    std::vector<HyV4Flash*> ranks_;
    std::vector<int> devices_;
    int tp_size_ = 1;
    int n_max_ = 7;
    float p_min_ = 0.0f;

    int max_seqs_ = 0;
    int64_t max_pages_ = 0;
    std::vector<RankScratch> scratch_;
    std::vector<bool> seq_ready_;

    std::vector<gpu::Stream*> streams_;
    const TpComm* tp_ = nullptr;
};

} // namespace am
