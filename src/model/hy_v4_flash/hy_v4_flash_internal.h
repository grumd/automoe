#pragma once

#include "base/log.h"
#include "base/time.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/engram.h"
#include "kernels/arch/ihc.h"
#include "kernels/arch/mla.h"
#include "kernels/kernels.h"
#include "kernels/norm.h"
#include "kernels/router.h"
#include "model/activation_dump.h"
#include "model/carver.h"
#include "model/hy_v4_flash/engram_io.h"
#include "model/hy_v4_flash/hy_v4_flash.h"
#include "runtime/tp_comm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

namespace am {

namespace hy_v4_flash_detail {

constexpr size_t kScratchAlign = 256;
constexpr float kEngramEps = 1.1920929e-7f;
// Sub-chunk cap for KV RAM tier block-cache resolution (decode/verify and short prefills).
constexpr int64_t kKvTierCachedStepMaxTokens = 16;

inline double gib(uint64_t bytes) {
    return double(bytes) / double(1ull << 30);
}

inline size_t align_up(size_t n, size_t align) {
    return ((n + align - 1) / align) * align;
}

inline int64_t max_pages_of(const StepLimits& L) {
    return (L.max_context + L.page_tokens - 1) / L.page_tokens;
}

inline uint64_t engram_row_bytes_of(const HyV4FlashWeights& w) {
    const TensorInfo* t = w.per_layer_tok_embd;
    return t != nullptr ? row_bytes(*quant_info(t->type), t->ne[0]) : 0;
}

// Per-step metadata layout (shared between host pinned staging and device copy).
struct MetaLayout {
    int32_t* tokens = nullptr;
    int32_t* cells = nullptr;
    int32_t* pos = nullptr;      // section-major [4][T]
    int32_t* pool_pos = nullptr; // section-major [4][T]
    int32_t* seq_ids = nullptr;
    std::array<int32_t*, 2> page_tables{};
};

// Pointers into the step buffers, carved by layout_step_buffers().
struct StepBuffers {
    // Persistent across a layer
    float* residual = nullptr; // [T, hc * E]
    float* xn = nullptr;       // [T, hc * E] flat RMSNorm of residual
    float* x = nullptr;        // [T, E]
    float* blk_out = nullptr;  // [T, E]
    float* hc_mixes = nullptr; // [T, 2 * hc]
    float* hc_post = nullptr;  // [T, hc]

    // Stage-union region: Engram, MLA, and FFN/MoE never overlap within a layer.
    // Engram
    float* engram_rows = nullptr;   // [T, n_cols, ple_head_dim]
    float* engram_valid = nullptr;  // [T, n_cols]
    float* engram_normed = nullptr; // [T, n_cols * ple_head_dim]
    float* engram_kv = nullptr;     // [T, hc + 1, E]

    // MLA + sparse pooled indexer
    float* mla_q_resid = nullptr;     // [T, q_lora]
    float* mla_q_b = nullptr;         // [T, max_head * head_dim_k]
    float* mla_q_nope = nullptr;      // [T, max_head * n_nope]
    float* mla_q_pe = nullptr;        // [T, max_head * n_rot]
    float* mla_kv_a = nullptr;        // [T, kv_lora + n_rot]
    float* mla_kv_cmpr = nullptr;     // [T, kv_lora]
    float* mla_k_pe = nullptr;        // [T, n_rot]
    float* mla_q_cur = nullptr;       // [T, max_head * (kv_lora + n_rot)]
    float* mla_attn_latent = nullptr; // [T, max_head * kv_lora]
    float* mla_gate = nullptr;        // [T, max_head * head_dim_v]
    float* mla_attn_gated = nullptr;  // [T, max_head * head_dim_v]
    float* idx_q = nullptr;           // [T, idx_n_head * idx_head_size]
    float* idx_k = nullptr;           // [T, idx_head_size]
    float* idx_iv = nullptr;          // [T, idx_head_size]
    float* idx_ig = nullptr;          // [T, idx_head_size]
    float* idx_weights = nullptr;     // [T, idx_n_head]
    int32_t* mla_sel_pos = nullptr;   // [T, indexer_top_k]
    int32_t* mla_sel_cnt = nullptr;   // [T]

    // FFN / LatentMoE
    float* ffn_gate = nullptr;       // [T, max_ffn_width]
    float* ffn_up = nullptr;         // [T, max_ffn_width]
    float* ffn_act = nullptr;        // [T, max_ffn_width]
    float* sh_out = nullptr;         // [T, E]
    float* router_logits = nullptr;  // [T, n_expert]
    int32_t* topk_ids = nullptr;     // [T, n_expert_used]
    float* topk_weights = nullptr;   // [T, n_expert_used]
    float* moe_latent_in = nullptr;  // [T, expert_latent_dim]
    float* moe_latent_out = nullptr; // [T, expert_latent_dim]

    // Shared workspace (matmul + MLA indexer + MLA attend)
    void* ws = nullptr;
    size_t ws_bytes = 0;

    // Logits and last-token gather
    float* lm_in = nullptr;
    float* logits = nullptr;
    float* local_logits = nullptr;

    // Device copy of step metadata + fixed sequential row indices for Engram get_rows
    std::byte* meta_dev = nullptr;
    size_t meta_bytes = 0;
    int32_t* engram_iota = nullptr;

    // Pinned host staging: metadata, Engram raw rows, Engram F32 valid flags
    std::byte* meta_host = nullptr;
    void* engram_raw = nullptr;
    float* engram_valid_host = nullptr;
};

struct StepScratch {
    StepLimits limits;
    StepLimits prefill_max_limits;
    int prefill_mapped_tokens = 0;
    size_t prefill_chunk_bytes = 0;
    int64_t max_pages = 0;
    uint64_t engram_row_bytes = 0;
    std::optional<gpu::DeviceBuffer> device;
    std::optional<gpu::VirtualBuffer> prefill_device;
    std::optional<gpu::PinnedBuffer> host;
    StepBuffers b;
    StepBuffers prefill_b;

    std::optional<gpu::Event> host_staging_done;
    bool host_staging_pending = false;

    struct ImageCopy {
        int64_t dst_row = 0;
        int64_t src_row = 0;
        int64_t n_rows = 0;
        const float* embeddings = nullptr;
    };
    std::vector<ImageCopy> image_copies;
};

struct StepMeta {
    int64_t T = 0;
    int64_t n_seqs = 0;
    int64_t n_seq_tokens = 0;
    int64_t max_context = 0;
    int64_t page_table_stride = 1;
    int64_t n_out = 0;
    bool all_logits = false;
    bool mrope = false;

    const int32_t* d_tokens = nullptr;
    const int32_t* d_cells = nullptr;
    const int32_t* d_pos = nullptr;      // [4][T]
    const int32_t* d_pool_pos = nullptr; // [4][T]
    const int32_t* d_seq_ids = nullptr;
    std::array<const int32_t*, 2> d_page_tables{};

    const void* engram_raw_src = nullptr;
    const float* engram_valid_src = nullptr;
    const gpu::Doorbell* engram_wait = nullptr;
    uint64_t engram_wait_seq = 0;
};

struct DflyTapState {
    bool enabled = false;
    int n_layers = 0;
    int max_rows = 0;
    std::vector<std::vector<int>> slots_by_layer; // [target.n_layer] -> DFly layer indices
    std::optional<gpu::DeviceBuffer> buf;
    float* hidden = nullptr;
    int32_t* topk = nullptr;
};

size_t dfly_tap_buffer_bytes(const HyV4FlashConfig& c, int n_dfly_layers, int max_rows);
Status allocate_dfly_tap(int device, const HyV4FlashConfig& c, DflyTapState& tap, int max_rows);

size_t compute_max_matmul_ws(const HyV4FlashConfig& c, const HyV4FlashWeights& w, int64_t T);
size_t compute_step_ws(const HyV4FlashConfig& c, const HyV4FlashWeights& w, const StepLimits& L, int tp_size = 1);
size_t layout_meta(std::byte* base, int64_t T, int64_t n_seqs, int64_t page_stride, size_t n_tables, MetaLayout& out);
Result<std::pair<size_t, size_t>> layout_step_buffers(const HyV4FlashConfig& c, const StepLimits& L, int64_t max_pages,
                                                      uint64_t engram_row_bytes, size_t ws_bytes, std::byte* dev,
                                                      std::byte* host, StepBuffers& b, int64_t engram_iota_tokens = -1,
                                                      bool reuse_fixed_logits = false, int tp_rank = 0, int tp_size = 1,
                                                      int64_t local_vocab = 0);
Status check_limits(const StepLimits& L);

} // namespace hy_v4_flash_detail

struct HyV4Flash::Impl {
    int device = 0;
    int tp_rank = 0;
    int tp_size = 1;
    int64_t local_vocab = 0;
    int64_t vocab_offset = 0;
    ModelSpec spec;
    HyV4FlashConfig config;
    HyV4FlashWeights weights;
    float hc_head_scale_host = 0.0f;
    std::optional<DenseArena> arena;
    std::optional<hy_v4_flash::vision::Model> vision;
    hy_v4_flash_detail::StepScratch scratch;
    // After scratch, so it is destroyed first: its I/O workers write scratch's pinned staging. Rank 0 only.
    std::unique_ptr<hy_v4_flash_detail::EngramIo> engram_io;
    const Impl* engram_peer = nullptr; // rank > 0: rank 0, whose Engram staging and read-ahead this rank reads
    const float* last_residual_dev = nullptr;
    hy_v4_flash_detail::DflyTapState dfly_tap;

    // The rank whose EngramIo serves this rank's Engram layers (itself on rank 0), null without one.
    const Impl* engram_owner() const {
        return engram_io ? this : (engram_peer != nullptr && engram_peer->engram_io ? engram_peer : nullptr);
    }

    Status check_runtime(const ModelRuntime& rt) const;
    Result<const hy_v4_flash_detail::StepBuffers*> select_buffers(const StepShape& shape, bool need_logits) const;
    Result<StepShape> stage(const StepPlan& plan, const ModelRuntime* rt, bool need_logits, bool skip_engram = false);
    Status check_staging_set(const StepShape& shape) const;
    hy_v4_flash_detail::StepMeta upload_meta(const hy_v4_flash_detail::StepBuffers& b, const StepShape& shape,
                                             uint64_t step_seq, cudaStream_t stream) const;

    Status embed(const hy_v4_flash_detail::StepBuffers& b, const hy_v4_flash_detail::StepMeta& meta,
                 cudaStream_t stream, ActivationDumper* dumper) const;
    void run_engram(const hy_v4_flash_detail::StepBuffers& b, int il, int engram_idx,
                    const hy_v4_flash_detail::StepMeta& meta, float* residual, cudaStream_t stream,
                    ActivationDumper* dumper) const;
    Status run_layer(const hy_v4_flash_detail::StepBuffers& b, int il, const ModelRuntime& rt,
                     const hy_v4_flash_detail::StepMeta& meta, float* residual, bool have_pre_norm, bool want_next_norm,
                     cudaStream_t stream, ActivationDumper* dumper, int32_t* router_ids_out,
                     float* router_weights_out) const;
    const float* run_head(const hy_v4_flash_detail::StepBuffers& b, const hy_v4_flash_detail::StepMeta& meta,
                          const float* residual, bool have_pre_norm, const ModelRuntime* rt, cudaStream_t stream,
                          ActivationDumper* dumper) const;
};

} // namespace am
