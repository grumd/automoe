#pragma once

#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/activation_dump.h"
#include "model/dense_arena.h"
#include "model/gemma4/gemma4.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace am {

namespace gemma4_detail {

// Pointers into one set of step buffers, carved by layout_step_buffers().
struct StepBuffers {
    float* residual = nullptr; // [T, n_embd]: the layer input, attn_out after attention, l_out after the FFN
    float* xn = nullptr;       // [T, n_embd]: attn_norm, then ffn_norm_1, then ffn_norm_2 (the experts' input)
    float* blk = nullptr;      // [T, n_embd]: attention output, the router input, the FFN's post norm
    float* mlp = nullptr;      // [T, n_embd]: ffn_mlp, then ffn_mlp + ffn_moe
    float* moe = nullptr;      // [T, n_embd]: the routed experts' sum, then ffn_moe
    // Attention and the dense MLP never overlap within a layer, so they share one region.
    float* q = nullptr; // [T, n_head, head_dim]
    float* k = nullptr; // [T, n_head_kv, head_dim]
    float* v = nullptr;
    float* attn = nullptr;          // [T, n_head, head_dim]
    float* mlp_gate = nullptr;      // [T, dense_ffn]
    float* mlp_up = nullptr;        // [T, dense_ffn], then the GeGLU in place
    float* router_logits = nullptr; // [T, n_expert]
    int32_t* topk_ids = nullptr;    // [T, n_expert_used]
    float* topk_weights = nullptr;

    // The shared q8_1 copies (kernels::Q8_1Activations): xn feeds Q/K/V and gate/up for every width; tmp holds a
    // producer's fused copy at decode widths (q8_1_rows tokens), for the GeGLU feeding the down projection.
    void* q8_1_xn = nullptr;
    size_t q8_1_xn_bytes = 0;
    void* q8_1_tmp = nullptr;
    size_t q8_1_tmp_bytes = 0;
    int64_t q8_1_rows = 0;

    void* ws = nullptr;
    size_t ws_bytes = 0;

    float* lm_in = nullptr;  // [max_logit_rows, n_embd]: the gathered last rows, then their final norm
    float* logits = nullptr; // [max_logit_rows, n_vocab]

    std::byte* meta_dev = nullptr; // the device copy of meta_host
    size_t meta_bytes = 0;
    std::byte* meta_host = nullptr; // pinned staging
};

// Step buffers, allocated once by reserve() or reserve_elastic(); a step never allocates.
struct StepScratch {
    StepLimits limits;             // the fixed (decode) limits; max_tokens == 0 until reserve()
    StepLimits prefill_max_limits; // the elastic prefill VA limits; max_tokens == 0 when not elastic
    int prefill_mapped_tokens = 0;
    size_t prefill_chunk_bytes = 0;
    int64_t max_pages = 0; // page table entries per sequence and table
    std::optional<gpu::DeviceBuffer> device;
    std::optional<gpu::VirtualBuffer> prefill_device;
    std::optional<gpu::PinnedBuffer> host;
    StepBuffers b;
    StepBuffers prefill_b;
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
    const int32_t* d_pos = nullptr;
    const int32_t* d_seq_ids = nullptr;
    const int32_t* d_page_tables[2] = {}; // per KV table, [n_seqs, page_table_stride]
};

// The metadata of a step of T tokens and n_seqs sequences, n_tables page tables of page_stride pages each: tokens,
// cells, positions, sequence ids, then the page tables. Fixed by the shape, so a captured step keeps its pointers.
struct MetaLayout {
    int32_t* tokens = nullptr;
    int32_t* cells = nullptr;
    int32_t* pos = nullptr;
    int32_t* seq_ids = nullptr;
    int32_t* page_tables[2] = {};
};
size_t layout_meta(std::byte* base, int64_t T, int64_t n_seqs, int64_t page_stride, size_t n_tables, MetaLayout& out);

size_t compute_step_ws(const Gemma4Config& c, const Gemma4Weights& w, const StepLimits& L);
// Carves the device (dev) and pinned host (host) buffers for `L` into `b`; null bases only measure. With
// `reuse_fixed_logits` the logits are left to the caller (prefill sets reuse the decode set's). Returns {device
// bytes, host bytes}.
Result<std::pair<size_t, size_t>> layout_step_buffers(const Gemma4Config& c, const StepLimits& L, int64_t max_pages,
                                                      size_t ws_bytes, std::byte* dev, std::byte* host, StepBuffers& b,
                                                      bool reuse_fixed_logits);
Status check_limits(const StepLimits& L);

inline int64_t max_pages_of(const StepLimits& L) {
    return (L.max_context + L.page_tokens - 1) / L.page_tokens;
}

} // namespace gemma4_detail

struct Gemma4::Impl {
    int device = 0;
    ModelSpec spec;
    Gemma4Config config;
    Gemma4Weights weights;
    std::optional<DenseArena> arena;
    gemma4_detail::StepScratch scratch;
    const float* last_residual_dev = nullptr;

    Result<const gemma4_detail::StepBuffers*> select_buffers(const StepShape& shape, bool need_logits) const;
    Result<StepShape> stage(const StepPlan& plan, const ModelRuntime* rt, bool need_logits);
    Status check_runtime(const ModelRuntime& rt) const;
    gemma4_detail::StepMeta upload_meta(const gemma4_detail::StepBuffers& b, const StepShape& shape,
                                        cudaStream_t stream) const;
    void embed(const gemma4_detail::StepBuffers& b, const gemma4_detail::StepMeta& meta, cudaStream_t stream,
               ActivationDumper* dumper) const;
    void run_layer(const gemma4_detail::StepBuffers& b, int il, const ModelRuntime& rt,
                   const gemma4_detail::StepMeta& meta, cudaStream_t stream, ActivationDumper* dumper,
                   int32_t* router_ids_out = nullptr, float* router_weights_out = nullptr) const;
    const float* run_head(const gemma4_detail::StepBuffers& b, const gemma4_detail::StepMeta& meta, cudaStream_t stream,
                          ActivationDumper* dumper) const;
};

} // namespace am
