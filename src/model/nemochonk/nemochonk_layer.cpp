#include "base/log.h"
#include "gguf/quant.h"
#include "kernels/activations.h"
#include "kernels/arch/dsa.h"
#include "kernels/arch/gdp.h"
#include "kernels/arch/vision.h"
#include "kernels/arch/wide_residual.h"
#include "kernels/kernels.h"
#include "kernels/norm.h"
#include "kernels/router.h"
#include "model/nemochonk/nemochonk_internal.h"
#include "runtime/p2p.h"

#include <algorithm>
#include <array>
#include <format>

namespace am {

using namespace nemochonk_detail;

namespace {

int32_t* router_ids_dst(const StepBuffers& b, int32_t* router_ids_out) {
    return router_ids_out != nullptr ? router_ids_out : b.topk_ids;
}

float* router_weights_dst(const StepBuffers& b, float* router_weights_out) {
    return router_weights_out != nullptr ? router_weights_out : b.topk_weights;
}

// Sums `update`'s partials and applies the wide-residual write; decode-sized tensors fold both into one LL kernel.
Status reduce_full_wide_write(const ModelRuntime& rt, int tp_rank, int tp_size, float* update,
                              const float* extra_update, float* residual, const float* write_scale,
                              const float* retention, int64_t n_embd, int64_t n_streams, int64_t n_tokens,
                              cudaStream_t stream) {
    if (n_tokens <= 0)
        return {};
    if (tp_size <= 1) {
        kernels::wide_residual_write(residual, update, extra_update, write_scale, retention, n_embd, n_streams,
                                     n_tokens, stream);
        return {};
    }
    if (rt.tp == nullptr)
        return make_error("Nemochonk::forward: TP={} needs ModelRuntime::tp", tp_size);
    const int64_t n_elems = n_tokens * n_embd;
    if (n_elems <= TpComm::kLlSlotLines) {
        const TpComm::LlSlot slot = rt.tp->ll_slot(tp_rank);
        kernels::wide_residual_write_allreduce_ll(residual, update, extra_update, write_scale, retention, n_embd,
                                                  n_streams, n_tokens, slot.seq_dev, slot.my_lines, slot.peer_lines,
                                                  slot.slot_lines, stream);
        return {};
    }
    rt.tp->all_reduce_f32(tp_rank, update, n_elems, stream);
    kernels::wide_residual_write(residual, update, extra_update, write_scale, retention, n_embd, n_streams, n_tokens,
                                 stream);
    return {};
}

// Same reduction as reduce_full_wide_write, fused with the following wide-residual read norm into `out`.
Status reduce_full_wide_write_read_norm(const ModelRuntime& rt, int tp_rank, int tp_size, float* update,
                                        const float* extra_update, float* residual, const float* write_scale,
                                        const float* retention, const float* read_scale, const float* gamma,
                                        float eps, float* out, int64_t n_embd, int64_t n_streams, int64_t n_tokens,
                                        cudaStream_t stream) {
    if (n_tokens <= 0)
        return {};
    if (tp_size <= 1) {
        kernels::wide_residual_write_read_norm(residual, update, extra_update, write_scale, retention, read_scale,
                                               gamma, eps, out, n_embd, n_streams, n_tokens, stream);
        return {};
    }
    if (rt.tp == nullptr)
        return make_error("Nemochonk::forward: TP={} needs ModelRuntime::tp", tp_size);
    const int64_t n_elems = n_tokens * n_embd;
    if (n_elems <= TpComm::kLlSlotLines) {
        const TpComm::LlSlot slot = rt.tp->ll_slot(tp_rank);
        kernels::wide_residual_write_allreduce_ll_read_norm(residual, update, extra_update, write_scale, retention,
                                                            read_scale, gamma, eps, out, n_embd, n_streams, n_tokens,
                                                            slot.seq_dev, slot.my_lines, slot.peer_lines,
                                                            slot.slot_lines, stream);
        return {};
    }
    rt.tp->all_reduce_f32(tp_rank, update, n_elems, stream);
    kernels::wide_residual_write_read_norm(residual, update, extra_update, write_scale, retention, read_scale, gamma,
                                           eps, out, n_embd, n_streams, n_tokens, stream);
    return {};
}

// Reduces the routed latent partials and applies the RMS norm; one-row decode folds both into the LL kernel.
Status reduce_full_rms_norm(const ModelRuntime& rt, int tp_rank, int tp_size, float* x, const float* gamma,
                            int64_t n_rows, int64_t row_size, int64_t gamma_rows, float eps, cudaStream_t stream) {
    if (n_rows <= 0)
        return {};
    if (tp_size <= 1) {
        kernels::rms_norm(x, gamma, x, n_rows, row_size, gamma_rows, eps, stream);
        return {};
    }
    if (rt.tp == nullptr)
        return make_error("Nemochonk::forward: TP={} needs ModelRuntime::tp", tp_size);
    rt.tp->all_reduce_f32_rms_norm(tp_rank, x, gamma, n_rows, row_size, gamma_rows, eps, stream);
    return {};
}

} // namespace

Status Nemochonk::Impl::embed(const StepBuffers& b, const StepMeta& meta, cudaStream_t stream,
                              ActivationDumper* dumper) const {
    const NemochonkConfig& c = config;
    const DenseWeight& e = weights.global.token_embd;
    kernels::get_rows(e.tensor->type, e.data, row_bytes(*quant_info(e.tensor->type), c.n_embd), c.n_embd, meta.d_tokens,
                      meta.T, b.x, stream);
    if (!scratch.image_copies.empty()) {
        for (const StepScratch::ImageCopy& copy : scratch.image_copies) {
            if (copy.dst_row < 0 || copy.dst_row + copy.n_rows > meta.T || copy.src_row < 0)
                return make_error("Nemochonk::forward: image copy rows [{}, {}) -> [{}, {}) outside the step",
                                  copy.src_row, copy.src_row + copy.n_rows, copy.dst_row, copy.dst_row + copy.n_rows);
            gpu::copy_async(b.x + copy.dst_row * c.n_embd, copy.embeddings + copy.src_row * c.n_embd,
                            size_t(copy.n_rows) * size_t(c.n_embd) * sizeof(float), stream);
        }
    }
    if (dumper != nullptr)
        dumper->write_f32("inp_embed", b.x, {c.n_embd, meta.T, 1, 1}, stream);
    kernels::wide_residual_init(b.x, b.residual, c.n_embd, c.n_stream, meta.T, stream);
    return {};
}

Status Nemochonk::Impl::run_gdp(const NemochonkGdpWeights& gw, const StepBuffers& b, const ModelRuntime& rt,
                                const StepMeta& meta, int gdp_idx, int il, cudaStream_t stream,
                                ActivationDumper* dumper) const {
    const NemochonkConfig& c = config;
    const int64_t T = meta.T;
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    const int64_t q_width = c.gdp_q_dim();
    const int64_t k_width = c.gdp_k_dim();
    const int64_t v_width = c.gdp_v_dim();
    const int64_t conv_dim = c.gdp_conv_dim();
    const auto dump = [&](const char* name, const float* ptr, std::array<int64_t, 4> ne) {
        if (dumper != nullptr)
            dumper->write_f32(std::format("{}-{}", name, il), ptr, ne, stream);
    };

    // Project q, k, v, gate, alpha and beta from xn in one fused decode launch (individual matmuls otherwise).
    // For T == 1, q, k and v form one contiguous row of gdp_qkv so no pack copies are needed; gate stays in gdp_tmp
    // until the gated recurrence reads it.
    float* const qkv_base = T == 1 ? b.gdp_qkv : b.gdp_conv;
    float* const gdp_qkv_ys[6] = {
        qkv_base,
        qkv_base + T * q_width,
        qkv_base + T * (q_width + k_width),
        b.gdp_tmp,
        b.gdp_alpha,
        b.gdp_beta_logit,
    };
    const kernels::WeightView gdp_proj[6] = {
        gw.q.view(), gw.k.view(), gw.v.view(), gw.gate.view(), gw.alpha.view(), gw.beta.view(),
    };
    kernels::matmul_multi(gdp_proj, gdp_qkv_ys, 6, b.xn, T, ws, stream);
    if (T > 1) {
        AM_CHECK(gpu::copy_2d_async(b.gdp_qkv, size_t(conv_dim) * sizeof(float), b.gdp_conv,
                                    size_t(q_width) * sizeof(float), size_t(q_width) * sizeof(float), size_t(T),
                                    stream));
        AM_CHECK(gpu::copy_2d_async(b.gdp_qkv + q_width, size_t(conv_dim) * sizeof(float), b.gdp_conv + T * q_width,
                                    size_t(k_width) * sizeof(float), size_t(k_width) * sizeof(float), size_t(T),
                                    stream));
        AM_CHECK(gpu::copy_2d_async(b.gdp_qkv + q_width + k_width, size_t(conv_dim) * sizeof(float),
                                    b.gdp_conv + T * (q_width + k_width), size_t(v_width) * sizeof(float),
                                    size_t(v_width) * sizeof(float), size_t(T), stream));
    }
    dump("gdp_qkv", b.gdp_qkv, {conv_dim, T, 1, 1});
    kernels::gdp_gates(b.gdp_alpha, b.gdp_beta_logit, gw.a.f32(), gw.dt_bias.f32(), b.gdp_g, b.gdp_beta, T,
                       c.ssm_n_v_head, c.gdp_householder, c.gdp_decay_clamp, c.gdp_decay_min, stream);

    float* conv_state = rt.states->region_base(NemochonkConfig::kRegionGdpConv, gdp_idx);
    const int64_t conv_stride = rt.states->region_slot_stride(NemochonkConfig::kRegionGdpConv);
    float* conv_snap = meta.snapshot_slot < 0 ? nullptr : conv_state + meta.snapshot_slot * conv_stride;
    float* stash_conv = rt.verify_scratch != nullptr
                            ? rt.verify_scratch->region_base(NemochonkConfig::kRegionGdpConv, gdp_idx)
                            : nullptr;
    const int64_t stash_stride = rt.verify_scratch != nullptr ? rt.verify_scratch->entry_stride() : 0;
    const int64_t stash_w = rt.verify_scratch != nullptr ? rt.verify_scratch->max_width() : 0;
    kernels::gdp_conv_silu(b.gdp_qkv, conv_dim, gw.conv1d.f32(), conv_state, conv_stride, meta.d_slot_ids, b.gdp_conv,
                           stash_conv, stash_stride, stash_w, meta.snapshot_tokens, conv_snap, 0, meta.n_seqs,
                           meta.n_seq_tokens, conv_dim, stream);
    dump("gdp_conv", b.gdp_conv, {conv_dim, T, 1, 1});

    const float* q = b.gdp_conv;
    const float* k = b.gdp_conv + q_width;
    const float* v = b.gdp_conv + q_width + k_width;
    float* state = rt.states->region_base(NemochonkConfig::kRegionGdpState, gdp_idx);
    const int64_t state_stride = rt.states->region_slot_stride(NemochonkConfig::kRegionGdpState);
    const int64_t value_dim = c.gdp_value_dim();
    if (rt.verify_scratch != nullptr) {
        float* stash_state = rt.verify_scratch->region_base(NemochonkConfig::kRegionGdpState, gdp_idx);
        kernels::gdp_recurrent(q, conv_dim, k, conv_dim, v, conv_dim, b.gdp_g, b.gdp_beta, state, state_stride,
                               meta.d_slot_ids, b.gdp_rec, stash_state, stash_stride, stash_w, meta.n_seqs,
                               meta.n_seq_tokens, c.ssm_n_v_head, c.ssm_n_k_head, c.ssm_state, value_dim,
                               c.gdp_householder, stream);
    } else {
        float* state_snap = meta.snapshot_slot < 0 ? nullptr : state + meta.snapshot_slot * state_stride;
        kernels::gdp_prefill_recurrent(q, conv_dim, k, conv_dim, v, conv_dim, b.gdp_g, b.gdp_beta, state, state_stride,
                                       meta.d_slot_ids, b.gdp_rec, meta.snapshot_tokens, state_snap, 0, meta.n_seqs,
                                       meta.n_seq_tokens, c.ssm_n_v_head, c.ssm_n_k_head, c.ssm_state, value_dim,
                                       c.gdp_householder, stream);
    }

    // out * silu(gate), then per-head RMS norm over value_dim with ssm_norm (head-major [n_v_heads, value_dim]).
    kernels::glu(kernels::GluAct::Silu, b.gdp_tmp, b.gdp_rec, b.gdp_rec, T, c.ssm_inner, stream);
    dump("gdp_gated", b.gdp_rec, {c.ssm_inner, T, 1, 1});
    kernels::rms_norm(b.gdp_rec, gw.norm.f32(), b.gdp_rec, T * c.ssm_n_v_head, value_dim, c.ssm_n_v_head, c.rms_eps,
                      stream);
    dump("gdp_normed", b.gdp_rec, {c.ssm_inner, T, 1, 1});
    kernels::matmul(gw.out.view(), b.gdp_rec, b.blk_out, T, ws, stream);
    return {};
}

Status Nemochonk::Impl::run_mqa(const NemochonkSparseMqaWeights& qw, const StepBuffers& b, const ModelRuntime& rt,
                                const StepMeta& meta, int sparse_idx, bool reset_tier_cache,
                                cudaStream_t stream) const {
    const NemochonkConfig& c = config;
    const int64_t T = meta.T;
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    KvPool& kv = rt.kv[0];
    const int64_t page_tokens = kv.geometry().page_tokens;
    const KvType kv_type = kv.geometry().kv_type;
    const int32_t* seq_ids_arg = meta.n_seqs > 1 ? meta.d_seq_ids : nullptr;
    const int64_t n_sel_max = c.index_top_k;

    // The four xn projections fuse into one decode matvec; the LayerNorm'ed index query follows separately.
    const kernels::WeightView mqa_proj[5] = {
        qw.q.view(), qw.k.view(), qw.v.view(), qw.index_k.view(), qw.index_proj.view(),
    };
    float* const mqa_dst[5] = {b.mqa_q, b.mqa_k, b.mqa_v, b.idx_k_raw, b.idx_weights};
    kernels::matmul_multi(mqa_proj, mqa_dst, 5, b.xn, T, ws, stream);
    kernels::layer_norm(b.xn, qw.index_q_norm.f32(), qw.index_q_norm_bias.f32(), b.idx_q_in, T, c.n_embd,
                        c.index_norm_eps, stream);
    kernels::matmul(qw.index_q.view(), b.idx_q_in, b.idx_q, T, ws, stream);

    const int active_pages = kv.is_tiered() ? kv.active_page_limit() : 0;
    const bool tier_stage_prefill =
        kv.is_tiered() && T > kKvTierStageMinTokens && active_pages <= kv.tier_stage_capacity_pages(1);
    const int32_t* tier_b2s = (kv.is_tiered() && !tier_stage_prefill) ? kv.tier_block_to_slot(sparse_idx) : nullptr;
    void* tier_k = tier_b2s != nullptr ? kv.tier_k_vram(sparse_idx) : nullptr;
    void* tier_v = tier_b2s != nullptr ? kv.tier_v_vram(sparse_idx) : nullptr;
    const kernels::KvHostSlabs host_kv =
        (kv.is_tiered() && kv.is_host_writer()) ? kv.tier_host_slabs(sparse_idx) : kernels::KvHostSlabs{};
    kernels::dsa_append_kv(b.mqa_k, b.mqa_v, b.idx_k_raw, qw.index_k_norm.f32(), qw.index_k_norm_bias.f32(),
                           c.index_norm_eps, meta.d_cells, seq_ids_arg, meta.d_page_table, meta.page_table_stride,
                           kv.k_base(sparse_idx), kv.k_page_stride_bytes(), kv.v_base(sparse_idx),
                           kv.v_page_stride_bytes(), kv.side_raw_base(sparse_idx), kv.side_raw_page_stride(), T,
                           page_tokens, c.n_head_kv, c.head_dim, c.index_head_dim, stream, tier_b2s, tier_k, tier_v,
                           kv.geometry().block_tokens, kv_type, host_kv);
    const auto* raw_base = kv.side_raw_base(sparse_idx);
    const int64_t raw_stride = kv.side_raw_page_stride();
    const int64_t top_k = c.index_top_k;
    if (tp_size > 1 && meta.max_context > top_k && meta.max_context > (int64_t(1) << 24))
        return make_error("Nemochonk::forward: TP indexer exchange encodes cell indices in fp32 exactly only up to "
                          "context {} (got {})",
                          int64_t(1) << 24, meta.max_context);
    if (tp_size <= 1 || meta.max_context <= top_k) {
        // Single-GPU, or a TP context whose whole visible span fits top_k: the local causal fast path needs no
        // exchange (not even for T > 1 prefill/verify or batched decode).
        kernels::dsa_indexer_select(b.idx_q, b.idx_weights, raw_base, raw_stride, meta.d_cells, seq_ids_arg,
                                    meta.d_page_table, meta.page_table_stride, b.sel_pos, b.sel_cnt, T,
                                    meta.max_context, page_tokens, c.index_n_head, c.index_head_dim, top_k, ws,
                                    stream);
    } else if (T > 1) {
        // TP prefill/verify: each rank scores half the query tokens, then exchanges the compact top-k indices.
        if (rt.tp == nullptr)
            return make_error("Nemochonk::forward: TP={} needs ModelRuntime::tp", tp_size);
        if (meta.n_seq_tokens == 1 && T * top_k > TpComm::kLlSlotLines)
            return make_error("Nemochonk::forward: batched TP decode ({} tokens x top_k {} = {} floats) exceeds the "
                              "graph-capturable LL index exchange slot ({})",
                              T, top_k, T * top_k, TpComm::kLlSlotLines);
        const int64_t split = (T + 1) / 2;
        const int64_t lo = tp_rank == 0 ? 0 : split;
        const int64_t hi = tp_rank == 0 ? split : T;
        const int64_t own = hi - lo;
        kernels::dsa_indexer_select_range(
            b.idx_q + lo * c.index_n_head * c.index_head_dim, b.idx_weights + lo * c.index_n_head, raw_base,
            raw_stride, meta.d_cells + lo, seq_ids_arg != nullptr ? seq_ids_arg + lo : nullptr, meta.d_page_table,
            meta.page_table_stride, b.sel_pos + lo * top_k, nullptr, b.sel_cnt + lo, own, meta.max_context,
            page_tokens, c.index_n_head, c.index_head_dim, top_k, 0, meta.max_context, ws, stream);
        kernels::dsa_indexer_tp_encode_inplace(b.sel_pos, T, top_k, split, tp_rank, stream);
        rt.tp->all_reduce_f32(tp_rank, reinterpret_cast<float*>(b.sel_pos), T * top_k, stream);
        kernels::dsa_indexer_tp_decode_inplace(b.sel_pos, b.sel_cnt, T, top_k, stream);
    } else {
        // TP decode: split the live KV context evenly on-device, then merge the two local top-k lists exactly.
        if (rt.tp == nullptr)
            return make_error("Nemochonk::forward: TP={} needs ModelRuntime::tp", tp_size);
        const size_t merge_bytes = kernels::dsa_indexer_tp_merge_workspace_bytes(top_k);
        if (b.ws == nullptr || b.ws_bytes < merge_bytes)
            return make_error("Nemochonk::forward: TP indexer merge workspace ({} B) is too small for top_k {}",
                              b.ws_bytes, top_k);
        auto* merge_ws = static_cast<float*>(b.ws);
        const kernels::Workspace select_ws{static_cast<std::byte*>(b.ws) + merge_bytes, b.ws_bytes - merge_bytes};
        float* local_scores = merge_ws + size_t(2 + tp_rank) * size_t(top_k);
        kernels::dsa_indexer_select_tp_split(b.idx_q, b.idx_weights, raw_base, raw_stride, meta.d_cells, seq_ids_arg,
                                             meta.d_page_table, meta.page_table_stride, b.sel_pos, local_scores,
                                             b.sel_cnt, T, meta.max_context, page_tokens, c.index_n_head,
                                             c.index_head_dim, top_k, tp_rank, tp_size, select_ws, stream);
        kernels::dsa_indexer_tp_pack(merge_ws, b.sel_pos, top_k, tp_rank, stream);
        rt.tp->all_reduce_f32(tp_rank, merge_ws, 4 * top_k, stream);
        kernels::dsa_indexer_tp_merge(merge_ws, top_k, b.sel_pos, b.sel_cnt, stream);
    }

    if (kv.is_tiered()) {
        if (kv.is_replicated() && tp_size > 1) {
            if (rt.tp == nullptr)
                return make_error("Nemochonk::forward: replicated tiered KV with TP={} needs ModelRuntime::tp",
                                  tp_size);
            // System-fenced barrier: rank 0's host K/V writes from dsa_append_kv must be globally visible before
            // rank 1 reads the current step's tokens via tier_stage_layer or tier_resolve.
            rt.tp->barrier(tp_rank, stream);
        }
        if (tier_stage_prefill) {
            if (reset_tier_cache)
                kv.tier_reset_cache(stream);
            kv.tier_stage_layer(sparse_idx, active_pages, stream, 0, 1);
            kernels::dsa_attend_sparse(b.mqa_q, kv.tier_stage_k(0, 1), kv.tier_stage_page_stride_bytes(),
                                       kv.tier_stage_v(0, 1), kv.tier_stage_page_stride_bytes(), b.sel_pos, b.sel_cnt,
                                       seq_ids_arg, meta.d_page_table, meta.page_table_stride, b.mqa_attn, T, n_sel_max,
                                       page_tokens, c.n_head, c.n_head_kv, c.head_dim, 0.0f, ws, stream, kv_type);
        } else {
            const int64_t block_tokens = kv.geometry().block_tokens;
            const int64_t cache_tokens = int64_t(kv.tier_cache_blocks()) * block_tokens;
            const int64_t blocks_per_tok = std::max<int64_t>(1, (n_sel_max + block_tokens - 1) / block_tokens);
            const int64_t step_cap = std::max<int64_t>(
                1, std::min<int64_t>(kKvTierCachedStepMaxTokens, int64_t(kv.tier_cache_blocks()) / blocks_per_tok));
            for (int64_t t0 = 0; t0 < T; t0 += step_cap) {
                const int64_t nt = std::min(step_cap, T - t0);
                const int32_t* sub_seq = seq_ids_arg != nullptr ? seq_ids_arg + t0 : nullptr;
                int32_t* sub_sel = b.sel_pos + t0 * n_sel_max;
                kv.tier_resolve(sparse_idx, sub_sel, sub_seq, meta.d_page_table, meta.page_table_stride, sub_sel, nt,
                                n_sel_max, stream);
                kernels::dsa_attend_sparse(
                    b.mqa_q + t0 * c.mqa_q_dim(), kv.tier_k_vram(sparse_idx), 0, kv.tier_v_vram(sparse_idx), 0, sub_sel,
                    b.sel_cnt + t0, nullptr, kv.tier_zero_page(), 1, b.mqa_attn + t0 * c.mqa_q_dim(), nt, n_sel_max,
                    int(cache_tokens), c.n_head, c.n_head_kv, c.head_dim, 0.0f, ws, stream, kv_type);
            }
        }
    } else {
        kernels::dsa_attend_sparse(b.mqa_q, kv.k_base(sparse_idx), kv.k_page_stride_bytes(), kv.v_base(sparse_idx),
                                   kv.v_page_stride_bytes(), b.sel_pos, b.sel_cnt, seq_ids_arg, meta.d_page_table,
                                   meta.page_table_stride, b.mqa_attn, T, n_sel_max, page_tokens, c.n_head, c.n_head_kv,
                                   c.head_dim, 0.0f, ws, stream, kv_type);
    }
    kernels::matmul(qw.out.view(), b.mqa_attn, b.blk_out, T, ws, stream);
    return {};
}

Status Nemochonk::Impl::run_moe(const NemochonkMoeWeights& mw, int layer, const StepBuffers& b, int64_t T,
                                const float* ffn_input, const float* routed_input, const ModelRuntime& rt,
                                cudaStream_t stream, ActivationDumper* dumper, int32_t* router_ids_out,
                                float* router_weights_out, bool pre_routed) const {
    const NemochonkConfig& c = config;
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    if (rt.moe == nullptr)
        return make_error("Nemochonk::forward: MoE layer {} needs an MoeExecutor", layer);
    const auto dump_f32 = [&](const char* name, const float* ptr, std::array<int64_t, 4> ne) {
        if (dumper != nullptr)
            dumper->write_f32(std::format("{}-{}", name, layer), ptr, ne, stream);
    };
    const auto dump_i32 = [&](const char* name, const int32_t* ptr, std::array<int64_t, 4> ne) {
        if (dumper != nullptr)
            dumper->write_i32(std::format("{}-{}", name, layer), ptr, ne, stream);
    };

    // Router and latent shortcut both read the shortcut normed input; the shared expert reads the FFN input.
    if (!pre_routed) {
        kernels::matmul(mw.router.view(), routed_input, b.router_logits, T, ws, stream);
        kernels::matmul(mw.latent_down.view(), routed_input, b.moe_latent_in, T, ws, stream);
    }
    kernels::matmul(mw.shared_up.view(), ffn_input, b.ffn_tmp, T, ws, stream);
    kernels::unary_act(kernels::UnaryAct::ClampedSqrRelu, b.ffn_tmp, b.ffn_tmp, T * c.expert_ffn, stream);
    // The routed shortcut is dead now; reuse its buffer for the shared-expert output.
    kernels::matmul(mw.shared_down.view(), b.ffn_tmp, b.shortcut, T, ws, stream);

    int32_t* ids = router_ids_dst(b, router_ids_out);
    float* probs = router_weights_dst(b, router_weights_out);
    if (!pre_routed) {
        kernels::router_sigmoid_topk(b.router_logits, mw.probs_bias.f32(), ids, probs, T, c.n_expert, c.n_expert_used,
                                     0, c.router_bias_space, c.expert_scale, stream);
        dump_f32("ffn_moe_logits", b.router_logits, {c.n_expert, T, 1, 1});
        dump_i32("ffn_moe_topk", ids, {c.n_expert_used, T, 1, 1});
    }

    rt.moe->run(layer, b.moe_latent_in, ids, probs, T, b.moe_latent_out, stream);
    // Routed experts and the shared expert are partial sums on TP; reduce the narrower latent routed output
    // before the replicated fc2_latent. The shared output's reduce is fused into the caller's wide-residual write.
    AM_CHECK(reduce_full_rms_norm(rt, tp_rank, tp_size, b.moe_latent_out, mw.routed_norm.f32(), T, c.moe_latent, 1,
                                  c.rms_eps, stream));
    kernels::matmul(mw.latent_up.view(), b.moe_latent_out, b.blk_out, T, ws, stream);
    return {};
}

Status Nemochonk::Impl::run_layer(const StepBuffers& b, int il, int gdp_idx, int sparse_idx, bool reset_tier_cache,
                                  const ModelRuntime& rt, const StepMeta& meta, cudaStream_t stream,
                                  ActivationDumper* dumper, int32_t* router_ids_out, float* router_weights_out) const {
    const NemochonkConfig& c = config;
    const NemochonkLayerConfig& lc = c.layers[size_t(il)];
    const NemochonkLayerWeights& lw = weights.layers[size_t(il)];
    const int64_t T = meta.T;
    const int64_t E = c.n_embd;
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    const auto dump = [&](const char* name, const float* ptr, std::array<int64_t, 4> ne) {
        if (dumper != nullptr)
            dumper->write_f32(std::format("{}-{}", name, il), ptr, ne, stream);
    };

    kernels::wide_residual_read_norm(b.residual, lw.hc_attn_read.f32(), lw.attn_norm.f32(), c.rms_eps, b.xn, E,
                                     c.n_stream, T, stream);
    dump("attn_norm", b.xn, {E, T, 1, 1});
    // The MoE shortcut reads the pre-attention streams, before the attention update is written.
    bool pre_routed = false;
    if (lc.ffn == NemochonkFfnKind::Moe) {
        kernels::wide_residual_read_norm(b.residual, lw.hc_moe_read.f32(), lw.moe.pre_exp_norm.f32(), c.rms_eps,
                                         b.shortcut, E, c.n_stream, T, stream);
        if (b.can_overlap_moe && dumper == nullptr && rt.moe != nullptr && rt.moe->can_prepare_decode(il, T)) {
            int32_t* ids = router_ids_dst(b, router_ids_out);
            float* probs = router_weights_dst(b, router_weights_out);
            kernels::matmul(lw.moe.router.view(), b.shortcut, b.router_logits, T, ws, stream);
            kernels::matmul(lw.moe.latent_down.view(), b.shortcut, b.moe_latent_in, T, ws, stream);
            kernels::router_sigmoid_topk(b.router_logits, lw.moe.probs_bias.f32(), ids, probs, T, c.n_expert,
                                         c.n_expert_used, 0, c.router_bias_space, c.expert_scale, stream);
            rt.moe->prepare_decode(il, b.moe_latent_in, ids, probs, T, stream);
            pre_routed = true;
        }
    }

    if (lc.mixer == NemochonkMixerKind::Gdp)
        AM_CHECK(run_gdp(lw.gdp, b, rt, meta, gdp_idx, il, stream, dumper));
    else
        AM_CHECK(run_mqa(lw.mqa, b, rt, meta, sparse_idx, reset_tier_cache, stream));
    if (lc.ffn != NemochonkFfnKind::None) {
        // The mixer write is immediately followed by the FFN read of the same residual: fuse both into one launch.
        AM_CHECK(reduce_full_wide_write_read_norm(rt, tp_rank, tp_size, b.blk_out, nullptr, b.residual,
                                                  lw.hc_attn_write.f32(), hc_retention(il, true),
                                                  lw.hc_ffn_read.f32(), lw.ffn_norm.f32(), c.rms_eps, b.xn, E,
                                                  c.n_stream, T, stream));
    } else {
        AM_CHECK(reduce_full_wide_write(rt, tp_rank, tp_size, b.blk_out, nullptr, b.residual,
                                        lw.hc_attn_write.f32(), hc_retention(il, true), E, c.n_stream, T, stream));
    }
    // Dump the reduced mixer output (the fused reduce updates blk_out in place on both the LL and staged paths).
    dump(lc.mixer == NemochonkMixerKind::Gdp ? "gdp_out" : "attn_output", b.blk_out, {E, T, 1, 1});

    if (lc.ffn != NemochonkFfnKind::None) {
        if (lc.ffn == NemochonkFfnKind::Dense) {
            kernels::matmul(lw.dense_ffn.up.view(), b.xn, b.ffn_tmp, T, ws, stream);
            kernels::unary_act(kernels::UnaryAct::ClampedSqrRelu, b.ffn_tmp, b.ffn_tmp, T * c.dense_ffn, stream);
            kernels::matmul(lw.dense_ffn.down.view(), b.ffn_tmp, b.blk_out, T, ws, stream);
            AM_CHECK(reduce_full_wide_write(rt, tp_rank, tp_size, b.blk_out, nullptr, b.residual,
                                            lw.hc_ffn_write.f32(), hc_retention(il, false), E, c.n_stream, T, stream));
        } else {
            AM_CHECK(run_moe(lw.moe, il, b, T, b.xn, b.shortcut, rt, stream, dumper, router_ids_out, router_weights_out,
                             pre_routed));
            AM_CHECK(reduce_full_wide_write(rt, tp_rank, tp_size, b.shortcut, b.blk_out, b.residual,
                                            lw.hc_ffn_write.f32(), hc_retention(il, false), E, c.n_stream, T, stream));
        }
    }
    dump("l_out", b.residual, {E, c.n_stream, T, 1});
    return {};
}

Status Nemochonk::Impl::run_layer_span_mixer(const StepBuffers& b, int il, int gdp_idx, int sparse_idx,
                                             bool reset_tier_cache, const ModelRuntime& rt, const StepMeta& meta,
                                             cudaStream_t stream) const {
    const NemochonkConfig& c = config;
    const NemochonkLayerConfig& lc = c.layers[size_t(il)];
    const NemochonkLayerWeights& lw = weights.layers[size_t(il)];
    const int64_t T = meta.T;
    const int64_t E = c.n_embd;
    kernels::wide_residual_read_norm(b.residual, lw.hc_attn_read.f32(), lw.attn_norm.f32(), c.rms_eps, b.xn, E,
                                     c.n_stream, T, stream);
    if (lc.mixer == NemochonkMixerKind::Gdp)
        AM_CHECK(run_gdp(lw.gdp, b, rt, meta, gdp_idx, il, stream, nullptr));
    else
        AM_CHECK(run_mqa(lw.mqa, b, rt, meta, sparse_idx, reset_tier_cache, stream));
    // Span MoE layers always have a shared FFN phase next: fuse the mixer write with its FFN norm read into b.xn.
    AM_CHECK(reduce_full_wide_write_read_norm(rt, tp_rank, tp_size, b.blk_out, nullptr, b.residual,
                                              lw.hc_attn_write.f32(), hc_retention(il, true), lw.hc_ffn_read.f32(),
                                              lw.ffn_norm.f32(), c.rms_eps, b.xn, E, c.n_stream, T, stream));
    return {};
}

Status Nemochonk::Impl::run_layer_span_shared(const StepBuffers& b, int il, const StepMeta& meta,
                                              int64_t token_offset, cudaStream_t stream) const {
    const NemochonkConfig& c = config;
    const NemochonkLayerWeights& lw = weights.layers[size_t(il)];
    const int64_t T = meta.T;
    const int64_t E = c.n_embd;
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    if (b.head_h == nullptr)
        return make_error("Nemochonk::forward: span prefill needs the span wide buffer");
    // b.xn already holds the normed residual produced by run_layer_span_mixer's fused write+read.
    kernels::matmul(lw.moe.shared_up.view(), b.xn, b.ffn_tmp, T, ws, stream);
    kernels::unary_act(kernels::UnaryAct::ClampedSqrRelu, b.ffn_tmp, b.ffn_tmp, T * c.expert_ffn, stream);
    float* shared_out = b.head_h + token_offset * E;
    kernels::matmul(lw.moe.shared_down.view(), b.ffn_tmp, shared_out, T, ws, stream);
    return {};
}

Status Nemochonk::Impl::run_layer_span_moe(const StepBuffers& b, int il, const StepMeta& meta, int64_t token_offset,
                                           const float* latent_in, const int32_t* topk_ids, const float* topk_weights,
                                           const ModelRuntime& rt, cudaStream_t stream) const {
    const NemochonkConfig& c = config;
    const NemochonkLayerWeights& lw = weights.layers[size_t(il)];
    const int64_t T = meta.T;
    const int64_t E = c.n_embd;
    const int64_t latent = c.moe_latent;
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    if (rt.moe == nullptr)
        return make_error("Nemochonk::forward: MoE layer {} needs an MoeExecutor", il);
    rt.moe->run(il, latent_in, topk_ids, topk_weights, T, b.moe_latent_out, stream, nullptr, nullptr, 0, nullptr,
                token_offset);
    AM_CHECK(reduce_full_rms_norm(rt, tp_rank, tp_size, b.moe_latent_out, lw.moe.routed_norm.f32(), T, latent, 1,
                                  c.rms_eps, stream));
    kernels::matmul(lw.moe.latent_up.view(), b.moe_latent_out, b.blk_out, T, ws, stream);
    AM_CHECK(reduce_full_wide_write(rt, tp_rank, tp_size, b.head_h + token_offset * E, b.blk_out, b.residual,
                                    lw.hc_ffn_write.f32(), hc_retention(il, false), E, c.n_stream, T, stream));
    return {};
}

const float* Nemochonk::Impl::lm_head(const StepBuffers& b, const float* lm_in, int64_t n_out,
                                     const ModelRuntime* rt, cudaStream_t stream, const DenseWeight* weight) const {
    const DenseWeight& out = weight != nullptr ? *weight : weights.global.output;
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    if (tp_size == 1) {
        kernels::matmul(out.view(), lm_in, b.logits, n_out, ws, stream);
        return b.logits;
    }
    kernels::matmul(out.view(), lm_in, b.local_logits, n_out, ws, stream);
    rt->tp->gather_logits_f32(tp_rank, b.local_logits, n_out, local_vocab, vocab_offset, config.n_vocab, stream);
    return tp_rank == 0 ? b.logits : b.local_logits;
}

const float* Nemochonk::Impl::run_head_span(const StepBuffers& b, const StepMeta& meta, const ModelRuntime* rt,
                                            cudaStream_t stream) {
    const NemochonkConfig& c = config;
    const NemochonkWeights& w = weights;
    const int64_t E = c.n_embd;
    const int64_t T = meta.T;
    if (w.has_mtp && b.head_h != nullptr) {
        const int64_t n_parts = std::max<int64_t>(1, (T + kSpanSubchunkTokens - 1) / kSpanSubchunkTokens);
        const int64_t base = T / n_parts;
        const int64_t rem = T % n_parts;
        int64_t t0 = 0;
        for (int64_t p = 0; p < n_parts; ++p) {
            const int64_t n = base + (p < rem ? 1 : 0);
            kernels::wide_residual_read_norm(b.residual + t0 * c.n_stream * E, w.global.hc_head_read.f32(),
                                             w.global.output_norm.f32(), c.rms_eps, b.head_h + t0 * E, E, c.n_stream, n,
                                             stream);
            t0 += n;
        }
        const float* lm_in = b.head_h + (T - 1) * E;
        last_h_nextn_dev = b.head_h;
        return lm_head(b, lm_in, 1, rt, stream);
    }
    // Without MTP only the last token's logits are consumed; avoid materializing a span-wide readout.
    kernels::wide_residual_read_norm(b.residual + (T - 1) * c.n_stream * E, w.global.hc_head_read.f32(),
                                     w.global.output_norm.f32(), c.rms_eps, b.x, E, c.n_stream, 1, stream);
    last_h_nextn_dev = b.x;
    return lm_head(b, b.x, 1, rt, stream);
}

const float* Nemochonk::Impl::run_head(const StepBuffers& b, const StepMeta& meta, const ModelRuntime* rt,
                                       cudaStream_t stream, ActivationDumper* dumper) {
    const NemochonkConfig& c = config;
    const NemochonkWeights& w = weights;
    const int64_t E = c.n_embd;
    const int64_t T = meta.T;
    kernels::wide_residual_read_norm(b.residual, w.global.hc_head_read.f32(), w.global.output_norm.f32(), c.rms_eps,
                                     b.x, E, c.n_stream, T, stream);
    if (dumper != nullptr)
        dumper->write_f32("result_norm", b.x, {E, T, 1, 1}, stream);
    const float* lm_in = b.x;
    int64_t n_out = T;
    if (!meta.all_logits) {
        n_out = meta.n_seqs;
        if (meta.n_seqs == 1) {
            lm_in = b.x + (T - 1) * E;
        } else {
            for (int64_t s = 0; s < meta.n_seqs; ++s) {
                const int64_t last_t = (s + 1) * meta.n_seq_tokens - 1;
                gpu::copy_async(b.lm_in + s * E, b.x + last_t * E, size_t(E) * sizeof(float), stream);
            }
            lm_in = b.lm_in;
        }
    }
    const float* logits = lm_head(b, lm_in, n_out, rt, stream);
    if (dumper != nullptr && (tp_size == 1 || tp_rank == 0))
        dumper->write_f32("result_output", logits, {c.n_vocab, n_out, 1, 1}, stream);
    last_h_nextn_dev = b.x;
    return logits;
}

} // namespace am
