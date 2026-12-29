#include "model/hy_v4_flash/hy_v4_flash_internal.h"

namespace am {

using namespace hy_v4_flash_detail;

namespace {

kernels::BankView bank_view_3d(const DenseWeight& w, int64_t n_in, int64_t n_out, int64_t n_matrices) {
    const uint64_t rb = row_bytes(*quant_info(w.tensor->type), n_in);
    return kernels::BankView{
        .data = w.data,
        .type = w.tensor->type,
        .n_in = n_in,
        .n_out = n_out,
        .row_bytes = rb,
        .matrix_bytes = rb * uint64_t(n_out),
        .n_matrices = n_matrices,
        .offsets = nullptr,
    };
}

} // namespace

Status HyV4Flash::Impl::embed(const StepBuffers& b, const StepMeta& meta, cudaStream_t stream,
                              ActivationDumper* dumper) const {
    const HyV4FlashConfig& c = config;
    const DenseWeight& e = weights.global.token_embd;
    const uint64_t embd_rb = row_bytes(*quant_info(e.tensor->type), c.n_embd);
    kernels::get_rows(e.tensor->type, e.data, embd_rb, c.n_embd, meta.d_tokens, meta.T, b.x, stream, e.scale);
    if (!scratch.image_copies.empty()) {
        for (const StepScratch::ImageCopy& copy : scratch.image_copies) {
            if (copy.dst_row < 0 || copy.dst_row + copy.n_rows > meta.T || copy.src_row < 0)
                return make_error("HyV4Flash::forward: image copy rows [{}, {}) -> [{}, {}) outside the step",
                                  copy.src_row, copy.src_row + copy.n_rows, copy.dst_row, copy.dst_row + copy.n_rows);
            gpu::copy_async(b.x + copy.dst_row * c.n_embd, copy.embeddings + copy.src_row * c.n_embd,
                            size_t(copy.n_rows) * size_t(c.n_embd) * sizeof(float), stream);
        }
    }
    if (dumper != nullptr)
        dumper->write_f32("inp_embed", b.x, {c.n_embd, meta.T, 1, 1}, stream);
    kernels::ihc_init(b.x, b.residual, c.n_embd, c.hc_count, meta.T, stream);
    if (dumper != nullptr)
        dumper->write_f32("hc_init", b.residual, {c.n_embd, c.hc_count, meta.T, 1}, stream);
    return {};
}

void HyV4Flash::Impl::run_engram(const StepBuffers& b, int il, int engram_idx, const StepMeta& meta, float* residual,
                                 cudaStream_t stream, ActivationDumper* dumper) const {
    const HyV4FlashConfig& c = config;
    const HyV4FlashEngramWeights& ew = weights.layers[size_t(il)].engram;
    const int64_t T = meta.T;
    const int64_t E = c.n_embd;
    const int64_t hc = c.hc_count;
    const int64_t n_cols = c.engram_n_heads();
    const size_t mod_elems = size_t(T) * size_t(n_cols);
    const kernels::Workspace ws{b.ws, b.ws_bytes};

    if (engram_idx == 0 && meta.engram_wait != nullptr)
        meta.engram_wait->gpu_wait(stream, meta.engram_wait_seq);

    const void* mod_raw =
        static_cast<const std::byte*>(meta.engram_raw_src) + size_t(engram_idx) * mod_elems * scratch.engram_row_bytes;
    const float* mod_valid = meta.engram_valid_src + size_t(engram_idx) * mod_elems;

    kernels::get_rows(weights.per_layer_tok_embd->type, mod_raw, scratch.engram_row_bytes, c.ple_head_dim,
                      b.engram_iota, int64_t(mod_elems), b.engram_rows, stream, weights.per_layer_tok_embd_scale);
    gpu::copy_async(b.engram_valid, mod_valid, mod_elems * sizeof(float), stream);

    kernels::engram_norm_mask(b.engram_rows, ew.lookup_norm.f32(), b.engram_valid, b.engram_normed, n_cols,
                              c.ple_head_dim, T, kEngramEps, stream);
    kernels::matmul(ew.kv.view(), b.engram_normed, b.engram_kv, T, ws, stream);
    kernels::engram_fuse_apply(residual, b.engram_kv, ew.kv_b.f32(), ew.gate.f32(), ew.pre_gamma.f32(),
                               ew.hc_scale.f32(), b.engram_valid, hc, E, n_cols, T, kEngramEps, stream);

    if (dumper != nullptr)
        dumper->write_f32(std::format("engram_out-{}", il), residual, {E, hc, T, 1}, stream);
}

Status HyV4Flash::Impl::run_layer(const StepBuffers& b, int il, const ModelRuntime& rt, const StepMeta& meta,
                                  float* residual, bool have_pre_norm, bool want_next_norm, cudaStream_t stream,
                                  ActivationDumper* dumper, int32_t* router_ids_out, float* router_weights_out) const {
    const HyV4FlashConfig& c = config;
    const HyV4FlashLayerConfig& lc = c.layers[size_t(il)];
    const HyV4FlashLayerWeights& lw = weights.layers[size_t(il)];
    const int64_t T = meta.T;
    const int64_t E = c.n_embd;
    const int64_t hc = c.hc_count;
    const int64_t hc_dim = hc * E;
    const kernels::Workspace ws{b.ws, b.ws_bytes};

    const auto dump = [&](const char* name, const float* ptr, std::array<int64_t, 4> ne) {
        if (dumper != nullptr)
            dumper->write_f32(std::format("{}-{}", name, il), ptr, ne, stream);
    };

    // 1. Attention iHC pre-mix + attn_norm
    if (!have_pre_norm)
        kernels::rms_norm(residual, nullptr, b.xn, T, hc_dim, 1, c.rms_eps, stream);
    kernels::matmul(lw.hc_attn_fn.view(), b.xn, b.hc_mixes, T, ws, stream);
    kernels::ihc_pre_reduce(residual, b.hc_mixes, lw.hc_attn_scale.f32(), lw.hc_attn_base.f32(), b.x, b.hc_post, E, hc,
                            T, c.hc_eps, c.hc_magnitude, stream);
    kernels::rms_norm(b.x, lw.attn_norm.f32(), b.x, T, E, 1, c.rms_eps, stream);
    dump("attn_norm", b.x, {E, T, 1, 1});

    // 2. MLA attention (SWA or Sparse with pooled indexer)
    const int64_t n_head_l = lc.n_head / tp_size;
    const int64_t k_mla = c.head_dim_k;
    const int64_t v_mla = c.head_dim_v;
    const int64_t n_rot = c.n_rot;
    const int64_t n_nope = c.head_dim_qk_nope();
    const int64_t q_lora = c.q_lora_rank;
    const int64_t kv_lora = c.kv_lora_rank;
    const int64_t kv_k_dim = c.kv_head_dim_k();
    const float kq_scale = 1.0f / std::sqrt(float(k_mla));
    const float freq_base_l = lc.is_swa ? c.rope_freq_base_swa : c.rope_freq_base;
    const std::array<int32_t, 4> sections = c.use_mrope ? std::array<int32_t, 4>{c.rope_sections[0], c.rope_sections[1],
                                                                                 c.rope_sections[2], c.rope_sections[3]}
                                                        : std::array<int32_t, 4>{int32_t(n_rot / 2), 0, 0, 0};

    if (lc.has_indexer) {
        const kernels::WeightView w_x[5] = {lw.wq_a.view(), lw.wkv_a_mqa.view(), lw.wqkv_gate.view(),
                                            lw.indexer.attn_k.view(), lw.indexer.proj.view()};
        float* const y_x[5] = {b.mla_q_resid, b.mla_kv_a, b.mla_gate, b.idx_k, b.idx_weights};
        kernels::matmul_multi(w_x, y_x, 5, b.x, T, ws, stream);
    } else {
        const kernels::WeightView w_x[3] = {lw.wq_a.view(), lw.wkv_a_mqa.view(), lw.wqkv_gate.view()};
        float* const y_x[3] = {b.mla_q_resid, b.mla_kv_a, b.mla_gate};
        kernels::matmul_multi(w_x, y_x, 3, b.x, T, ws, stream);
    }
    kernels::rms_norm(b.mla_q_resid, lw.attn_q_a_norm.f32(), b.mla_q_resid, T, q_lora, 1, c.rms_eps, stream);
    dump("q_resid", b.mla_q_resid, {q_lora, T, 1, 1});

    if (lc.has_indexer) {
        const kernels::WeightView w_q[2] = {lw.wq_b.view(), lw.indexer.attn_q_b.view()};
        float* const y_q[2] = {b.mla_q_b, b.idx_q};
        kernels::matmul_multi(w_q, y_q, 2, b.mla_q_resid, T, ws, stream);
    } else {
        kernels::matmul(lw.wq_b.view(), b.mla_q_resid, b.mla_q_b, T, ws, stream);
    }
    AM_CHECK(gpu::copy_2d_async(b.mla_q_nope, size_t(n_nope) * sizeof(float), b.mla_q_b, size_t(k_mla) * sizeof(float),
                                size_t(n_nope) * sizeof(float), size_t(T * n_head_l), stream));
    AM_CHECK(gpu::copy_2d_async(b.mla_q_pe, size_t(n_rot) * sizeof(float), b.mla_q_b + n_nope,
                                size_t(k_mla) * sizeof(float), size_t(n_rot) * sizeof(float), size_t(T * n_head_l),
                                stream));

    AM_CHECK(gpu::copy_2d_async(b.mla_kv_cmpr, size_t(kv_lora) * sizeof(float), b.mla_kv_a,
                                size_t(kv_k_dim) * sizeof(float), size_t(kv_lora) * sizeof(float), size_t(T), stream));
    AM_CHECK(gpu::copy_2d_async(b.mla_k_pe, size_t(n_rot) * sizeof(float), b.mla_kv_a + kv_lora,
                                size_t(kv_k_dim) * sizeof(float), size_t(n_rot) * sizeof(float), size_t(T), stream));

    kernels::mla_rope_interleaved_mrope(b.mla_q_pe, meta.d_pos, b.mla_q_pe, T, n_head_l, n_rot, n_rot, 0,
                                        sections.data(), freq_base_l, stream);
    kernels::mla_rope_interleaved_mrope(b.mla_k_pe, meta.d_pos, b.mla_k_pe, T, 1, n_rot, n_rot, 0, sections.data(),
                                        freq_base_l, stream);

    kernels::rms_norm(b.mla_kv_cmpr, lw.attn_kv_a_norm.f32(), b.mla_kv_cmpr, T, kv_lora, 1, c.rms_eps, stream);
    dump("kv_cmpr", b.mla_kv_cmpr, {kv_lora, T, 1, 1});

    const kernels::BankView wk_b_view = bank_view_3d(lw.wk_b, n_nope, kv_lora, n_head_l);
    kernels::mla_absorb_q(wk_b_view, b.mla_q_nope, b.mla_q_pe, b.mla_q_cur, T, n_rot, stream, b.ws, b.ws_bytes,
                          lw.wk_b.scale);

    const size_t tbl = c.kv_table(il);
    const int kv_l = c.kv_layer(il);
    KvPool& kv = rt.kv[tbl];
    const int64_t page_tokens = kv.geometry().page_tokens;
    const KvType kv_type = kv.geometry().kv_type;
    const int32_t* seq_ids_arg = meta.n_seqs > 1 ? meta.d_seq_ids : nullptr;
    const int32_t* pt = meta.d_page_tables[tbl];

    if (lc.has_indexer) {
        const int64_t n_idx = c.indexer_head_size;
        const int64_t n_idx_head = c.indexer_n_head;
        const int64_t kpool = c.indexer_kpool;
        const int64_t top_k = c.indexer_top_k;

        kernels::mla_rope_interleaved_mrope(b.idx_q, meta.d_pos, b.idx_q, T, n_idx_head, n_idx, n_rot, n_idx - n_rot,
                                            sections.data(), freq_base_l, stream);

        kernels::rms_norm(b.idx_k, lw.indexer.k_norm.f32(), b.idx_k, T, n_idx, 1, c.rms_eps, stream);
        const kernels::WeightView w_kp[2] = {lw.indexer.kpool_value.view(), lw.indexer.kpool_gate.view()};
        float* const y_kp[2] = {b.idx_iv, b.idx_ig};
        kernels::matmul_multi(w_kp, y_kp, 2, b.idx_k, T, ws, stream);

        const int active_pages = kv.is_tiered() ? kv.active_page_limit() : 0;
        const bool tier_stage_prefill =
            kv.is_tiered() && T > kKvTierStageMinTokens && active_pages <= kv.tier_stage_capacity_pages(1);
        const int32_t* tier_b2s = kv.is_tiered() ? kv.tier_block_to_slot(kv_l) : nullptr;
        void* tier_k = tier_b2s != nullptr ? kv.tier_k_vram(kv_l) : nullptr;
        const kernels::KvHostSlabs host_kv =
            (kv.is_tiered() && kv.is_host_writer()) ? kv.tier_host_slabs(kv_l) : kernels::KvHostSlabs{};
        kernels::mla_append_kv(b.mla_kv_cmpr, b.mla_k_pe, b.idx_iv, b.idx_ig, meta.d_cells, seq_ids_arg, pt,
                               meta.page_table_stride, kv.k_base(kv_l), kv.k_page_stride_bytes(),
                               kv.side_raw_base(kv_l), kv.side_raw_page_stride(), T, page_tokens, n_idx, kv_type,
                               stream, tier_b2s, tier_k, kv.geometry().block_tokens, host_kv);

        kernels::mla_pool_keys(kv.side_raw_base(kv_l), kv.side_raw_page_stride(), lw.indexer.comp_norm.f32(), c.rms_eps,
                               n_rot, freq_base_l, meta.d_cells, meta.mrope ? meta.d_pool_pos : nullptr, T,
                               sections.data(), seq_ids_arg, pt, meta.page_table_stride, kv.side_pool_base(kv_l),
                               kv.side_pool_page_stride(), T, page_tokens, n_idx, kpool, lw.indexer.kpool_ape.f32(),
                               stream);

        // b.idx_weights was computed with the attn_norm multi-matmul; mla_indexer_select scales internally.
        if (tp_size > 1 && meta.max_context > top_k && meta.max_context > (int64_t(1) << 24))
            return make_error("HyV4Flash::forward: TP indexer exchange encodes cell indices in fp32 exactly only up to "
                              "context {} (got {})",
                              int64_t(1) << 24, meta.max_context);
        if (tp_size <= 1 || meta.max_context <= top_k) {
            kernels::mla_indexer_select(b.idx_q, b.idx_weights, kv.side_pool_base(kv_l), kv.side_pool_page_stride(),
                                        meta.d_cells, seq_ids_arg, pt, meta.page_table_stride, b.mla_sel_pos,
                                        b.mla_sel_cnt, T, meta.max_context, page_tokens, n_idx_head, n_idx, kpool,
                                        top_k, c.indexer_kpool_select_tail, ws, stream);
        } else if (T > 1) {
            if ((meta.n_seq_tokens == 1 || rt.verify_scratch != nullptr) && T * top_k > rt.tp->ll_slot_lines())
                return make_error("HyV4Flash::forward: batched TP decode/verify ({} tokens x top_k {} = {} floats) "
                                  "exceeds the graph-capturable LL index exchange slot ({})",
                                  T, top_k, T * top_k, rt.tp->ll_slot_lines());
            const int64_t split = (T + 1) / 2;
            const int64_t lo = tp_rank == 0 ? 0 : split;
            const int64_t hi = tp_rank == 0 ? split : T;
            const int64_t own = hi - lo;
            kernels::mla_indexer_select(
                b.idx_q + lo * n_idx_head * n_idx, b.idx_weights + lo * n_idx_head, kv.side_pool_base(kv_l),
                kv.side_pool_page_stride(), meta.d_cells + lo, seq_ids_arg != nullptr ? seq_ids_arg + lo : nullptr, pt,
                meta.page_table_stride, b.mla_sel_pos + lo * top_k, b.mla_sel_cnt + lo, own, meta.max_context,
                page_tokens, n_idx_head, n_idx, kpool, top_k, c.indexer_kpool_select_tail, ws, stream);
            kernels::mla_indexer_tp_encode_inplace(b.mla_sel_pos, T, top_k, split, tp_rank, stream);
            rt.tp->all_reduce_f32(tp_rank, reinterpret_cast<float*>(b.mla_sel_pos), T * top_k, stream);
            kernels::mla_indexer_tp_decode_inplace(b.mla_sel_pos, b.mla_sel_cnt, T, top_k, stream);
        } else {
            const int64_t n_pool_slots = top_k / kpool;
            const size_t merge_bytes = kernels::mla_indexer_tp_merge_workspace_bytes(top_k, kpool);
            if (b.ws == nullptr || b.ws_bytes < merge_bytes)
                return make_error("HyV4Flash::forward: TP indexer merge workspace ({} B) is too small for top_k {} / "
                                  "kpool {}",
                                  b.ws_bytes, top_k, kpool);
            auto* merge_ws = static_cast<float*>(b.ws);
            const kernels::Workspace select_ws{static_cast<std::byte*>(b.ws) + merge_bytes, b.ws_bytes - merge_bytes};
            float* local_scores = merge_ws + size_t(2 + tp_rank) * size_t(n_pool_slots);
            kernels::mla_indexer_select_tp_split(b.idx_q, b.idx_weights, kv.side_pool_base(kv_l),
                                                 kv.side_pool_page_stride(), meta.d_cells, seq_ids_arg, pt,
                                                 meta.page_table_stride, b.mla_sel_pos, local_scores, b.mla_sel_cnt, T,
                                                 meta.max_context, page_tokens, n_idx_head, n_idx, kpool, top_k,
                                                 c.indexer_kpool_select_tail, tp_rank, tp_size, select_ws, stream);
            kernels::mla_indexer_tp_pack(merge_ws, b.mla_sel_pos, top_k, kpool, tp_rank, stream);
            rt.tp->all_reduce_f32(tp_rank, merge_ws, 4 * n_pool_slots, stream);
            kernels::mla_indexer_tp_merge(merge_ws, top_k, kpool, c.indexer_kpool_select_tail, meta.d_cells,
                                          b.mla_sel_pos, b.mla_sel_cnt, stream);
        }

        if (dfly_tap.enabled && !dfly_tap.slots_by_layer[size_t(il)].empty()) {
            const int64_t tap_stride = int64_t(dfly_tap.max_rows) * top_k;
            const bool copy_all = T <= dfly_tap.max_rows;
            const int32_t* src = copy_all ? b.mla_sel_pos : b.mla_sel_pos + (T - 1) * top_k;
            const size_t n_bytes = size_t(copy_all ? T : 1) * size_t(top_k) * sizeof(int32_t);
            for (int slot : dfly_tap.slots_by_layer[size_t(il)])
                gpu::copy_async(dfly_tap.topk + int64_t(slot) * tap_stride, src, n_bytes, stream);
        }

        if (kv.is_tiered()) {
            if (kv.is_replicated() && tp_size > 1) {
                // System-fenced barrier: rank 0's host K writes from mla_append_kv must be globally visible before
                // rank 1 reads the current step's tokens via tier_stage_layer or tier_resolve.
                rt.tp->barrier(tp_rank, stream);
            }
            if (tier_stage_prefill) {
                kv.tier_stage_layer(kv_l, active_pages, stream, 0, 1);
                kernels::mla_attend_sparse(b.mla_q_cur, kv.tier_stage_k(0, 1), kv.tier_stage_page_stride_bytes(),
                                           lw.attn_sinks.f32(), b.mla_sel_pos, b.mla_sel_cnt, seq_ids_arg, pt,
                                           meta.page_table_stride, b.mla_attn_latent, T, top_k, page_tokens, n_head_l,
                                           kq_scale, kv_type, ws, stream);
            } else {
                const int64_t block_tokens = kv.geometry().block_tokens;
                const int64_t blocks_per_tok = std::max<int64_t>(1, (top_k + block_tokens - 1) / block_tokens);
                const int64_t step_cap = std::max<int64_t>(
                    1, std::min<int64_t>(kKvTierCachedStepMaxTokens, int64_t(kv.tier_cache_blocks()) / blocks_per_tok));
                for (int64_t t0 = 0; t0 < T; t0 += step_cap) {
                    const int64_t nt = std::min(step_cap, T - t0);
                    const int32_t* sub_seq = seq_ids_arg != nullptr ? seq_ids_arg + t0 : nullptr;
                    int32_t* sub_sel = b.mla_sel_pos + t0 * top_k;
                    kv.tier_resolve(kv_l, sub_sel, sub_seq, pt, meta.page_table_stride, sub_sel, nt, top_k, stream);
                    kernels::mla_attend_sparse(b.mla_q_cur + t0 * n_head_l * kv_k_dim, kv.tier_k_vram(kv_l), 0,
                                               lw.attn_sinks.f32(), sub_sel, b.mla_sel_cnt + t0, nullptr, nullptr, 0,
                                               b.mla_attn_latent + t0 * n_head_l * kv_lora, nt, top_k, 0, n_head_l,
                                               kq_scale, kv_type, ws, stream);
                }
            }
        } else {
            kernels::mla_attend_sparse(b.mla_q_cur, kv.k_base(kv_l), kv.k_page_stride_bytes(), lw.attn_sinks.f32(),
                                       b.mla_sel_pos, b.mla_sel_cnt, seq_ids_arg, pt, meta.page_table_stride,
                                       b.mla_attn_latent, T, top_k, page_tokens, n_head_l, kq_scale, kv_type, ws,
                                       stream);
        }
    } else {
        kernels::mla_append_kv(b.mla_kv_cmpr, b.mla_k_pe, nullptr, nullptr, meta.d_cells, seq_ids_arg, pt,
                               meta.page_table_stride, kv.k_base(kv_l), kv.k_page_stride_bytes(), nullptr, 0, T,
                               page_tokens, 0, kv_type, stream);

        kernels::mla_attend_swa(b.mla_q_cur, kv.k_base(kv_l), kv.k_page_stride_bytes(), lw.attn_sinks.f32(),
                                meta.d_cells, seq_ids_arg, pt, meta.page_table_stride, b.mla_attn_latent, T,
                                meta.max_context, c.window, page_tokens, n_head_l, kq_scale, kv_type, ws, stream);
    }

    const kernels::BankView wv_b_view = bank_view_3d(lw.wv_b, kv_lora, v_mla, n_head_l);
    if (dumper != nullptr) {
        kernels::mla_expand_v(wv_b_view, b.mla_attn_latent, nullptr, b.mla_attn_gated, T, stream, b.ws, b.ws_bytes,
                              lw.wv_b.scale);
        dump("attn_kqv", b.mla_attn_gated, {n_head_l * v_mla, T, 1, 1});
        kernels::sigmoid_mul(b.mla_attn_gated, b.mla_gate, b.mla_attn_gated, T * n_head_l * v_mla, stream);
    } else {
        kernels::mla_expand_v(wv_b_view, b.mla_attn_latent, b.mla_gate, b.mla_attn_gated, T, stream, b.ws, b.ws_bytes,
                              lw.wv_b.scale);
    }
    dump("attn_gated", b.mla_attn_gated, {n_head_l * v_mla, T, 1, 1});

    kernels::matmul(lw.wo.view(), b.mla_attn_gated, b.blk_out, T, ws, stream);
    if (tp_size > 1)
        rt.tp->all_reduce_f32_rms_norm(tp_rank, b.blk_out, lw.attn_post_norm.f32(), T, E, 1, c.rms_eps, stream);
    else
        kernels::rms_norm(b.blk_out, lw.attn_post_norm.f32(), b.blk_out, T, E, 1, c.rms_eps, stream);
    dump("attn_out", b.blk_out, {E, T, 1, 1});

    // 3. Attention iHC post-add (fuses flat RMSNorm for hc_ffn_fn into b.xn)
    kernels::ihc_post_add(residual, b.blk_out, b.hc_post, b.xn, c.rms_eps, E, hc, T, stream);

    // 4. FFN iHC pre-mix + ffn_norm
    kernels::matmul(lw.hc_ffn_fn.view(), b.xn, b.hc_mixes, T, ws, stream);
    kernels::ihc_pre_reduce(residual, b.hc_mixes, lw.hc_ffn_scale.f32(), lw.hc_ffn_base.f32(), b.x, b.hc_post, E, hc, T,
                            c.hc_eps, c.hc_magnitude, stream);
    kernels::rms_norm(b.x, lw.ffn_norm.f32(), b.x, T, E, 1, c.rms_eps, stream);

    // 5. FFN (Dense leading layer vs LatentMoE)
    if (il < c.n_layer_dense_lead) {
        const int64_t local_ff = lc.n_ff / tp_size;
        const kernels::WeightView w_gu[2] = {lw.dense_ffn.gate.view(), lw.dense_ffn.up.view()};
        float* const y_gu[2] = {b.ffn_gate, b.ffn_up};
        kernels::matmul_multi(w_gu, y_gu, 2, b.x, T, ws, stream);
        kernels::glu(kernels::GluAct::Silu, b.ffn_gate, b.ffn_up, b.ffn_act, T, local_ff, stream, /*clamp=*/0.0f);
        kernels::matmul(lw.dense_ffn.down.view(), b.ffn_act, b.blk_out, T, ws, stream);
    } else {
        const HyV4FlashMoeWeights& mw = lw.moe;
        const float* routed_in = b.x;
        float* routed_out = b.blk_out;
        if (c.n_expert_latent > 0) {
            const kernels::WeightView w_r[2] = {mw.gate_inp.view(), mw.routed_down.view()};
            float* const y_r[2] = {b.router_logits, b.moe_latent_in};
            kernels::matmul_multi(w_r, y_r, 2, b.x, T, ws, stream);
            routed_in = b.moe_latent_in;
            routed_out = b.moe_latent_out;
        } else {
            kernels::matmul(mw.gate_inp.view(), b.x, b.router_logits, T, ws, stream);
        }
        int32_t* ids = router_ids_out != nullptr ? router_ids_out : b.topk_ids;
        float* probs = router_weights_out != nullptr ? router_weights_out : b.topk_weights;
        kernels::router_sigmoid_topk(b.router_logits, mw.exp_probs_b.f32(), ids, probs, T, c.n_expert, c.n_expert_used,
                                     0, kernels::RouterBiasSpace::Score, c.expert_weights_scale, stream);
        // Launch cache classification, CPU miss dispatch, and async fetch before the independent shared expert so the
        // shared expert overlaps with CPU/PCIe work on decode steps.
        if (c.n_expert_shared > 0) {
            if (dumper == nullptr && rt.moe->can_prepare_decode(il, T))
                rt.moe->prepare_decode(il, routed_in, ids, probs, T, stream);
            const int64_t local_sh = (int64_t(lc.n_ff_exp) * int64_t(c.n_expert_shared)) / tp_size;
            const kernels::WeightView w_sh[2] = {mw.gate_shexp.view(), mw.up_shexp.view()};
            float* const y_sh[2] = {b.ffn_gate, b.ffn_up};
            kernels::matmul_multi(w_sh, y_sh, 2, b.x, T, ws, stream);
            kernels::glu(kernels::GluAct::Silu, b.ffn_gate, b.ffn_up, b.ffn_act, T, local_sh, stream, /*clamp=*/0.0f);
            kernels::matmul(mw.down_shexp.view(), b.ffn_act, b.sh_out, T, ws, stream);
        }
        rt.moe->run(il, routed_in, ids, probs, T, routed_out, stream);
        dump("ffn_moe_out", routed_out, {c.expert_latent_dim(), T, 1, 1});
        if (c.n_expert_latent > 0)
            kernels::matmul(mw.routed_up.view(), b.moe_latent_out, b.blk_out, T, ws, stream);
        if (c.n_expert_shared > 0)
            kernels::add_inplace(b.blk_out, b.sh_out, T * E, stream);
    }

    // 6. Post-FFN norm + FFN iHC post-add (fuses flat RMSNorm for next layer/head unless next layer has Engram)
    if (tp_size > 1)
        rt.tp->all_reduce_f32_rms_norm(tp_rank, b.blk_out, lw.ffn_post_norm.f32(), T, E, 1, c.rms_eps, stream);
    else
        kernels::rms_norm(b.blk_out, lw.ffn_post_norm.f32(), b.blk_out, T, E, 1, c.rms_eps, stream);
    dump("ffn_out", b.blk_out, {E, T, 1, 1});
    kernels::ihc_post_add(residual, b.blk_out, b.hc_post, want_next_norm ? b.xn : nullptr, c.rms_eps, E, hc, T, stream);
    dump("l_out", residual, {E, hc, T, 1});
    return {};
}

const float* HyV4Flash::Impl::run_head(const StepBuffers& b, const StepMeta& meta, const float* residual,
                                       bool have_pre_norm, const ModelRuntime* rt, cudaStream_t stream,
                                       ActivationDumper* dumper) const {
    const HyV4FlashConfig& c = config;
    const HyV4FlashGlobalWeights& gw = weights.global;
    const int64_t T = meta.T;
    const int64_t E = c.n_embd;
    const int64_t hc = c.hc_count;
    const int64_t hc_dim = hc * E;
    const kernels::Workspace ws{b.ws, b.ws_bytes};

    if (!have_pre_norm)
        kernels::rms_norm(residual, nullptr, b.xn, T, hc_dim, 1, c.rms_eps, stream);
    kernels::matmul(gw.hc_head_fn.view(), b.xn, b.hc_mixes, T, ws, stream);
    kernels::ihc_head_reduce(residual, b.hc_mixes, hc_head_scale_host, gw.hc_head_base.f32(), c.hc_eps, b.x, E, hc, T,
                             stream);
    if (dumper != nullptr)
        dumper->write_f32("hc_head", b.x, {E, T, 1, 1}, stream);

    kernels::rms_norm(b.x, gw.output_norm.f32(), b.x, T, E, 1, c.rms_eps, stream);
    if (dumper != nullptr)
        dumper->write_f32("result_norm", b.x, {E, T, 1, 1}, stream);
    if (dfly_tap.enabled) {
        const bool copy_all = T <= dfly_tap.max_rows;
        const float* src = copy_all ? b.x : b.x + (T - 1) * E;
        const size_t n_bytes = size_t(copy_all ? T : 1) * size_t(E) * sizeof(float);
        gpu::copy_async(dfly_tap.hidden, src, n_bytes, stream);
    }

    const float* lm_in = b.x;
    int64_t n_out = T;
    if (!meta.all_logits) {
        n_out = meta.n_seqs;
        if (meta.n_seqs == 1) {
            lm_in = b.x + (T - 1) * E;
        } else if (meta.n_seq_tokens > 1) {
            for (int64_t s = 0; s < meta.n_seqs; ++s) {
                const int64_t last_t = (s + 1) * meta.n_seq_tokens - 1;
                gpu::copy_async(b.lm_in + s * E, b.x + last_t * E, size_t(E) * sizeof(float), stream);
            }
            lm_in = b.lm_in;
        }
    }

    const float* logits = b.logits;
    if (tp_size == 1) {
        kernels::matmul(gw.output.view(), lm_in, b.logits, n_out, ws, stream);
    } else {
        kernels::matmul(gw.output.view(), lm_in, b.local_logits, n_out, ws, stream);
        rt->tp->gather_logits_f32(tp_rank, b.local_logits, n_out, local_vocab, vocab_offset, c.n_vocab, stream);
        logits = tp_rank == 0 ? b.logits : b.local_logits;
    }
    if (dumper != nullptr && (tp_size == 1 || tp_rank == 0))
        dumper->write_f32("result_output", logits, {c.n_vocab, n_out, 1, 1}, stream);
    return logits;
}

} // namespace am
