#include "kernels/comm.h"
#include "model/qwen4/qwen4_internal.h"

namespace am {

using namespace qwen4_detail;

void Qwen4::Impl::capture_tap(const float* attn_in, int tap, int64_t n_tokens, int64_t n_keep, int64_t dest_row,
                               cudaStream_t stream) {
    if (!tap_buf || n_keep <= 0)
        return;
    const int64_t dim = int64_t(tap_dim());
    if (tap < 0 || tap >= int(tap_layers.size()) || dest_row < 0 || dest_row + n_keep > tap_window ||
        n_keep > n_tokens)
        fatal("dflash taps: tap {} rows [{}, {}) of {} do not fit the {} retained", tap, dest_row, dest_row + n_keep,
              n_tokens, tap_window);
    auto* base = static_cast<float*>(tap_buf->data());
    kernels::dflash_tap_mean(attn_in, base + dest_row * dim + int64_t(tap) * config.n_embd, n_tokens, n_keep,
                             /*n_streams=*/1, config.n_embd, stream, dim);
}

void Qwen4::Impl::run_ple(const StepBuffers& b, int il, int ple_idx, const ModelRuntime& rt, const StepMeta& meta,
                          float* residual, cudaStream_t stream, ActivationDumper* dumper) {
    const Qwen4Config& c = config;
    const PleWeights& pw = weights.layers[size_t(il)].ple;
    const int64_t T = meta.T;
    const int64_t hc = c.hc_count;
    const int64_t hc_dim = hc * c.n_embd;
    const int n_heads = c.ple_n_heads();

    if (ple_idx == 0 && meta.ple_wait != nullptr)
        meta.ple_wait->gpu_wait(stream, meta.ple_wait_seq);
    kernels::get_rows(weights.global.ple_table->type, meta.ple_src, scratch.ple_row_bytes, c.ple_head_dim, b.ple_iota,
                      T * n_heads, b.ple_embd, stream, weights.global.ple_scale);
    if (dumper != nullptr)
        dumper->write_f32("ple_embd", b.ple_embd, {int64_t(n_heads) * c.ple_head_dim, T, 1, 1}, stream);

    const kernels::Workspace ws{b.ws, b.ws_bytes};
    kernels::matmul(pw.key.view(), b.ple_embd, b.ple_key, T, ws, stream);
    kernels::matmul(pw.value.view(), b.ple_embd, b.ple_val, T, ws, stream);
    kernels::rms_norm(b.ple_key, pw.norm_key.f32(), b.ple_key, T * hc, c.n_embd, hc, c.rms_eps, stream);
    kernels::rms_norm(residual, pw.norm_query.f32(), b.ple_qry, T * hc, c.n_embd, hc, c.rms_eps, stream);
    kernels::ple_gate(b.ple_key, b.ple_qry, b.ple_val, b.ple_gated, nullptr, T, hc, c.n_embd, stream);
    kernels::rms_norm(b.ple_gated, pw.norm_conv.f32(), b.ple_conv_in, T * hc, c.n_embd, hc, c.rms_eps, stream);
    float* conv_snap = meta.snapshot_slot < 0
                           ? nullptr
                           : rt.states->region_base(Qwen4Config::kRegionPleConv, ple_idx) +
                                 meta.snapshot_slot * rt.states->region_slot_stride(Qwen4Config::kRegionPleConv);
    float* stash_ple = rt.verify_scratch != nullptr
                           ? rt.verify_scratch->region_base(Qwen4Config::kRegionPleConv, ple_idx)
                           : nullptr;
    const int64_t stash_stride = rt.verify_scratch != nullptr ? rt.verify_scratch->entry_stride() : 0;
    const int64_t stash_w = rt.verify_scratch != nullptr ? rt.verify_scratch->max_width() : 0;
    kernels::ple_conv_silu(b.ple_conv_in, static_cast<const uint16_t*>(pw.conv1d.data), pw.conv1d.tensor->type,
                           rt.states->region_base(Qwen4Config::kRegionPleConv, ple_idx),
                           rt.states->region_slot_stride(Qwen4Config::kRegionPleConv), meta.d_slot_ids, nullptr,
                           b.ple_gated, residual, stash_ple, stash_stride, stash_w, meta.snapshot_tokens, conv_snap, 0,
                           meta.n_seqs, meta.n_seq_tokens, hc_dim, c.ple_conv_kernel, c.ple_ngram, stream);
}

void Qwen4::Impl::run_layer(const StepBuffers& b, int il, const LayerConfig& lc, const LayerWeights& lw, int gdn_idx,
                            int qsa_idx, const ModelRuntime& rt, const StepMeta& meta, float* residual,
                            bool have_pre_norm, const float* next_norm_gamma, cudaStream_t stream,
                            ActivationDumper* dumper, int32_t* router_ids_out, float* router_weights_out,
                            int tier_stage_slot, int tier_stage_slots) {
    const Qwen4Config& c = config;
    const int64_t T = meta.T;
    const int64_t hc = c.hc_count;
    const int64_t hc_rank = c.hc_rank;
    const int64_t hc_dim = hc * c.n_embd;
    const int64_t q_dim = c.n_head * c.head_dim;
    const float inv_hc = 1.0f / float(hc);
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    // The producers below write their activation's q8_1 copy in the same launch when the step's consumers all take
    // the mmvq path (decode/verify widths); the first consumer then skips its own quantize. Prefill keeps the
    // separate quantize (the buffers only hold the fused row cap).
    const bool q8_1_fused = b.q8_1_rows > 0 && T <= b.q8_1_rows;
    // The producer's own row width, not the copy's capacity: the consumers request their weight's n_in.
    const auto q8_1_out = [&](const StepBuffers::Q8_1Copy& copy, int64_t n_in) {
        return q8_1_fused ? kernels::Q8_1Out{copy.data, n_in} : kernels::Q8_1Out{};
    };
    const auto make_q8_1 = [&](const float* x, const StepBuffers::Q8_1Copy& copy, int64_t n_in) {
        kernels::Q8_1Activations qx(x, copy.data, copy.bytes);
        if (q8_1_fused)
            qx.set_filled_mmvq({copy.data, n_in}, T);
        return qx;
    };
    const auto mm = [&](const kernels::WeightView& w, const float* x, float* y, int64_t n) {
        kernels::matmul(w, x, y, n, ws, stream);
    };
    // b.x is one producer feeding several Q8_0 matmuls on the same path; the first fills the shared q8_1 copy and
    // the rest read it (kernels/matmul.cu). A new `qx` starts a new producer's copy.
    const auto mm_x = [&](kernels::Q8_1Activations& qx, const kernels::WeightView& w, float* y) {
        kernels::matmul(w, qx, y, T, ws, stream);
    };

    const auto run_hc_down_inject = [&](const HcWeights& hc_w, kernels::Q8_1Activations& xq, const float*& inject_ptr,
                                        int64_t& inject_stride) {
        if (hc_w.fused()) {
            mm_x(xq, hc_w.down_inject.view(), b.hc_down_inj);
            kernels::hc_down_silu(b.hc_down_inj, hc_rank + hc, b.hc_lo, hc_rank, inv_hc, T, stream,
                                  q8_1_out(b.q8_1_tmp, hc_rank));
            inject_ptr = b.hc_down_inj + hc_rank;
            inject_stride = hc_rank + hc;
        } else {
            float* inject_buf = b.hc_down_inj + T * hc_rank;
            kernels::matmul_pair(hc_w.down.view(), hc_w.inject.view(), xq, b.hc_down_inj, inject_buf, T, ws, stream);
            kernels::hc_down_silu(b.hc_down_inj, hc_rank, b.hc_lo, hc_rank, inv_hc, T, stream,
                                  q8_1_out(b.q8_1_tmp, hc_rank));
            inject_ptr = inject_buf;
            inject_stride = hc;
        }
    };

    // 1. Attention HC mix
    if (!have_pre_norm)
        kernels::rms_norm(residual, lw.hc_attn.norm.f32(), b.xn, T * hc, c.n_embd, hc, c.rms_eps, stream,
                          q8_1_out(b.q8_1_xn, hc_dim));
    kernels::Q8_1Activations xq_xn = make_q8_1(b.xn, b.q8_1_xn, hc_dim);
    const float* attn_inject = nullptr;
    int64_t attn_inject_stride = 0;
    run_hc_down_inject(lw.hc_attn, xq_xn, attn_inject, attn_inject_stride);
    kernels::Q8_1Activations xq_lo = make_q8_1(b.hc_lo, b.q8_1_tmp, hc_rank);
    mm_x(xq_lo, lw.hc_attn.up.view(), b.hc_gate);
    kernels::hc_pre_gated(b.xn, b.hc_gate, b.x, c.n_embd, hc, T, stream, q8_1_out(b.q8_1_x, c.n_embd));
    kernels::Q8_1Activations xq_x = make_q8_1(b.x, b.q8_1_x, c.n_embd);
    if (pending_tap.tap >= 0) {
        const PendingTap t = std::exchange(pending_tap, PendingTap{});
        capture_tap(b.x, t.tap, T, t.n_keep, t.dest_row, stream);
        if (dumper != nullptr)
            dumper->write_f32(std::format("attn_mix-{}", il), b.x, {c.n_embd, T, 1, 1}, stream);
    }

    // 2. Token mixer (GDN or QSA)
    const uint16_t* mixer_peer = nullptr;
    if (lc.mixer == MixerKind::Gdn) {
        const GdnWeights& gw = lw.gdn;
        const int64_t key_dim = int64_t(c.ssm_n_k_head) * c.ssm_state;
        const int64_t value_dim = c.ssm_inner;
        const int64_t conv_dim = 2 * key_dim + value_dim;
        const int64_t qkvz_stride = conv_dim + value_dim;

        const bool fused_qkv = gw.qkv_gate.tensor != nullptr;
        const bool fused_ba = gw.beta_alpha.tensor != nullptr;
        float* qkv_ptr = b.gdn_qkvz;
        float* z_ptr = fused_qkv ? b.gdn_qkvz + conv_dim : b.gdn_qkvz + T * conv_dim;
        const int64_t qkv_stride = fused_qkv ? qkvz_stride : conv_dim;
        const int64_t z_stride = fused_qkv ? qkvz_stride : value_dim;
        float* beta_ptr = b.gdn_ba;
        float* alpha_ptr = fused_ba ? b.gdn_ba + c.ssm_n_v_head : b.gdn_ba + T * c.ssm_n_v_head;
        const int64_t ba_stride = fused_ba ? 2 * c.ssm_n_v_head : c.ssm_n_v_head;

        if (fused_qkv && fused_ba) {
            kernels::matmul_pair(gw.qkv_gate.view(), gw.beta_alpha.view(), xq_x, b.gdn_qkvz, b.gdn_ba, T, ws, stream);
        } else {
            if (fused_qkv)
                mm_x(xq_x, gw.qkv_gate.view(), b.gdn_qkvz);
            else
                kernels::matmul_pair(gw.qkv.view(), gw.gate.view(), xq_x, qkv_ptr, z_ptr, T, ws, stream);
            if (fused_ba)
                mm_x(xq_x, gw.beta_alpha.view(), b.gdn_ba);
            else
                kernels::matmul_pair(gw.beta.view(), gw.alpha.view(), xq_x, beta_ptr, alpha_ptr, T, ws, stream);
        }
        kernels::gdn_gates(beta_ptr, alpha_ptr, ba_stride, gw.dt_bias.f32(), gw.a.f32(), b.gdn_beta, b.gdn_g, T,
                           c.ssm_n_v_head, stream);
        float* conv_snap = meta.snapshot_slot < 0
                               ? nullptr
                               : rt.states->region_base(Qwen4Config::kRegionGdnConv, gdn_idx) +
                                     meta.snapshot_slot * rt.states->region_slot_stride(Qwen4Config::kRegionGdnConv);
        float* stash_conv = rt.verify_scratch != nullptr
                                ? rt.verify_scratch->region_base(Qwen4Config::kRegionGdnConv, gdn_idx)
                                : nullptr;
        const int64_t stash_stride = rt.verify_scratch != nullptr ? rt.verify_scratch->entry_stride() : 0;
        const int64_t stash_w = rt.verify_scratch != nullptr ? rt.verify_scratch->max_width() : 0;
        kernels::gdn_conv_silu(qkv_ptr, qkv_stride, gw.conv1d.f32(),
                               rt.states->region_base(Qwen4Config::kRegionGdnConv, gdn_idx),
                               rt.states->region_slot_stride(Qwen4Config::kRegionGdnConv), meta.d_slot_ids, b.gdn_conv,
                               stash_conv, stash_stride, stash_w, meta.snapshot_tokens, conv_snap, 0, meta.n_seqs,
                               meta.n_seq_tokens, conv_dim, c.ssm_conv_kernel, stream);

        // q/k L2 norm directly from strided [Q | K | V] per token; both in one launch (one block per row each).
        const float eps_l2 = c.rms_eps / float(c.ssm_state);
        const float scale_l2 = 1.0f / std::sqrt(float(c.ssm_state));
        kernels::RmsNormEpilogue qk_ep{};
        qk_ep.scale = scale_l2;
        qk_ep.group_rows = c.ssm_n_k_head;
        qk_ep.x_group_stride = conv_dim;
        kernels::rms_norm_pair(b.gdn_conv, b.gdn_conv + key_dim, nullptr, b.gdn_q, b.gdn_k, T * c.ssm_n_k_head,
                               c.ssm_state, 0, eps_l2, qk_ep, stream);

        const float* v_ptr = b.gdn_conv + 2 * key_dim;
        // gdn_recurrent has no snapshot hook, so a step that must write a snapshot runs the prefill kernel even when
        // shorter than 64 tokens.
        if (rt.verify_scratch == nullptr && (meta.n_seq_tokens >= kGdnPrefillTokens || meta.snapshot_slot >= 0)) {
            float* state_snap = meta.snapshot_slot < 0
                                    ? nullptr
                                    : rt.states->region_base(Qwen4Config::kRegionGdnState, gdn_idx) +
                                          meta.snapshot_slot *
                                              rt.states->region_slot_stride(Qwen4Config::kRegionGdnState);
            kernels::gdn_prefill_recurrent(b.gdn_q, 0, b.gdn_k, 0, v_ptr, conv_dim, b.gdn_g, b.gdn_beta,
                                           rt.states->region_base(Qwen4Config::kRegionGdnState, gdn_idx),
                                           rt.states->region_slot_stride(Qwen4Config::kRegionGdnState), meta.d_slot_ids,
                                           b.gdn_out, meta.snapshot_tokens, state_snap, 0, meta.n_seqs,
                                           meta.n_seq_tokens, c.ssm_n_v_head, c.ssm_n_k_head, c.ssm_state, stream, ws);
        } else {
            float* stash_state = rt.verify_scratch != nullptr
                                     ? rt.verify_scratch->region_base(Qwen4Config::kRegionGdnState, gdn_idx)
                                     : nullptr;
            kernels::gdn_recurrent(b.gdn_q, 0, b.gdn_k, 0, v_ptr, conv_dim, b.gdn_g, b.gdn_beta,
                                   rt.states->region_base(Qwen4Config::kRegionGdnState, gdn_idx),
                                   rt.states->region_slot_stride(Qwen4Config::kRegionGdnState), meta.d_slot_ids,
                                   b.gdn_out, stash_state, stash_stride, stash_w, meta.n_seqs, meta.n_seq_tokens,
                                   c.ssm_n_v_head, c.ssm_n_k_head, c.ssm_state, stream);
        }

        // Gated RMS norm reading Z directly from strided [QKV | Z] (fused) or contiguous Z (unfused)
        kernels::RmsNormEpilogue z_ep{};
        z_ep.gate = z_ptr;
        z_ep.group_rows = c.ssm_n_v_head;
        z_ep.x_group_stride = value_dim;
        z_ep.gate_group_stride = z_stride;
        kernels::rms_norm(b.gdn_out, gw.norm.f32(), b.gdn_normed, T * c.ssm_n_v_head, c.ssm_state, 1, c.rms_eps, z_ep,
                          stream, q8_1_out(b.q8_1_tmp, c.ssm_inner));
        kernels::Q8_1Activations xq_normed = make_q8_1(b.gdn_normed, b.q8_1_tmp, c.ssm_inner);
        mm_x(xq_normed, gw.out.view(), b.blk_out);
        const uint16_t* mix_peer =
            rt.tp != nullptr ? rt.tp->reduce_f32(tp_rank, b.blk_out, T * c.n_embd, stream) : nullptr;
        if (dumper != nullptr && mix_peer != nullptr) {
            // Dump the reduced mixer output, not this rank's partial: add the peer partial here and pass none on.
            kernels::comm_add_f16_inplace(b.blk_out, mix_peer, T * c.n_embd, stream);
            mix_peer = nullptr;
        }
        if (dumper != nullptr)
            dumper->write_f32(std::format("linear_attn_out-{}", il), b.blk_out, {c.n_embd, T, 1, 1}, stream);
        mixer_peer = mix_peer;
    } else {
        const QsaWeights& qw = lw.qsa;
        KvPool& kv = rt.kv[0]; // Qwen4's one page table
        const int64_t page_tokens = kv.geometry().page_tokens;
        const int64_t n_sel_max = int64_t(c.index_top_k) + c.index_compress_ratio - 1;
        const int32_t* seq_ids_arg = meta.n_seqs > 1 ? meta.d_seq_ids : nullptr;

        mm_x(xq_x, qw.q.view(), b.qsa_qg);
        kernels::matmul_pair(qw.k.view(), qw.v.view(), xq_x, b.qsa_k, b.qsa_v, T, ws, stream);
        mm(qw.index_q.view(), b.x, b.qsa_idx_q, T);
        mm(qw.index_k.view(), b.x, b.qsa_idx_k_raw, T);

        // Staged 4-tuples rotate with IMROPE; text (one position per token) keeps rope_neox's exact path.
        const auto rope = [&](float* x, int64_t n_heads, int64_t head_dim) {
            if (meta.mrope)
                kernels::rope_mrope(x, meta.d_pos[0], x, T, n_heads, head_dim, c.rope_dims, c.rope_sections.data(),
                                    c.rope_base, stream, c.rope_yarn);
            else
                kernels::rope_neox(x, meta.d_pos[0], x, T, n_heads, head_dim, c.rope_dims, c.rope_base, stream,
                                   nullptr, c.rope_yarn);
        };

        // Q norm (strided across interleaved [q | gate] per head) + RoPE
        kernels::RmsNormEpilogue q_ep{};
        q_ep.x_stride = 2 * c.head_dim;
        kernels::rms_norm(b.qsa_qg, qw.q_norm.f32(), b.qsa_q, T * c.n_head, c.head_dim, 1, c.rms_eps, q_ep, stream);
        rope(b.qsa_q, c.n_head, c.head_dim);

        // K norm + RoPE
        kernels::rms_norm(b.qsa_k, qw.k_norm.f32(), b.qsa_k, T * c.n_head_kv, c.head_dim, 1, c.rms_eps, stream);
        rope(b.qsa_k, c.n_head_kv, c.head_dim);

        // Indexer Q norm + RoPE
        kernels::rms_norm(b.qsa_idx_q, qw.index_q_norm.f32(), b.qsa_idx_q, T * c.index_n_head, c.index_head_dim, 1,
                          c.rms_eps, stream);
        rope(b.qsa_idx_q, c.index_n_head, c.index_head_dim);

        // Append KV + raw indexer keys, pool newly completed blocks, select top-k blocks, attend sparsely
        const KvType kv_type = kv.geometry().kv_type;
        const int active_pages = kv.is_tiered() ? kv.active_page_limit() : 0;
        const bool tier_stage_prefill = kv.is_tiered() && T > kKvTierStageMinTokens &&
                                        active_pages <= kv.tier_stage_capacity_pages(tier_stage_slots);
        const int32_t* tier_b2s = kv.is_tiered() ? kv.tier_block_to_slot(qsa_idx) : nullptr;
        void* tier_k = tier_b2s != nullptr ? kv.tier_k_vram(qsa_idx) : nullptr;
        void* tier_v = tier_b2s != nullptr ? kv.tier_v_vram(qsa_idx) : nullptr;
        const kernels::KvHostSlabs host_kv =
            (kv.is_tiered() && kv.is_host_writer()) ? kv.tier_host_slabs(qsa_idx) : kernels::KvHostSlabs{};
        kernels::qsa_append_kv(b.qsa_k, b.qsa_v, b.qsa_idx_k_raw, meta.d_cells, seq_ids_arg, meta.d_page_table,
                               meta.page_table_stride, kv.k_base(qsa_idx), kv.k_page_stride_bytes(),
                               kv.v_base(qsa_idx), kv.v_page_stride_bytes(), kv.side_raw_base(qsa_idx),
                               kv.side_raw_page_stride(), T, page_tokens, c.n_head_kv, c.head_dim, c.index_head_dim,
                               stream, tier_b2s, tier_k, tier_v, c.index_compress_ratio, kv_type, host_kv);
        kernels::qsa_pool_keys(kv.side_raw_base(qsa_idx), kv.side_raw_page_stride(), qw.index_k_norm.f32(),
                               c.rms_eps, c.rope_dims, c.rope_base, meta.d_cells, seq_ids_arg, meta.d_page_table,
                               meta.page_table_stride, kv.side_pool_base(qsa_idx), kv.side_pool_page_stride(), T,
                               page_tokens, c.index_head_dim, c.index_compress_ratio,
                               meta.mrope ? meta.d_pool_pos[0] : nullptr, meta.mrope ? T : 0,
                               meta.mrope ? c.rope_sections.data() : nullptr, stream, c.rope_yarn);
        kernels::qsa_indexer_select(b.qsa_idx_q, kv.side_pool_base(qsa_idx), kv.side_pool_page_stride(),
                                    meta.d_cells, seq_ids_arg, meta.d_page_table, meta.page_table_stride,
                                    b.qsa_sel_pos, b.qsa_sel_cnt, T, meta.max_context, page_tokens, c.index_n_head,
                                    c.index_head_dim, c.index_compress_ratio, c.index_top_k, ws, stream);
        if (kv.is_tiered()) {
            if (tier_stage_prefill) {
                kv.tier_stage_layer(qsa_idx, active_pages, stream, tier_stage_slot, tier_stage_slots);
                kernels::qsa_attend_sparse(b.qsa_q, 0, 0, kv.tier_stage_k(tier_stage_slot, tier_stage_slots),
                                           kv.tier_stage_page_stride_bytes(),
                                           kv.tier_stage_v(tier_stage_slot, tier_stage_slots),
                                           kv.tier_stage_page_stride_bytes(), b.qsa_sel_pos, b.qsa_sel_cnt,
                                           seq_ids_arg, meta.d_page_table, meta.page_table_stride, b.qsa_attn_out, T,
                                           n_sel_max, page_tokens, c.n_head, c.n_head_kv, c.head_dim, 0.0f, ws, stream,
                                           kernels::AttendPath::auto_select, kv_type);
            } else {
                const int64_t cache_tokens = int64_t(kv.tier_cache_blocks()) * c.index_compress_ratio;
                const int64_t blocks_per_tok =
                    std::max<int64_t>(1, (n_sel_max + c.index_compress_ratio - 1) / c.index_compress_ratio);
                const int64_t step_cap = std::max<int64_t>(
                    1, std::min<int64_t>(kKvTierCachedStepMaxTokens,
                                         int64_t(kv.tier_cache_blocks()) / blocks_per_tok));
                for (int64_t t0 = 0; t0 < T; t0 += step_cap) {
                    const int64_t nt = std::min(step_cap, T - t0);
                    const int32_t* sub_seq = seq_ids_arg != nullptr ? seq_ids_arg + t0 : nullptr;
                    int32_t* sub_sel = b.qsa_sel_pos + t0 * n_sel_max;
                    kv.tier_resolve(qsa_idx, sub_sel, sub_seq, meta.d_page_table, meta.page_table_stride, sub_sel,
                                        nt, n_sel_max, stream);
                    kernels::qsa_attend_sparse(b.qsa_q + t0 * q_dim, 0, 0, kv.tier_k_vram(qsa_idx), 0,
                                               kv.tier_v_vram(qsa_idx), 0, sub_sel, b.qsa_sel_cnt + t0, nullptr,
                                               kv.tier_zero_page(), 1, b.qsa_attn_out + t0 * q_dim, nt, n_sel_max,
                                               cache_tokens, c.n_head, c.n_head_kv, c.head_dim, 0.0f, ws, stream,
                                               kernels::AttendPath::auto_select, kv_type);
                }
            }
        } else {
            kernels::qsa_attend_sparse(b.qsa_q, 0, 0, kv.k_base(qsa_idx), kv.k_page_stride_bytes(),
                                       kv.v_base(qsa_idx), kv.v_page_stride_bytes(), b.qsa_sel_pos,
                                       b.qsa_sel_cnt, seq_ids_arg, meta.d_page_table, meta.page_table_stride,
                                       b.qsa_attn_out, T, n_sel_max, page_tokens, c.n_head, c.n_head_kv, c.head_dim,
                                       0.0f, ws, stream, kernels::AttendPath::auto_select, kv_type);
        }

        // Output gate (strided gate from [q | gate] per head) + output projection
        kernels::sigmoid_mul(b.qsa_attn_out, b.qsa_qg + c.head_dim, b.qsa_attn_out, T * c.n_head, c.head_dim,
                             2 * c.head_dim, stream, q8_1_out(b.q8_1_tmp, q_dim));
        kernels::Q8_1Activations xq_out = make_q8_1(b.qsa_attn_out, b.q8_1_tmp, q_dim);
        mm_x(xq_out, qw.out.view(), b.blk_out);
        mixer_peer = rt.tp != nullptr ? rt.tp->reduce_f32(tp_rank, b.blk_out, T * c.n_embd, stream) : nullptr;
        if (dumper != nullptr && mixer_peer != nullptr) {
            kernels::comm_add_f16_inplace(b.blk_out, mixer_peer, T * c.n_embd, stream);
            mixer_peer = nullptr;
        }
        if (dumper != nullptr)
            dumper->write_f32(std::format("attn_output-{}", il), b.blk_out, {c.n_embd, T, 1, 1}, stream);
    }

    // 3. Attention HC combine + FFN HC norm
    kernels::hc_post_rms_norm(residual, b.blk_out, attn_inject, attn_inject_stride, inv_hc, lw.hc_ffn.norm.f32(),
                              c.rms_eps, b.xn, c.n_embd, hc, T, stream, mixer_peer, q8_1_out(b.q8_1_xn, hc_dim));
    if (dumper != nullptr)
        dumper->write_f32(std::format("hc_combine-{}", il), residual, {c.n_embd, hc, T, 1}, stream);

    // 4. FFN HC mix
    kernels::Q8_1Activations xq_xn2 = make_q8_1(b.xn, b.q8_1_xn, hc_dim);
    const float* ffn_inject = nullptr;
    int64_t ffn_inject_stride = 0;
    run_hc_down_inject(lw.hc_ffn, xq_xn2, ffn_inject, ffn_inject_stride);
    kernels::Q8_1Activations xq_lo2 = make_q8_1(b.hc_lo, b.q8_1_tmp, hc_rank);
    mm_x(xq_lo2, lw.hc_ffn.up.view(), b.hc_gate);
    kernels::hc_pre_gated(b.xn, b.hc_gate, b.x, c.n_embd, hc, T, stream, q8_1_out(b.q8_1_x, c.n_embd));
    kernels::Q8_1Activations xq_x2 = make_q8_1(b.x, b.q8_1_x, c.n_embd);

    // 5. FFN: MoE (257-row router + shared scale, shared expert, routed experts + combine) or Dense SwiGLU
    if (lc.ffn == FfnKind::Moe) {
        const FfnWeights& fw = lw.ffn;
        mm(fw.router_and_shared_scale(), b.x, b.router_all, T);
        int32_t* ids_dst = router_ids_out != nullptr ? router_ids_out : b.topk_ids;
        float* w_dst = router_weights_out != nullptr ? router_weights_out : b.topk_weights;
        kernels::router_topk(b.router_all, ids_dst, w_dst, T, c.n_expert, c.n_expert_used, c.n_expert + 1, stream);
        if (dumper != nullptr)
            dumper->write_i32(std::format("ffn_moe_topk-{}", il), ids_dst, {c.n_expert_used, T, 1, 1}, stream);

        kernels::matmul_pair(fw.shared_gate.view(), fw.shared_up.view(), xq_x2, b.sh_gate, b.sh_up, T, ws, stream);
        kernels::glu(kernels::GluAct::Silu, b.sh_gate, b.sh_up, b.sh_act, T, c.shared_ffn, stream, 0.0f,
                     q8_1_out(b.q8_1_tmp, c.shared_ffn));
        kernels::Q8_1Activations xq_act = make_q8_1(b.sh_act, b.q8_1_tmp, c.shared_ffn);
        mm_x(xq_act, fw.shared_down.view(), b.sh_out);

        rt.moe->run(il, b.x, ids_dst, w_dst, T, b.blk_out, stream, b.sh_out, b.router_all + c.n_expert,
                    c.n_expert + 1, &xq_x2);
    } else {
        const DenseFfnWeights& dfw = lw.dense_ffn;
        kernels::matmul_pair(dfw.gate.view(), dfw.up.view(), xq_x2, b.sh_gate, b.sh_up, T, ws, stream);
        kernels::glu(kernels::GluAct::Silu, b.sh_gate, b.sh_up, b.sh_act, T, c.dense_ffn, stream, 0.0f,
                     q8_1_out(b.q8_1_tmp, c.dense_ffn));
        kernels::Q8_1Activations xq_act = make_q8_1(b.sh_act, b.q8_1_tmp, c.dense_ffn);
        mm_x(xq_act, dfw.down.view(), b.blk_out);
    }
    const uint16_t* ffn_peer = rt.tp != nullptr ? rt.tp->reduce_f32(tp_rank, b.blk_out, T * c.n_embd, stream) : nullptr;
    if (dumper != nullptr && ffn_peer != nullptr) {
        kernels::comm_add_f16_inplace(b.blk_out, ffn_peer, T * c.n_embd, stream);
        ffn_peer = nullptr;
    }
    if (dumper != nullptr)
        dumper->write_f32(std::format("ffn_out-{}", il), b.blk_out, {c.n_embd, T, 1, 1}, stream);

    // 6. FFN HC combine (fused with next norm unless followed by PLE or running in isolation)
    if (next_norm_gamma != nullptr) {
        kernels::hc_post_rms_norm(residual, b.blk_out, ffn_inject, ffn_inject_stride, inv_hc, next_norm_gamma,
                                  c.rms_eps, b.xn, c.n_embd, hc, T, stream, ffn_peer, q8_1_out(b.q8_1_xn, hc_dim));
    } else {
        kernels::hc_post(residual, b.blk_out, ffn_inject, ffn_inject_stride, inv_hc, c.n_embd, hc, T, stream,
                         ffn_peer);
    }
    if (dumper != nullptr)
        dumper->write_f32(std::format("l_last-{}", il), residual, {c.n_embd, hc, T, 1}, stream);
}

const float* Qwen4::Impl::run_head(const StepBuffers& b, const StepMeta& meta, const float* residual,
                                   bool have_pre_norm, const DenseWeight& hc_norm, const DenseWeight& hc_down,
                                   const DenseWeight& hc_up, const ModelRuntime* rt, cudaStream_t stream,
                                   ActivationDumper* dumper) {
    const Qwen4Config& c = config;
    const GlobalWeights& gw = weights.global;
    const int64_t T = meta.T;
    const int64_t hc = c.hc_count;
    const int64_t hc_rank = c.hc_rank;
    const int64_t hc_dim = hc * c.n_embd;
    const float inv_hc = 1.0f / float(hc);
    const kernels::Workspace ws{b.ws, b.ws_bytes};
    const bool q8_1_fused = b.q8_1_rows > 0 && T <= b.q8_1_rows;
    // The producer's own row width, not the copy's capacity: the consumers request their weight's n_in.
    const auto q8_1_out = [&](const StepBuffers::Q8_1Copy& copy, int64_t n_in) {
        return q8_1_fused ? kernels::Q8_1Out{copy.data, n_in} : kernels::Q8_1Out{};
    };
    const auto make_q8_1 = [&](const float* x, const StepBuffers::Q8_1Copy& copy, int64_t n_in) {
        kernels::Q8_1Activations qx(x, copy.data, copy.bytes);
        if (q8_1_fused)
            qx.set_filled_mmvq({copy.data, n_in}, T);
        return qx;
    };

    if (!have_pre_norm)
        kernels::rms_norm(residual, hc_norm.f32(), b.xn, T * hc, c.n_embd, hc, c.rms_eps, stream,
                          q8_1_out(b.q8_1_xn, hc_dim));
    kernels::Q8_1Activations xq_xn = make_q8_1(b.xn, b.q8_1_xn, hc_dim);
    kernels::matmul(hc_down.view(), xq_xn, b.hc_lo, T, ws, stream);
    kernels::hc_down_silu(b.hc_lo, c.hc_rank, b.hc_lo, c.hc_rank, inv_hc, T, stream, q8_1_out(b.q8_1_tmp, hc_rank));
    kernels::Q8_1Activations xq_lo = make_q8_1(b.hc_lo, b.q8_1_tmp, hc_rank);
    kernels::matmul(hc_up.view(), xq_lo, b.hc_gate, T, ws, stream);
    kernels::hc_pre_gated(b.xn, b.hc_gate, b.x, c.n_embd, hc, T, stream, q8_1_out(b.q8_1_x, c.n_embd));
    kernels::Q8_1Activations xq_x = make_q8_1(b.x, b.q8_1_x, c.n_embd);
    if (dumper != nullptr)
        dumper->write_f32("result_norm", b.x, {c.n_embd, T, 1, 1}, stream);

    const float* lm_in = b.x;
    if (!meta.all_logits) {
        if (meta.n_seqs == 1) {
            lm_in = b.x + (T - 1) * c.n_embd;
        } else if (meta.n_seq_tokens > 1) {
            for (int64_t s_idx = 0; s_idx < meta.n_seqs; ++s_idx) {
                const int64_t last_t = (s_idx + 1) * meta.n_seq_tokens - 1;
                gpu::copy_async(b.lm_in + s_idx * c.n_embd, b.x + last_t * c.n_embd, size_t(c.n_embd) * sizeof(float),
                                stream);
            }
            lm_in = b.lm_in;
        }
    }
    if (rt != nullptr && rt->tp != nullptr) {
        if (lm_in == b.x)
            kernels::matmul(gw.output.view(), xq_x, b.local_logits, meta.n_out, ws, stream);
        else
            kernels::matmul(gw.output.view(), lm_in, b.local_logits, meta.n_out, ws, stream);
        rt->tp->gather_logits_f32(tp_rank, b.local_logits, meta.n_out, local_vocab, vocab_offset, c.n_vocab, stream);
        if (dumper != nullptr && tp_rank == 0)
            dumper->write_f32("result_output", b.logits, {c.n_vocab, meta.n_out, 1, 1}, stream);
        return tp_rank == 0 ? b.logits : b.local_logits;
    }
    if (lm_in == b.x)
        kernels::matmul(gw.output.view(), xq_x, b.logits, meta.n_out, ws, stream);
    else
        kernels::matmul(gw.output.view(), lm_in, b.logits, meta.n_out, ws, stream);
    if (dumper != nullptr)
        dumper->write_f32("result_output", b.logits, {c.n_vocab, meta.n_out, 1, 1}, stream);
    return b.logits;
}

// Two token chunks of one prefill step, one layer apart, on two streams. A's layer l runs first, then B's layer l-1
// waits for A's layer l-1's state (GDN, KV) and runs while A's layer l (including its all-reduce) is on the wire.
// Every buffer is per chunk, so only the layer state, the KV pages and the MoE executor are shared; the executor
// serialises its calls and takes the routed path (no streaming double buffer) for this step.

} // namespace am
