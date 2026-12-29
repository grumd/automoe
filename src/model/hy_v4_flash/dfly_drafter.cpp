#include "model/hy_v4_flash/dfly_drafter.h"

#include "base/log.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "kernels/activations.h"
#include "kernels/arch/dfly.h"
#include "kernels/arch/mla.h"
#include "kernels/kernels.h"
#include "kernels/norm.h"
#include "kernels/sampler.h"
#include "model/carver.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>
#include <utility>

namespace am {

namespace {

constexpr size_t kAlign = 256;

size_t align_up(size_t n, size_t a) {
    return ((n + a - 1) / a) * a;
}

double mib(uint64_t bytes) {
    return double(bytes) / double(1ull << 20);
}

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

Result<std::unique_ptr<DflyDrafter>> DflyDrafter::create(const GgufModel& gguf, const DraftConfig& cfg,
                                                         std::span<HyV4Flash* const> ranks,
                                                         std::span<const int> devices) {
    if (ranks.empty() || ranks.size() != devices.size())
        return make_error("dfly: invalid ranks ({}) / devices ({})", ranks.size(), devices.size());
    const int tp_size = int(ranks.size());
    const HyV4FlashConfig& tc = ranks[0]->config();

    AM_TRY(DflyConfig dc, DflyConfig::from_gguf(gguf, tc));
    AM_CHECK(validate_dfly_tp_config(dc, tc, tp_size));

    std::vector<DflyWeights> weights;
    weights.reserve(size_t(tp_size));
    for (int r = 0; r < tp_size; ++r) {
        AM_TRY(DflyWeights w, DflyWeights::load(gguf, dc, tc, devices[size_t(r)], r, tp_size));
        weights.push_back(std::move(w));
        AM_CHECK(ranks[size_t(r)]->enable_dfly_taps(dc.target_index_layers));
    }

    log_info("dfly: {} layers, block {} (mask {}), ff {}, fusion {}, lc {}, conf {}; p_min {:.2f}, k {}", dc.n_layer,
             dc.block_size, dc.mask_token_id, dc.n_ff, dc.fuse012 ? "fuse012" : "slot0", dc.lc_enabled ? "on" : "off",
             dc.conf_enabled ? "on" : "off", cfg.p_min, cfg.n_max);

    std::vector<HyV4Flash*> rank_vec(ranks.begin(), ranks.end());
    std::vector<int> dev_vec(devices.begin(), devices.end());
    return std::unique_ptr<DflyDrafter>(
        new DflyDrafter(std::move(dc), std::move(weights), std::move(rank_vec), std::move(dev_vec), cfg));
}

DflyDrafter::DflyDrafter(DflyConfig dc, std::vector<DflyWeights> weights, std::vector<HyV4Flash*> ranks,
                         std::vector<int> devices, const DraftConfig& cfg)
    : dc_(std::move(dc)), weights_(std::move(weights)), ranks_(std::move(ranks)), devices_(std::move(devices)),
      tp_size_(int(ranks_.size())), n_max_(cfg.n_max), p_min_(cfg.p_min) {}

int DflyDrafter::max_drafts() const {
    return std::min(n_max_, dc_.max_block_drafts());
}

std::string DflyDrafter::config_text() const {
    return std::format("k={}, p_min={:.2f}", max_drafts(), p_min_);
}

DraftRequirements DflyDrafter::requirements() const {
    return {.max_drafts = max_drafts(), .verify = VerifyMode::Chain, .min_logit_rows = 0, .peer_broadcast_bytes = 0};
}

size_t DflyDrafter::compute_rank_ws(int r, int max_local_head, int out_stride) const {
    const DflyWeights& w = weights_[size_t(r)];
    const int64_t W = dc_.block_size;
    size_t ws = 0;
    const auto consider = [&](const DenseWeight& dw, int64_t n_tok) {
        if (dw.tensor == nullptr)
            return;
        ws = std::max(ws, kernels::matmul_workspace_bytes(dw.tensor->type, dw.view().n_in, n_tok));
    };

    consider(w.fusion.eh_proj, 1);
    for (int l = 0; l < dc_.n_layer; ++l) {
        const DflyLayerWeights& lw = w.layers[size_t(l)];
        consider(lw.wq_a, W);
        consider(lw.wq_b, W);
        consider(lw.wkv_a_mqa, W);
        consider(lw.attn_gate, W);
        consider(lw.attn_output, W);
        consider(lw.ffn_gate, W);
        consider(lw.ffn_up, W);
        consider(lw.ffn_down, W);
    }
    consider(ranks_[size_t(r)]->weights().global.output, max_drafts());
    if (dc_.lc_enabled) {
        consider(w.lc.gate_proj, 1);
        consider(w.lc.up_proj, 1);
        consider(w.lc.down_proj, 1);
        consider(w.lc.out_proj, 1);
    }
    for (int64_t t = 1; t <= W; ++t)
        ws = std::max(ws, kernels::mla_attend_sparse_workspace_bytes(t, max_local_head, out_stride));
    return align_up(std::max(ws, kAlign), kAlign);
}

Result<size_t> DflyDrafter::reserve_fixed(const DraftCapacity& cap) {
    const HyV4FlashConfig& tc = ranks_[0]->config();
    const int64_t page_tokens = ranks_[0]->spec().page_tokens;
    max_seqs_ = std::max(1, cap.max_seqs);
    max_pages_ = std::max<int64_t>(4096, (tc.n_ctx_train + page_tokens - 1) / page_tokens + 64);

    int max_local_head = 0;
    for (int l = 0; l < dc_.n_layer; ++l)
        max_local_head = std::max(max_local_head, dc_.n_head_of(tc, l) / tp_size_);

    const size_t W = size_t(dc_.block_size);
    const size_t E = size_t(tc.n_embd);
    const size_t mh = size_t(max_local_head);
    const size_t kv_k_dim = size_t(tc.kv_head_dim_k());
    const size_t out_stride = size_t(dc_.target_index_top_k + dc_.block_size);
    const size_t local_ff = size_t(dc_.n_ff / tp_size_);
    const size_t local_lc_inter = dc_.lc_enabled ? size_t(dc_.lc_intermediate / tp_size_) : 0;
    const size_t n_drafts = size_t(max_drafts());

    scratch_.clear();
    scratch_.resize(size_t(tp_size_));
    seq_ready_.assign(size_t(max_seqs_), false);

    size_t rank0_bytes = 0;
    for (int r = 0; r < tp_size_; ++r) {
        gpu::set_device(devices_[size_t(r)]);
        const size_t local_vocab = size_t(ranks_[size_t(r)]->local_vocab());
        const size_t ws_bytes = compute_rank_ws(r, max_local_head, int(out_stride));

        auto carve = [&](std::byte* dev_base, std::byte* host_base, RankScratch& rs) -> std::pair<size_t, size_t> {
            Carver cd(dev_base);
            rs.seq_hidden = cd.take<float>(size_t(max_seqs_) * E);
            rs.seq_topk = cd.take<int32_t>(size_t(max_seqs_) * size_t(dc_.n_layer) * size_t(tc.indexer_top_k));

            rs.blocks = cd.take<float>(W * E);
            rs.x = cd.take<float>(W * E);
            rs.blk_out = cd.take<float>(W * E);
            rs.fused_in = cd.take<float>(2 * E);
            rs.fused_out = cd.take<float>(E);

            rs.mla_q_resid = cd.take<float>(W * size_t(tc.q_lora_rank));
            rs.mla_q_b = cd.take<float>(W * mh * size_t(tc.head_dim_k));
            rs.mla_q_nope = cd.take<float>(W * mh * size_t(tc.head_dim_qk_nope()));
            rs.mla_q_pe = cd.take<float>(W * mh * size_t(tc.n_rot));
            rs.mla_kv_a = cd.take<float>(W * kv_k_dim);
            rs.mla_kv_cmpr = cd.take<float>(W * size_t(tc.kv_lora_rank));
            rs.mla_k_pe = cd.take<float>(W * size_t(tc.n_rot));
            rs.mla_q_cur = cd.take<float>(W * mh * kv_k_dim);
            rs.mla_attn_latent = cd.take<float>(W * mh * size_t(tc.kv_lora_rank));
            rs.mla_gate = cd.take<float>(W * mh * size_t(tc.head_dim_v));
            rs.mla_attn_gated = cd.take<float>(W * mh * size_t(tc.head_dim_v));
            rs.sparse_pos = cd.take<int32_t>(W * out_stride);

            rs.ffn_gate = cd.take<float>(W * local_ff);
            rs.ffn_up = cd.take<float>(W * local_ff);
            rs.ffn_act = cd.take<float>(W * local_ff);

            rs.base_logits = cd.take<float>(n_drafts * local_vocab);
            rs.prev_embed = cd.take<float>(E);
            if (dc_.lc_enabled) {
                rs.lc_gate = cd.take<float>(local_lc_inter);
                rs.lc_up = cd.take<float>(local_lc_inter);
                rs.lc_act = cd.take<float>(local_lc_inter);
                rs.lc_low = cd.take<float>(size_t(dc_.lc_rank));
                rs.lc_delta = cd.take<float>(local_vocab);
            }
            if (dc_.conf_enabled)
                rs.conf_prob = cd.take<float>(1);

            rs.d_block_ids = cd.take<int32_t>(W);
            rs.d_cells = cd.take<int32_t>(W);
            rs.d_pos = cd.take<int32_t>(4 * W);
            rs.d_page_table = cd.take<int32_t>(size_t(max_pages_));
            rs.d_prev_tok = cd.take<int32_t>(1);
            rs.d_next_tok = cd.take<int32_t>(1);
            rs.ws = cd.take_bytes(ws_bytes);
            rs.ws_bytes = ws_bytes;

            Carver ch(host_base);
            rs.h_block_ids = ch.take<int32_t>(W);
            rs.h_cells = ch.take<int32_t>(W);
            rs.h_pos = ch.take<int32_t>(4 * W);
            rs.h_page_table = ch.take<int32_t>(size_t(max_pages_));
            rs.h_prev_tok = ch.take<int32_t>(n_drafts);
            rs.h_next_tok = ch.take<int32_t>(1);
            rs.h_conf_prob = ch.take<float>(1);

            if (cd.failed() || ch.failed())
                return {SIZE_MAX, SIZE_MAX};
            return {cd.used(), ch.used()};
        };

        RankScratch& rs = scratch_[size_t(r)];
        const auto [dev_bytes, host_bytes] = carve(nullptr, nullptr, rs);
        if (dev_bytes == SIZE_MAX || host_bytes == SIZE_MAX)
            return make_error("dfly: scratch buffer sizing overflowed size_t");

        AM_TRY(gpu::DeviceBuffer dev, gpu::DeviceBuffer::create(devices_[size_t(r)], dev_bytes));
        AM_TRY(gpu::PinnedBuffer host, gpu::PinnedBuffer::create(host_bytes));
        carve(static_cast<std::byte*>(dev.data()), static_cast<std::byte*>(host.host()), rs);
        rs.dev.emplace(std::move(dev));
        rs.host.emplace(std::move(host));
        if (r == 0)
            rank0_bytes = dev_bytes;
    }

    log_info("dfly: fixed {:.1f} MiB scratch+state per GPU (for up to {} sequences), {:.1f} MiB weights",
             mib(rank0_bytes), max_seqs_, mib(weights_[0].total_bytes()));
    return rank0_bytes;
}

Status DflyDrafter::bind(const BoundTarget& target) {
    if (scratch_.empty())
        return make_error("dfly: bind() called before reserve_fixed()");
    if (int(target.streams.size()) != tp_size_)
        return make_error("dfly: got {} streams for {} TP ranks", target.streams.size(), tp_size_);
    if (tp_size_ > 1 && target.tp == nullptr)
        return make_error("dfly: TP={} requires a TpComm", tp_size_);
    streams_.assign(target.streams.begin(), target.streams.end());
    tp_ = target.tp;
    return {};
}

Status DflyDrafter::on_admit(int seq, int64_t cached_cells) {
    (void)cached_cells;
    if (seq < 0 || seq >= max_seqs_)
        return make_error("dfly: on_admit seq {} out of range [0, {})", seq, max_seqs_);
    seq_ready_[size_t(seq)] = false;
    return {};
}

void DflyDrafter::on_finish(int seq) {
    if (seq >= 0 && seq < max_seqs_)
        seq_ready_[size_t(seq)] = false;
}

Status DflyDrafter::on_target_step(const TargetStep& step) {
    if (step.kind == TargetStep::Kind::Verify)
        return {};
    if (step.seq < 0 || step.seq >= max_seqs_)
        return make_error("dfly: on_target_step seq {} out of range [0, {})", step.seq, max_seqs_);

    const HyV4FlashConfig& tc = ranks_[0]->config();
    const int64_t E = tc.n_embd;
    const int64_t top_k = tc.indexer_top_k;

    for (int r = 0; r < tp_size_; ++r) {
        const DflyTapView tap = ranks_[size_t(r)]->dfly_taps();
        if (tap.hidden == nullptr || tap.topk == nullptr || tap.max_rows <= 0)
            return make_error("dfly: target taps on rank {} are not initialized", r);

        int tap_row = 0;
        switch (step.kind) {
        case TargetStep::Kind::Prefill:
            tap_row = step.n_tokens <= tap.max_rows ? step.n_tokens - 1 : 0;
            break;
        case TargetStep::Kind::Decode:
            tap_row = step.row;
            break;
        case TargetStep::Kind::Accepted:
            tap_row = step.row * step.n_tokens + (step.n_accepted - 1);
            break;
        case TargetStep::Kind::Verify:
            return {};
        }
        if (tap_row < 0 || tap_row >= tap.max_rows)
            return make_error("dfly: tap row {} out of range [0, {})", tap_row, tap.max_rows);

        gpu::set_device(devices_[size_t(r)]);
        cudaStream_t stream = streams_[size_t(r)]->get();
        RankScratch& rs = scratch_[size_t(r)];

        gpu::copy_async(rs.seq_hidden + int64_t(step.seq) * E, tap.hidden + int64_t(tap_row) * E,
                        size_t(E) * sizeof(float), stream);

        const int64_t tap_layer_stride = int64_t(tap.max_rows) * top_k;
        int32_t* dst_seq_topk = rs.seq_topk + int64_t(step.seq) * int64_t(dc_.n_layer) * top_k;
        for (int l = 0; l < dc_.n_layer; ++l) {
            const int32_t* src = tap.topk + int64_t(l) * tap_layer_stride + int64_t(tap_row) * top_k;
            gpu::copy_async(dst_seq_topk + int64_t(l) * top_k, src, size_t(top_k) * sizeof(int32_t), stream);
        }
    }

    seq_ready_[size_t(step.seq)] = true;
    return {};
}

Status DflyDrafter::run_layer(int r, int l, int seq, int64_t n_done, int width, int out_stride,
                              int64_t page_table_stride, const ModelRuntime& rt, cudaStream_t stream) {
    const HyV4FlashConfig& tc = ranks_[size_t(r)]->config();
    const DflyLayerWeights& lw = weights_[size_t(r)].layers[size_t(l)];
    RankScratch& rs = scratch_[size_t(r)];
    const kernels::Workspace ws{rs.ws, rs.ws_bytes};

    const int64_t E = tc.n_embd;
    const int64_t n_head_l = dc_.n_head_of(tc, l) / tp_size_;
    const int64_t k_mla = tc.head_dim_k;
    const int64_t v_mla = tc.head_dim_v;
    const int64_t n_rot = tc.n_rot;
    const int64_t n_nope = tc.head_dim_qk_nope();
    const int64_t q_lora = tc.q_lora_rank;
    const int64_t kv_lora = tc.kv_lora_rank;
    const int64_t kv_k_dim = tc.kv_head_dim_k();
    const int64_t local_ff = dc_.n_ff / tp_size_;
    const float kq_scale = 1.0f / std::sqrt(float(k_mla));
    const std::array<int32_t, 4> sections =
        tc.use_mrope
            ? std::array<int32_t, 4>{tc.rope_sections[0], tc.rope_sections[1], tc.rope_sections[2], tc.rope_sections[3]}
            : std::array<int32_t, 4>{int32_t(n_rot / 2), 0, 0, 0};

    // 1. Pre-attention norm
    kernels::rms_norm(rs.blocks, lw.attn_norm.f32(), rs.x, width, E, 1, dc_.rms_eps, stream);

    // 2. MLA Q and KV projections
    kernels::matmul(lw.wq_a.view(), rs.x, rs.mla_q_resid, width, ws, stream);
    kernels::rms_norm(rs.mla_q_resid, lw.attn_q_a_norm.f32(), rs.mla_q_resid, width, q_lora, 1, dc_.rms_eps, stream);
    kernels::matmul(lw.wq_b.view(), rs.mla_q_resid, rs.mla_q_b, width, ws, stream);

    AM_CHECK(gpu::copy_2d_async(rs.mla_q_nope, size_t(n_nope) * sizeof(float), rs.mla_q_b,
                                size_t(k_mla) * sizeof(float), size_t(n_nope) * sizeof(float),
                                size_t(int64_t(width) * n_head_l), stream));
    AM_CHECK(gpu::copy_2d_async(rs.mla_q_pe, size_t(n_rot) * sizeof(float), rs.mla_q_b + n_nope,
                                size_t(k_mla) * sizeof(float), size_t(n_rot) * sizeof(float),
                                size_t(int64_t(width) * n_head_l), stream));

    kernels::matmul(lw.wkv_a_mqa.view(), rs.x, rs.mla_kv_a, width, ws, stream);
    AM_CHECK(gpu::copy_2d_async(rs.mla_kv_cmpr, size_t(kv_lora) * sizeof(float), rs.mla_kv_a,
                                size_t(kv_k_dim) * sizeof(float), size_t(kv_lora) * sizeof(float), size_t(width),
                                stream));
    AM_CHECK(gpu::copy_2d_async(rs.mla_k_pe, size_t(n_rot) * sizeof(float), rs.mla_kv_a + kv_lora,
                                size_t(kv_k_dim) * sizeof(float), size_t(n_rot) * sizeof(float), size_t(width),
                                stream));

    kernels::mla_rope_interleaved_mrope(rs.mla_q_pe, rs.d_pos, rs.mla_q_pe, width, n_head_l, n_rot, n_rot, 0,
                                        sections.data(), tc.rope_freq_base, stream);
    kernels::mla_rope_interleaved_mrope(rs.mla_k_pe, rs.d_pos, rs.mla_k_pe, width, 1, n_rot, n_rot, 0, sections.data(),
                                        tc.rope_freq_base, stream);
    kernels::rms_norm(rs.mla_kv_cmpr, lw.attn_kv_a_norm.f32(), rs.mla_kv_cmpr, width, kv_lora, 1, dc_.rms_eps, stream);

    const kernels::BankView wk_b_view = bank_view_3d(lw.wk_b, n_nope, kv_lora, n_head_l);
    kernels::mla_absorb_q(wk_b_view, rs.mla_q_nope, rs.mla_q_pe, rs.mla_q_cur, width, n_rot, stream, nullptr, 0,
                          lw.wk_b.scale);

    // 3. Append ephemeral draft KVs into target sparse table 0 (no indexer side writes)
    KvPool& kv = rt.kv[0];
    const int target_il = dc_.target_kv_layers[size_t(l)];
    const int kv_l = tc.kv_layer(target_il);
    const int64_t page_tokens = kv.geometry().page_tokens;
    const KvType kv_type = kv.geometry().kv_type;

    const int32_t* tier_b2s = kv.is_tiered() ? kv.tier_block_to_slot(kv_l) : nullptr;
    void* tier_k = tier_b2s != nullptr ? kv.tier_k_vram(kv_l) : nullptr;
    const kernels::KvHostSlabs host_kv =
        (kv.is_tiered() && kv.is_host_writer()) ? kv.tier_host_slabs(kv_l) : kernels::KvHostSlabs{};
    kernels::mla_append_kv(rs.mla_kv_cmpr, rs.mla_k_pe, nullptr, nullptr, rs.d_cells, nullptr, rs.d_page_table,
                           page_table_stride, kv.k_base(kv_l), kv.k_page_stride_bytes(), nullptr, 0, width, page_tokens,
                           0, kv_type, stream, tier_b2s, tier_k, kv.geometry().block_tokens, host_kv);

    // 4. Build per-slot sparse causal attention position table from captured target top-k indices
    const int32_t* captured_topk = rs.seq_topk + (int64_t(seq) * dc_.n_layer + l) * tc.indexer_top_k;
    const int32_t n_captured = int32_t(std::min(dc_.target_index_top_k, tc.indexer_top_k));
    kernels::dfly_build_sparse_pos(captured_topk, n_captured, int32_t(n_done), width, out_stride, rs.sparse_pos,
                                   stream);

    // 5. Sparse causal MLA attention reusing target KV slabs
    const float* sinks = lw.attn_sinks.tensor != nullptr ? lw.attn_sinks.f32() : nullptr;
    if (kv.is_tiered()) {
        if (kv.is_replicated() && tp_size_ > 1)
            tp_->barrier(r, stream);
        kv.tier_resolve(kv_l, rs.sparse_pos, nullptr, rs.d_page_table, page_table_stride, rs.sparse_pos, width,
                        out_stride, stream);
        kernels::mla_attend_sparse(rs.mla_q_cur, kv.tier_k_vram(kv_l), 0, sinks, rs.sparse_pos, nullptr, nullptr,
                                   nullptr, 0, rs.mla_attn_latent, width, out_stride, 0, n_head_l, kq_scale, kv_type,
                                   ws, stream);
    } else {
        kernels::mla_attend_sparse(rs.mla_q_cur, kv.k_base(kv_l), kv.k_page_stride_bytes(), sinks, rs.sparse_pos,
                                   nullptr, nullptr, rs.d_page_table, page_table_stride, rs.mla_attn_latent, width,
                                   out_stride, page_tokens, n_head_l, kq_scale, kv_type, ws, stream);
    }

    // 6. Attention gate + V expand + O proj + optional post_proj_norm + residual add
    kernels::matmul(lw.attn_gate.view(), rs.x, rs.mla_gate, width, ws, stream);
    const kernels::BankView wv_b_view = bank_view_3d(lw.wv_b, kv_lora, v_mla, n_head_l);
    kernels::mla_expand_v(wv_b_view, rs.mla_attn_latent, rs.mla_gate, rs.mla_attn_gated, width, stream, nullptr, 0,
                          lw.wv_b.scale);
    kernels::matmul(lw.attn_output.view(), rs.mla_attn_gated, rs.blk_out, width, ws, stream);
    if (tp_size_ > 1) {
        if (lw.attn_post_proj_norm.tensor != nullptr)
            tp_->all_reduce_f32_rms_norm(r, rs.blk_out, lw.attn_post_proj_norm.f32(), width, E, 1, dc_.rms_eps, stream);
        else
            tp_->all_reduce_f32(r, rs.blk_out, int64_t(width) * E, stream);
    } else if (lw.attn_post_proj_norm.tensor != nullptr) {
        kernels::rms_norm(rs.blk_out, lw.attn_post_proj_norm.f32(), rs.blk_out, width, E, 1, dc_.rms_eps, stream);
    }
    kernels::add_inplace(rs.blocks, rs.blk_out, int64_t(width) * E, stream);

    // 7. Dense SwiGLU MLP + residual add
    kernels::rms_norm(rs.blocks, lw.ffn_norm.f32(), rs.x, width, E, 1, dc_.rms_eps, stream);
    kernels::matmul(lw.ffn_gate.view(), rs.x, rs.ffn_gate, width, ws, stream);
    kernels::matmul(lw.ffn_up.view(), rs.x, rs.ffn_up, width, ws, stream);
    kernels::glu(kernels::GluAct::Silu, rs.ffn_gate, rs.ffn_up, rs.ffn_act, width, local_ff, stream, /*clamp=*/0.0f);
    kernels::matmul(lw.ffn_down.view(), rs.ffn_act, rs.blk_out, width, ws, stream);
    if (tp_size_ > 1)
        tp_->all_reduce_f32(r, rs.blk_out, int64_t(width) * E, stream);
    kernels::add_inplace(rs.blocks, rs.blk_out, int64_t(width) * E, stream);
    return {};
}

Proposal DflyDrafter::propose(const DraftQuery& query, const DraftStaging& staging) {
    if (query.seq < 0 || query.seq >= max_seqs_ || !seq_ready_[size_t(query.seq)])
        return {.n = 0, .outcome = DraftOutcome::NotReady};

    const int n_steps = std::min(max_drafts(), query.max_k);
    if (n_steps < 1)
        return {};
    const int width = dc_.slot_offset() + n_steps;
    const KvPageTables kv_pages = query.map_cells(query.n_done + width);
    if (kv_pages.empty())
        return {};

    if (int(query.rts.size()) != tp_size_ || kv_pages[0].size() > size_t(max_pages_)) {
        log_warn("dfly: propose skipped (rts {}, pages {} / max {})", query.rts.size(), kv_pages[0].size(), max_pages_);
        return {.n = 0, .outcome = DraftOutcome::Failed};
    }

    const HyV4FlashConfig& tc = ranks_[0]->config();
    const int64_t E = tc.n_embd;
    const int32_t anchor = query.tokens[size_t(query.n_done)];
    const int out_stride = dc_.target_index_top_k + dc_.block_size;
    const int64_t page_table_stride = int64_t(kv_pages[0].size());

    // 1. Stage block ids, ephemeral cells, positions, page table, and run embed + mtp_fusion on every rank.
    for (int r = 0; r < tp_size_; ++r) {
        gpu::set_device(devices_[size_t(r)]);
        cudaStream_t stream = streams_[size_t(r)]->get();
        RankScratch& rs = scratch_[size_t(r)];
        const DflyWeights& w = weights_[size_t(r)];
        const kernels::Workspace ws{rs.ws, rs.ws_bytes};

        rs.h_block_ids[0] = anchor;
        for (int s = 1; s < width; ++s)
            rs.h_block_ids[s] = dc_.mask_token_id;
        for (int s = 0; s < width; ++s) {
            rs.h_cells[s] = int32_t(query.n_done + s);
            for (int sec = 0; sec < 4; ++sec)
                rs.h_pos[sec * width + s] = int32_t(query.next_pos + s);
        }
        std::memcpy(rs.h_page_table, kv_pages[0].data(), kv_pages[0].size() * sizeof(int32_t));

        gpu::copy_async(rs.d_block_ids, rs.h_block_ids, size_t(width) * sizeof(int32_t), stream);
        gpu::copy_async(rs.d_cells, rs.h_cells, size_t(width) * sizeof(int32_t), stream);
        gpu::copy_async(rs.d_pos, rs.h_pos, size_t(4 * width) * sizeof(int32_t), stream);
        gpu::copy_async(rs.d_page_table, rs.h_page_table, kv_pages[0].size() * sizeof(int32_t), stream);

        const DenseWeight& embd = ranks_[size_t(r)]->weights().global.token_embd;
        const uint64_t embd_rb = row_bytes(*quant_info(embd.tensor->type), E);
        kernels::get_rows(embd.tensor->type, embd.data, embd_rb, E, rs.d_block_ids, width, rs.blocks, stream,
                          embd.scale);

        const float* target_hidden = rs.seq_hidden + int64_t(query.seq) * E;
        kernels::dfly_norm_concat(rs.blocks, w.fusion.enorm.f32(), target_hidden, w.fusion.hnorm.f32(), rs.fused_in, 1,
                                  E, dc_.rms_eps, stream);
        kernels::matmul(w.fusion.eh_proj.view(), rs.fused_in, rs.fused_out, 1, ws, stream);
        kernels::dfly_fuse012_add(rs.blocks, rs.fused_out, w.fusion.gate.f32(),
                                  dc_.fuse012 ? w.fusion.gate1.f32() : nullptr,
                                  dc_.fuse012 ? w.fusion.gate2.f32() : nullptr, width, E, stream);
    }

    // 2. Run the DFly layers in lockstep across TP ranks.
    for (int l = 0; l < dc_.n_layer; ++l) {
        for (int r = 0; r < tp_size_; ++r) {
            gpu::set_device(devices_[size_t(r)]);
            const Status st = run_layer(r, l, query.seq, query.n_done, width, out_stride, page_table_stride,
                                        query.rts[size_t(r)], streams_[size_t(r)]->get());
            if (!st) {
                log_warn("dfly: layer {} failed on rank {}: {}", l, r, st.error().message);
                return {.n = 0, .outcome = DraftOutcome::Failed};
            }
        }
    }

    // 3. Final norm + batched base logits via shared target LM head (vocab-sharded when TP=2).
    for (int r = 0; r < tp_size_; ++r) {
        gpu::set_device(devices_[size_t(r)]);
        cudaStream_t stream = streams_[size_t(r)]->get();
        RankScratch& rs = scratch_[size_t(r)];
        const kernels::Workspace ws{rs.ws, rs.ws_bytes};

        kernels::rms_norm(rs.blocks, weights_[size_t(r)].output_norm.f32(), rs.blocks, width, E, 1, dc_.rms_eps,
                          stream);
        const float* head_in = rs.blocks + int64_t(dc_.slot_offset()) * E;
        kernels::matmul(ranks_[size_t(r)]->weights().global.output.view(), head_in, rs.base_logits, n_steps, ws,
                        stream);
    }

    // 4. Sequential logit correction + confidence gating + greedy argmax per draft step.
    const int64_t local_lc_inter = dc_.lc_enabled ? dc_.lc_intermediate / tp_size_ : 0;
    int32_t prev = anchor;
    int proposed = 0;

    for (int step = 0; step < n_steps; ++step) {
        const int slot_idx = dc_.slot_offset() + step;

        if (dc_.lc_enabled) {
            for (int r = 0; r < tp_size_; ++r) {
                gpu::set_device(devices_[size_t(r)]);
                cudaStream_t stream = streams_[size_t(r)]->get();
                RankScratch& rs = scratch_[size_t(r)];
                const DflyLogitCorrectionWeights& lc = weights_[size_t(r)].lc;
                const kernels::Workspace ws{rs.ws, rs.ws_bytes};
                const DenseWeight& embd = ranks_[size_t(r)]->weights().global.token_embd;
                const uint64_t embd_rb = row_bytes(*quant_info(embd.tensor->type), E);

                rs.h_prev_tok[step] = prev;
                gpu::copy_async(rs.d_prev_tok, rs.h_prev_tok + step, sizeof(int32_t), stream);
                kernels::get_rows(embd.tensor->type, embd.data, embd_rb, E, rs.d_prev_tok, 1, rs.prev_embed, stream,
                                  embd.scale);

                const float* slot_hidden = rs.blocks + int64_t(slot_idx) * E;
                kernels::dfly_norm_concat(slot_hidden, lc.hidden_norm.f32(), rs.prev_embed, lc.embed_norm.f32(),
                                          rs.fused_in, 1, E, dc_.rms_eps, stream);
                kernels::matmul(lc.gate_proj.view(), rs.fused_in, rs.lc_gate, 1, ws, stream);
                kernels::matmul(lc.up_proj.view(), rs.fused_in, rs.lc_up, 1, ws, stream);
                kernels::glu(kernels::GluAct::Silu, rs.lc_gate, rs.lc_up, rs.lc_act, 1, local_lc_inter, stream,
                             /*clamp=*/0.0f);
                kernels::matmul(lc.down_proj.view(), rs.lc_act, rs.lc_low, 1, ws, stream);
                if (tp_size_ > 1)
                    tp_->all_reduce_f32(r, rs.lc_low, dc_.lc_rank, stream);
                if (lc.slot_scale.tensor != nullptr)
                    kernels::dfly_scale_f32(rs.lc_low, lc.slot_scale.f32(), step, dc_.lc_rank, stream);
                kernels::matmul(lc.out_proj.view(), rs.lc_low, rs.lc_delta, 1, ws, stream);
                const int64_t local_vocab = ranks_[size_t(r)]->local_vocab();
                kernels::dfly_add_f32(rs.base_logits + int64_t(step) * local_vocab, rs.lc_delta, local_vocab, stream);
            }
        }

        if (dc_.conf_enabled && p_min_ > 0.0f) {
            gpu::set_device(devices_[0]);
            cudaStream_t stream0 = streams_[0]->get();
            RankScratch& rs0 = scratch_[0];
            const DflyConfidenceWeights& cw = weights_[0].conf;
            const float* slot_hidden = rs0.blocks + int64_t(slot_idx) * E;
            const float* lc_arg = dc_.conf_with_lc ? rs0.lc_low : nullptr;
            const int64_t lc_rank_arg = dc_.conf_with_lc ? dc_.lc_rank : 0;
            const float* bias_arg = cw.proj_bias.tensor != nullptr ? cw.proj_bias.f32() : nullptr;

            kernels::dfly_confidence_score(slot_hidden, E, lc_arg, lc_rank_arg, cw.proj_weight.f32(), bias_arg,
                                           rs0.conf_prob, stream0);
            gpu::copy_async(rs0.h_conf_prob, rs0.conf_prob, sizeof(float), stream0);
            streams_[0]->sync();
            if (*rs0.h_conf_prob < p_min_)
                break;
        }

        if (tp_size_ == 1) {
            gpu::set_device(devices_[0]);
            cudaStream_t stream0 = streams_[0]->get();
            RankScratch& rs0 = scratch_[0];
            kernels::sample_greedy(rs0.base_logits + int64_t(step) * tc.n_vocab, 1, tc.n_vocab, rs0.d_next_tok,
                                   stream0);
        } else {
            for (int r = 0; r < tp_size_; ++r) {
                gpu::set_device(devices_[size_t(r)]);
                const int64_t local_vocab = ranks_[size_t(r)]->local_vocab();
                const int64_t vocab_offset = ranks_[size_t(r)]->vocab_offset();
                tp_->gather_logits_f32(r, scratch_[size_t(r)].base_logits + int64_t(step) * local_vocab, 1, local_vocab,
                                       vocab_offset, tc.n_vocab, streams_[size_t(r)]->get());
            }
            gpu::set_device(devices_[0]);
            kernels::sample_greedy(tp_->rank0_logits(), 1, tc.n_vocab, scratch_[0].d_next_tok, streams_[0]->get());
        }

        gpu::set_device(devices_[0]);
        gpu::copy_async(scratch_[0].h_next_tok, scratch_[0].d_next_tok, sizeof(int32_t), streams_[0]->get());
        streams_[0]->sync();
        const int32_t next_tok = *scratch_[0].h_next_tok;
        stage_one_hot(staging, step, next_tok);
        prev = next_tok;
        ++proposed;
    }

    if (tp_size_ > 1) {
        gpu::set_device(devices_[1]);
        streams_[1]->sync();
    }

    return proposed > 0 ? Proposal{.n = proposed, .outcome = DraftOutcome::Proposed}
                        : Proposal{.n = 0, .outcome = DraftOutcome::Gated};
}

} // namespace am
