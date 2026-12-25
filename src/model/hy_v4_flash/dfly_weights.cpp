#include "model/hy_v4_flash/dfly_weights.h"

#include "base/log.h"
#include "base/time.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "gpu/stream.h"
#include "model/weight_binder.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <format>
#include <string>
#include <string_view>
#include <unordered_map>

namespace am {

namespace {

enum class TpShardKind { Full, RowRange, ColRange, VecRange };

struct TpShard {
    TpShardKind kind = TpShardKind::Full;
    int64_t start = 0;
    int64_t count = 0;
};

Status bind_layer(WeightBinder& b, const GgufModel& model, DflyLayerWeights& lw, const DflyConfig& dc,
                  const HyV4FlashConfig& tc, int il) {
    const auto name = [&](std::string_view part) { return std::format("dfly.blk.{}.{}", il, part); };
    const int64_t E = tc.n_embd;
    const int64_t n_head = dc.n_head_of(tc, il);
    const int64_t k_mla = tc.head_dim_k;
    const int64_t v_mla = tc.head_dim_v;
    const int64_t n_rot = tc.n_rot;
    const int64_t n_nope = tc.head_dim_qk_nope();
    const int64_t q_lora = tc.q_lora_rank;
    const int64_t kv_lora = tc.kv_lora_rank;
    const int64_t n_ff = dc.n_ff;

    AM_CHECK(b.dense(lw.attn_norm, name("attn_norm.weight"), WeightRole::F32, {E}));
    AM_CHECK(b.dense(lw.wq_a, name("attn_q_a.weight"), WeightRole::Matrix, {E, q_lora}));
    AM_CHECK(b.dense(lw.attn_q_a_norm, name("attn_q_a_norm.weight"), WeightRole::F32, {q_lora}));
    AM_CHECK(b.dense(lw.wq_b, name("attn_q_b.weight"), WeightRole::Matrix, {q_lora, n_head * k_mla}));
    AM_CHECK(b.dense(lw.wkv_a_mqa, name("attn_kv_a_mqa.weight"), WeightRole::Matrix, {E, kv_lora + n_rot}));
    AM_CHECK(b.dense(lw.attn_kv_a_norm, name("attn_kv_a_norm.weight"), WeightRole::F32, {kv_lora}));
    AM_CHECK(b.dense(lw.wk_b, name("attn_k_b.weight"), WeightRole::Matrix, {n_nope, kv_lora, n_head}));
    AM_CHECK(b.dense(lw.wv_b, name("attn_v_b.weight"), WeightRole::Matrix, {kv_lora, v_mla, n_head}));
    AM_CHECK(b.dense(lw.attn_gate, name("attn_gate.weight"), WeightRole::Matrix, {E, n_head * v_mla}));
    AM_CHECK(b.dense(lw.attn_output, name("attn_output.weight"), WeightRole::Matrix, {n_head * v_mla, E}));
    if (model.tensor(name("attn_post_proj_norm.weight")) != nullptr)
        AM_CHECK(b.dense(lw.attn_post_proj_norm, name("attn_post_proj_norm.weight"), WeightRole::F32, {E}));
    if (model.tensor(name("attn_sinks.weight")) != nullptr)
        AM_CHECK(b.dense(lw.attn_sinks, name("attn_sinks.weight"), WeightRole::F32, {n_head}));

    AM_CHECK(b.dense(lw.ffn_norm, name("ffn_norm.weight"), WeightRole::F32, {E}));
    AM_CHECK(b.dense(lw.ffn_gate, name("ffn_gate.weight"), WeightRole::Matrix, {E, n_ff}));
    AM_CHECK(b.dense(lw.ffn_up, name("ffn_up.weight"), WeightRole::Matrix, {E, n_ff}));
    AM_CHECK(b.dense(lw.ffn_down, name("ffn_down.weight"), WeightRole::Matrix, {n_ff, E}));
    return {};
}

} // namespace

Result<std::vector<DenseWeight*>> bind_dfly_weights(const GgufModel& model, const DflyConfig& dc,
                                                    const HyV4FlashConfig& tc, DflyWeights& w) {
    w = {};
    std::vector<DenseWeight*> dense;
    WeightBinder b(model, dense);
    const int64_t E = tc.n_embd;

    w.layers.assign(size_t(dc.n_layer), {});
    for (int il = 0; il < dc.n_layer; ++il)
        AM_CHECK(bind_layer(b, model, w.layers[size_t(il)], dc, tc, il));

    AM_CHECK(b.dense(w.output_norm, "dfly.output_norm.weight", WeightRole::F32, {E}));

    // MTP fusion weights
    AM_CHECK(b.dense(w.fusion.enorm, "dfly.mtp_fusion.enorm.weight", WeightRole::F32, {E}));
    AM_CHECK(b.dense(w.fusion.hnorm, "dfly.mtp_fusion.hnorm.weight", WeightRole::F32, {E}));
    AM_CHECK(b.dense(w.fusion.eh_proj, "dfly.mtp_fusion.eh_proj.weight", WeightRole::Matrix, {2 * E, E}));
    AM_CHECK(b.dense(w.fusion.gate, "dfly.mtp_fusion.gate", WeightRole::F32, {E}));
    if (dc.fuse012) {
        AM_CHECK(b.dense(w.fusion.gate1, "dfly.mtp_fusion.gate1", WeightRole::F32, {E}));
        AM_CHECK(b.dense(w.fusion.gate2, "dfly.mtp_fusion.gate2", WeightRole::F32, {E}));
    }

    // Logit correction weights
    if (dc.lc_enabled) {
        const int64_t inter = dc.lc_intermediate;
        const int64_t rank = dc.lc_rank;
        AM_CHECK(b.dense(w.lc.hidden_norm, "dfly.lc.hidden_norm.weight", WeightRole::F32, {E}));
        AM_CHECK(b.dense(w.lc.embed_norm, "dfly.lc.embed_norm.weight", WeightRole::F32, {E}));
        AM_CHECK(b.dense(w.lc.gate_proj, "dfly.lc.gate_proj.weight", WeightRole::Matrix, {2 * E, inter}));
        AM_CHECK(b.dense(w.lc.up_proj, "dfly.lc.up_proj.weight", WeightRole::Matrix, {2 * E, inter}));
        AM_CHECK(b.dense(w.lc.down_proj, "dfly.lc.down_proj.weight", WeightRole::Matrix, {inter, rank}));
        AM_CHECK(b.dense(w.lc.out_proj, "dfly.lc.out_proj.weight", WeightRole::Matrix, {rank, tc.n_vocab}));
        if (model.tensor("dfly.lc.slot_scale") != nullptr)
            AM_CHECK(b.dense(w.lc.slot_scale, "dfly.lc.slot_scale", WeightRole::F32, {dc.lc_num_slots}));
    }

    // Confidence head weights
    if (dc.conf_enabled) {
        const int64_t conf_dim = E + (dc.conf_with_lc ? dc.lc_rank : 0);
        AM_CHECK(b.dense(w.conf.proj_weight, "dfly.conf.proj.weight", WeightRole::F32, {conf_dim}));
        if (model.tensor("dfly.conf.proj.bias") != nullptr)
            AM_CHECK(b.dense(w.conf.proj_bias, "dfly.conf.proj.bias", WeightRole::F32, {1}));
    }

    const TensorInfo* t = b.first_unbound([](const TensorInfo& x) { return !x.name.starts_with("dfly."); });
    if (t != nullptr)
        return make_error("dfly: unknown tensor '{}': not part of the DFly2.1 layout this engine loads", t->name);
    return dense;
}

Result<DflyWeights> DflyWeights::load(const GgufModel& model, const DflyConfig& dc, const HyV4FlashConfig& tc,
                                      int device, int tp_rank, int tp_size) {
    AM_CHECK(validate_dfly_tp_config(dc, tc, tp_size));

    DflyWeights w;
    AM_TRY(std::vector<DenseWeight*> dense, bind_dfly_weights(model, dc, tc, w));

    const int64_t base_vocab = tc.n_vocab / tp_size;
    const int64_t rem_vocab = tc.n_vocab % tp_size;
    const int64_t local_vocab = base_vocab + (tp_rank < rem_vocab ? 1 : 0);
    const int64_t vocab_offset = int64_t(tp_rank) * base_vocab + std::min<int64_t>(tp_rank, rem_vocab);

    std::unordered_map<const DenseWeight*, TpShard> shards;
    if (tp_size > 1) {
        const auto row = [&](const DenseWeight& dw, int64_t start, int64_t count) -> Status {
            if (count <= 0)
                return make_error("dfly: '{}' has an empty row shard", dw.tensor->name);
            shards[&dw] = {.kind = TpShardKind::RowRange, .start = start, .count = count};
            return {};
        };
        const auto col = [&](const DenseWeight& dw, int64_t start, int64_t count) -> Status {
            if (count <= 0)
                return make_error("dfly: '{}' has an empty column shard", dw.tensor->name);
            const QuantInfo* q = quant_info(dw.tensor->type);
            if (start % q->block_elems != 0 || count % q->block_elems != 0)
                return make_error("dfly: '{}' column shard [{}, {}) is not aligned to whole {} blocks of {} values",
                                  dw.tensor->name, start, start + count, q->name, q->block_elems);
            shards[&dw] = {.kind = TpShardKind::ColRange, .start = start, .count = count};
            return {};
        };
        const auto vec = [&](const DenseWeight& dw, int64_t start, int64_t count) -> Status {
            if (dw.tensor->type != QuantType::F32)
                return make_error("dfly: '{}' has type {}, expected F32 for a sharded vector", dw.tensor->name,
                                  quant_info(dw.tensor->type)->name);
            if (count <= 0)
                return make_error("dfly: '{}' has an empty vector shard", dw.tensor->name);
            shards[&dw] = {.kind = TpShardKind::VecRange, .start = start, .count = count};
            return {};
        };

        for (int il = 0; il < dc.n_layer; ++il) {
            const DflyLayerWeights& lw = w.layers[size_t(il)];
            const int64_t local_head = dc.n_head_of(tc, il) / tp_size;
            const int64_t local_ff = dc.n_ff / tp_size;

            if (lw.attn_sinks.tensor != nullptr)
                AM_CHECK(vec(lw.attn_sinks, int64_t(tp_rank) * local_head, local_head));
            AM_CHECK(row(lw.wq_b, int64_t(tp_rank) * local_head * tc.head_dim_k, local_head * tc.head_dim_k));
            AM_CHECK(row(lw.wk_b, int64_t(tp_rank) * local_head * tc.kv_lora_rank, local_head * tc.kv_lora_rank));
            AM_CHECK(row(lw.wv_b, int64_t(tp_rank) * local_head * tc.head_dim_v, local_head * tc.head_dim_v));
            AM_CHECK(row(lw.attn_gate, int64_t(tp_rank) * local_head * tc.head_dim_v, local_head * tc.head_dim_v));
            AM_CHECK(col(lw.attn_output, int64_t(tp_rank) * local_head * tc.head_dim_v, local_head * tc.head_dim_v));

            AM_CHECK(row(lw.ffn_gate, int64_t(tp_rank) * local_ff, local_ff));
            AM_CHECK(row(lw.ffn_up, int64_t(tp_rank) * local_ff, local_ff));
            AM_CHECK(col(lw.ffn_down, int64_t(tp_rank) * local_ff, local_ff));
        }

        if (dc.lc_enabled) {
            const int64_t local_inter = dc.lc_intermediate / tp_size;
            AM_CHECK(row(w.lc.gate_proj, int64_t(tp_rank) * local_inter, local_inter));
            AM_CHECK(row(w.lc.up_proj, int64_t(tp_rank) * local_inter, local_inter));
            AM_CHECK(col(w.lc.down_proj, int64_t(tp_rank) * local_inter, local_inter));
            AM_CHECK(row(w.lc.out_proj, vocab_offset, local_vocab));
        }
    }

    gpu::set_device(device);

    std::vector<DenseArena::Item> items;
    items.reserve(dense.size());
    for (DenseWeight* dw : dense) {
        const auto it = shards.find(dw);
        const TpShard sh = it != shards.end() ? it->second : TpShard{};
        if (sh.kind == TpShardKind::Full) {
            items.push_back(DenseArena::whole(*dw));
        } else {
            int64_t n_in = dw->tensor->ne[0];
            int64_t n_out = dw->tensor->ne[1];
            switch (sh.kind) {
            case TpShardKind::Full:
                break;
            case TpShardKind::RowRange:
                n_out = sh.count;
                break;
            case TpShardKind::ColRange:
                n_in = sh.count;
                break;
            case TpShardKind::VecRange:
                n_in = sh.count;
                n_out = 1;
                break;
            }
            if (n_in <= 0 || n_out <= 0)
                return make_error("dfly: '{}' has a non-positive local shape {} x {}", dw->tensor->name, n_in, n_out);
            dw->n_in = n_in;
            dw->n_out = n_out;
            items.push_back(DenseArena::matrix(dw->tensor->type, n_in, n_out));
        }
    }

    DenseArena arena = DenseArena::plan(items);
    if (Status st = arena.allocate(device); !st)
        return make_error("dfly: weights need {:.1f} MiB of VRAM on device {}: {}",
                          double(arena.total_bytes()) / double(1ull << 20), device, st.error().message);

    const Stopwatch upload;
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    AM_TRY(DenseUploader uploader, DenseUploader::create(device, arena, stream.get()));
    std::vector<std::byte> src_buf;
    std::vector<std::byte> dst_buf;
    for (size_t i = 0; i < dense.size(); ++i) {
        DenseWeight* dw = dense[i];
        const auto it = shards.find(dw);
        const TpShard sh = it != shards.end() ? it->second : TpShard{};
        const QuantInfo* qi = quant_info(dw->tensor->type);
        const uint64_t full_rb = row_bytes(*qi, dw->tensor->ne[0]);
        switch (sh.kind) {
        case TpShardKind::Full:
            AM_CHECK(uploader.upload_range(arena, i, *dw->tensor, 0));
            break;
        case TpShardKind::RowRange:
            AM_CHECK(uploader.upload_range(arena, i, *dw->tensor, uint64_t(sh.start) * full_rb));
            break;
        case TpShardKind::VecRange:
            AM_CHECK(uploader.upload_range(arena, i, *dw->tensor, uint64_t(sh.start) * sizeof(float)));
            break;
        case TpShardKind::ColRange: {
            src_buf.resize(size_t(dw->tensor->bytes));
            AM_CHECK(read_tensor_range(*dw->tensor, 0, src_buf));
            drop_tensor_cache(*dw->tensor);
            dst_buf.resize(size_t(arena.item_bytes(i)));
            const std::byte* src = src_buf.data();
            const uint64_t local_rb = row_bytes(*qi, dw->n_in);
            const uint64_t col_off = row_bytes(*qi, sh.start);
            for (int64_t r = 0; r < dw->n_out; ++r)
                std::memcpy(dst_buf.data() + uint64_t(r) * local_rb, src + uint64_t(r) * full_rb + col_off, local_rb);
            uploader.upload_bytes(arena, i, dst_buf.data());
            break;
        }
        }
        dw->data = arena.at(i);
    }
    uploader.finish();
    w.arena.emplace(std::move(arena));

    const std::string tp_tag = tp_size > 1 ? std::format(" [TP {}/{}]", tp_rank, tp_size) : std::string();
    log_info("dfly{}: {:.1f} MiB weights on GPU {}, {:.0f} ms", tp_tag,
             double(w.total_bytes()) / double(1ull << 20), device, upload.elapsed_ms());
    return w;
}

} // namespace am
