#include "base/log.h"
#include "base/time.h"
#include "gpu/device.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/kernels.h"
#include "model/nemochonk/nemochonk_internal.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace am {

namespace {

double gib(uint64_t bytes) {
    return double(bytes) / double(uint64_t(1) << 30);
}

Status check_nano_vision(const nemochonk::vision::Config& v, int text_embd) {
    if (v.block_count != 30 || v.hidden != 2048 || v.ffn != 6144 || v.n_head != 16 || v.head_dim != 128 ||
        v.patch != 14 || v.image_size != 1540 || v.max_image_size != 1540 || v.spatial_merge != 2 ||
        v.projection_dim != text_embd)
        return make_error(
            "vision (nemochonk): unsupported Pixtral tower config (blocks {}, hidden {}, ffn {}, heads "
            "{} x {}, patch {}, image {} / cap {}, merge {}, projection {}); Nano needs 30/2048/6144/16x128/"
            "14/1540/1540/2/projection {}",
            v.block_count, v.hidden, v.ffn, v.n_head, v.head_dim, v.patch, v.image_size, v.max_image_size,
            v.spatial_merge, v.projection_dim, text_embd);
    return {};
}

enum class TpShardKind { Full, RowRange, ColRange, TiledHeads, VecRange, GdpConv };

struct TpShard {
    TpShardKind kind = TpShardKind::Full;
    // RowRange / ColRange / VecRange: the slice start and count in rows or elements.
    int64_t start = 0;
    int64_t count = 0;
    // TiledHeads: row groups [tiles][full_heads][rows_per_head] -> [tiles][local_heads][rows_per_head].
    int64_t tiles = 0;
    int64_t full_heads = 0;
    int64_t local_heads = 0;
    int64_t rows_per_head = 0;
};

} // namespace

Result<Nemochonk> Nemochonk::load(const GgufModel& model, int device, int tp_rank, int tp_size, bool load_mtp,
                                  int page_tokens, KvType kv_type, const GgufModel* mtp_draft) {
    if (tp_size < 1 || tp_rank < 0 || tp_rank >= tp_size)
        return make_error("Nemochonk::load: invalid tp_rank {} for tp_size {}", tp_rank, tp_size);
    if (tp_size != 1 && tp_size != 2)
        return make_error("Nemochonk::load: tensor parallelism supports tp_size 1 or 2, got {}", tp_size);
    if (mtp_draft != nullptr && !load_mtp)
        return make_error("Nemochonk::load: an MTP draft model requires load_mtp=true");

    auto impl = std::make_unique<Impl>();
    impl->device = device;
    impl->tp_rank = tp_rank;
    impl->tp_size = tp_size;
    // Params and bindings are validated before any GPU work so invalid files fail early with the offending key/tensor.
    AM_TRY(impl->config, NemochonkConfig::from_gguf(model));
    NemochonkConfig& c = impl->config;
    if (c.has_mtp && !has_target_layout(model))
        return make_error("{}: an MTP-only draft GGUF cannot be loaded as a target model", model.files().front());
    if (model.has_mmproj()) {
        AM_TRY(const nemochonk::vision::Config vc, nemochonk::vision::Config::from_mmproj(model));
        AM_CHECK(check_nano_vision(vc, c.n_embd));
    }
    NemochonkConfig draft_config;
    if (mtp_draft != nullptr) {
        if (c.has_mtp)
            return make_error("Nemochonk::load: the target already carries an inline MTP block; do not also pass a "
                              "standalone draft model");
        AM_TRY(draft_config, NemochonkConfig::from_gguf(*mtp_draft));
        AM_CHECK(validate_nemochonk_mtp_config(c, draft_config));
    }
    AM_CHECK(validate_nemochonk_tp_config(c, tp_size));
    std::vector<DenseWeight*> dense;
    if (load_mtp && mtp_draft == nullptr) {
        AM_TRY(dense, bind_nemochonk_weights(model, c, impl->weights, /*load_mtp=*/true));
    } else {
        AM_TRY(dense, bind_nemochonk_weights(model, c, impl->weights, /*load_mtp=*/false));
        if (mtp_draft != nullptr) {
            AM_TRY(std::vector<DenseWeight*> mtp_dense,
                   bind_nemochonk_mtp_weights(*mtp_draft, draft_config, impl->weights));
            dense.insert(dense.end(), mtp_dense.begin(), mtp_dense.end());
            c.has_mtp = true;
            c.mtp_block = c.n_layer;
            c.mtp_layer = draft_config.mtp_layer;
        }
    }
    const NemochonkConfig full = c;

    // Vocab slice (full vocab when tp_size == 1).
    const int64_t base_vocab = full.n_vocab / tp_size;
    const int64_t rem_vocab = full.n_vocab % tp_size;
    impl->local_vocab = base_vocab + (tp_rank < rem_vocab ? 1 : 0);
    impl->vocab_offset = int64_t(tp_rank) * base_vocab + std::min<int64_t>(tp_rank, rem_vocab);

    int64_t local_gdp_q = full.gdp_q_dim();
    int64_t local_inner = full.ssm_inner;
    int64_t local_conv_dim = full.gdp_conv_dim();
    std::unordered_map<const DenseWeight*, TpShard> shards;
    if (tp_size > 1) {
        const int64_t local_gdp_k_heads = full.ssm_n_k_head / tp_size;
        const int64_t local_gdp_v_heads = full.ssm_n_v_head / tp_size;
        const int64_t value_dim = full.gdp_value_dim();
        local_gdp_q = local_gdp_k_heads * full.ssm_state;
        local_inner = full.ssm_inner / tp_size;
        local_conv_dim =
            local_gdp_q + int64_t(full.gdp_householder) * (local_gdp_q + local_inner);
        const int64_t local_mqa_q = int64_t(full.n_head / tp_size) * full.head_dim;
        const int64_t local_dense = full.dense_ffn > 0 ? full.dense_ffn / tp_size : 0;
        const int64_t local_expert = full.expert_ffn > 0 ? full.expert_ffn / tp_size : 0;

        const auto row = [&](const DenseWeight& w, int64_t start, int64_t count) -> Status {
            if (count <= 0)
                return make_error("Nemochonk::load: '{}' has an empty row shard", w.tensor->name);
            shards[&w] = {.kind = TpShardKind::RowRange, .start = start, .count = count};
            return {};
        };
        const auto col = [&](const DenseWeight& w, int64_t start, int64_t count) -> Status {
            if (count <= 0)
                return make_error("Nemochonk::load: '{}' has an empty column shard", w.tensor->name);
            const QuantInfo* q = quant_info(w.tensor->type);
            if (start % q->block_elems != 0 || count % q->block_elems != 0)
                return make_error("Nemochonk::load: '{}' column shard [{}, {}) is not aligned to whole {} blocks "
                                  "of {} values",
                                  w.tensor->name, start, start + count, q->name, q->block_elems);
            shards[&w] = {.kind = TpShardKind::ColRange, .start = start, .count = count};
            return {};
        };
        const auto tiled = [&](const DenseWeight& w, int64_t tiles, int64_t full_heads, int64_t local_heads,
                               int64_t rows_per_head) -> Status {
            if (tiles <= 0 || full_heads <= 0 || local_heads <= 0 || rows_per_head <= 0 ||
                full_heads % local_heads != 0)
                return make_error("Nemochonk::load: '{}' has an invalid tiled head shard", w.tensor->name);
            shards[&w] = {.kind = TpShardKind::TiledHeads,
                          .start = 0,
                          .count = tiles * local_heads * rows_per_head,
                          .tiles = tiles,
                          .full_heads = full_heads,
                          .local_heads = local_heads,
                          .rows_per_head = rows_per_head};
            return {};
        };
        const auto vec = [&](const DenseWeight& w, int64_t start, int64_t count) -> Status {
            if (w.tensor->type != QuantType::F32)
                return make_error("Nemochonk::load: '{}' has type {}, expected F32 for a sharded vector",
                                  w.tensor->name, quant_info(w.tensor->type)->name);
            if (count <= 0)
                return make_error("Nemochonk::load: '{}' has an empty vector shard", w.tensor->name);
            shards[&w] = {.kind = TpShardKind::VecRange, .start = start, .count = count};
            return {};
        };

        AM_CHECK(row(impl->weights.global.output, impl->vocab_offset, impl->local_vocab));
        if (impl->weights.mtp.output.tensor != nullptr)
            AM_CHECK(row(impl->weights.mtp.output, impl->vocab_offset, impl->local_vocab));

        const auto shard_layer = [&](const NemochonkLayerWeights& lw, const NemochonkLayerConfig& lc) -> Status {
            if (lc.mixer == NemochonkMixerKind::Gdp) {
                const NemochonkGdpWeights& g = lw.gdp;
                AM_CHECK(row(g.q, int64_t(tp_rank) * local_gdp_q, local_gdp_q));
                AM_CHECK(tiled(g.k, full.gdp_householder, full.ssm_n_k_head, local_gdp_k_heads, full.ssm_state));
                AM_CHECK(tiled(g.v, full.gdp_householder, full.ssm_n_v_head, local_gdp_v_heads, value_dim));
                AM_CHECK(col(g.out, int64_t(tp_rank) * local_inner, local_inner));
                AM_CHECK(row(g.gate, int64_t(tp_rank) * local_inner, local_inner));
                shards[&g.conv1d] = {.kind = TpShardKind::GdpConv};
                AM_CHECK(row(g.alpha, int64_t(tp_rank) * local_gdp_v_heads, local_gdp_v_heads));
                AM_CHECK(tiled(g.beta, full.gdp_householder, full.ssm_n_v_head, local_gdp_v_heads, 1));
                AM_CHECK(vec(g.a, int64_t(tp_rank) * local_gdp_v_heads, local_gdp_v_heads));
                AM_CHECK(vec(g.dt_bias, int64_t(tp_rank) * local_gdp_v_heads, local_gdp_v_heads));
                AM_CHECK(vec(g.norm, int64_t(tp_rank) * local_inner, local_inner));
            } else {
                const NemochonkSparseMqaWeights& m = lw.mqa;
                AM_CHECK(row(m.q, int64_t(tp_rank) * local_mqa_q, local_mqa_q));
                AM_CHECK(col(m.out, int64_t(tp_rank) * local_mqa_q, local_mqa_q));
            }
            if (lc.ffn == NemochonkFfnKind::Dense) {
                AM_CHECK(row(lw.dense_ffn.up, int64_t(tp_rank) * local_dense, local_dense));
                AM_CHECK(col(lw.dense_ffn.down, int64_t(tp_rank) * local_dense, local_dense));
            } else if (lc.ffn == NemochonkFfnKind::Moe) {
                AM_CHECK(row(lw.moe.shared_up, int64_t(tp_rank) * local_expert, local_expert));
                AM_CHECK(col(lw.moe.shared_down, int64_t(tp_rank) * local_expert, local_expert));
            }
            return {};
        };
        for (int il = 0; il < full.n_layer; ++il)
            AM_CHECK(shard_layer(impl->weights.layers[size_t(il)], full.layers[size_t(il)]));
        if (impl->weights.has_mtp)
            AM_CHECK(shard_layer(impl->weights.mtp.layer, full.mtp_layer));

        // Expert banks are sliced by ExpertStore; validate the same local-width block divisibility before upload.
        for (const MoeLayerDesc& d : impl->weights.moe) {
            if (d.down == nullptr)
                continue;
            const QuantInfo* q = quant_info(d.down->type);
            if (local_expert % q->block_elems != 0)
                return make_error("Nemochonk::load: tensor '{}' local expert width {} is not a whole {} block of {} "
                                  "values",
                                  d.down->name, local_expert, q->name, q->block_elems);
        }
    }

    gpu::set_device(device);
    AM_CHECK(kernels::arch_init());

    // Determine this rank's sharded dimensions and byte sizes for every dense weight.
    std::vector<DenseArena::Item> items;
    items.reserve(dense.size());
    uint64_t tensor_bytes = 0;
    for (DenseWeight* w : dense) {
        const auto it = shards.find(w);
        const TpShard sh = it != shards.end() ? it->second : TpShard{};
        int64_t n_in = w->tensor->ne[0];
        int64_t n_out = w->tensor->ne[1];
        switch (sh.kind) {
        case TpShardKind::Full:
            break;
        case TpShardKind::RowRange:
            n_out = sh.count;
            break;
        case TpShardKind::ColRange:
            n_in = sh.count;
            break;
        case TpShardKind::TiledHeads:
            n_out = sh.tiles * sh.local_heads * sh.rows_per_head;
            break;
        case TpShardKind::VecRange:
            n_in = sh.count;
            n_out = 1;
            break;
        case TpShardKind::GdpConv:
            n_in = full.ssm_conv_kernel;
            n_out = local_conv_dim;
            break;
        }
        if (n_in <= 0 || n_out <= 0)
            return make_error("Nemochonk::load: '{}' has a non-positive local shape {} x {}", w->tensor->name, n_in,
                              n_out);
        w->n_in = n_in;
        w->n_out = n_out;
        items.push_back(DenseArena::matrix(w->tensor->type, n_in, n_out));
        tensor_bytes += items.back().bytes;
    }
    DenseArena arena = DenseArena::plan(items);
    if (Status st = arena.allocate(device); !st)
        return make_error("dense weights need {:.2f} GiB of VRAM on device {}: {}", gib(arena.total_bytes()), device,
                          st.error().message);

    const Stopwatch upload;
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    AM_TRY(DenseUploader uploader, DenseUploader::create(device, arena, stream.get()));
    std::vector<std::byte> src_buf;
    std::vector<std::byte> dst_buf;
    const uint64_t ch_bytes = uint64_t(full.ssm_conv_kernel) * sizeof(float);
    const int64_t full_q_dim = full.gdp_q_dim();
    const int64_t full_k_dim = full.gdp_k_dim();
    for (size_t i = 0; i < dense.size(); ++i) {
        DenseWeight* w = dense[i];
        const auto it = shards.find(w);
        const TpShard sh = it != shards.end() ? it->second : TpShard{};
        const QuantInfo* qi = quant_info(w->tensor->type);
        const uint64_t full_rb = row_bytes(*qi, w->tensor->ne[0]);
        const uint64_t local_rb = row_bytes(*qi, w->n_in);
        switch (sh.kind) {
        case TpShardKind::Full:
            AM_CHECK(uploader.upload_range(arena, i, *w->tensor, 0));
            break;
        case TpShardKind::RowRange:
            AM_CHECK(uploader.upload_range(arena, i, *w->tensor, uint64_t(sh.start) * full_rb));
            break;
        case TpShardKind::VecRange:
            AM_CHECK(uploader.upload_range(arena, i, *w->tensor, uint64_t(sh.start) * sizeof(float)));
            break;
        case TpShardKind::ColRange: {
            src_buf.resize(size_t(w->tensor->bytes));
            AM_CHECK(read_tensor_range(*w->tensor, 0, src_buf));
            drop_tensor_cache(*w->tensor);
            dst_buf.resize(size_t(arena.item_bytes(i)));
            const std::byte* src = src_buf.data();
            const uint64_t col_off = row_bytes(*qi, sh.start);
            for (int64_t r = 0; r < w->n_out; ++r)
                std::memcpy(dst_buf.data() + uint64_t(r) * local_rb, src + uint64_t(r) * full_rb + col_off, local_rb);
            uploader.upload_bytes(arena, i, dst_buf.data());
            break;
        }
        case TpShardKind::TiledHeads: {
            src_buf.resize(size_t(w->tensor->bytes));
            AM_CHECK(read_tensor_range(*w->tensor, 0, src_buf));
            drop_tensor_cache(*w->tensor);
            dst_buf.resize(size_t(arena.item_bytes(i)));
            const std::byte* src = src_buf.data();
            const int64_t rows_per_tile = sh.local_heads * sh.rows_per_head;
            for (int64_t t = 0; t < sh.tiles; ++t) {
                const int64_t src_row = (t * sh.full_heads + int64_t(tp_rank) * sh.local_heads) * sh.rows_per_head;
                const int64_t dst_row = t * rows_per_tile;
                std::memcpy(dst_buf.data() + uint64_t(dst_row) * local_rb,
                            src + uint64_t(src_row) * full_rb, size_t(rows_per_tile) * local_rb);
            }
            uploader.upload_bytes(arena, i, dst_buf.data());
            break;
        }
        case TpShardKind::GdpConv: {
            if (w->tensor->type != QuantType::F32)
                return make_error("Nemochonk::load: '{}' has type {}, expected F32 for sharded GDP conv1d",
                                  w->tensor->name, qi->name);
            src_buf.resize(size_t(w->tensor->bytes));
            AM_CHECK(read_tensor_range(*w->tensor, 0, src_buf));
            drop_tensor_cache(*w->tensor);
            dst_buf.resize(size_t(arena.item_bytes(i)));
            const std::byte* src = src_buf.data();
            std::byte* dst = dst_buf.data();
            int64_t dst_ch = 0;
            const auto copy_channels = [&](int64_t src_ch, int64_t n_ch) {
                std::memcpy(dst + uint64_t(dst_ch) * ch_bytes, src + uint64_t(src_ch) * ch_bytes,
                            size_t(n_ch) * ch_bytes);
                dst_ch += n_ch;
            };
            copy_channels(int64_t(tp_rank) * local_gdp_q, local_gdp_q);
            for (int hh = 0; hh < full.gdp_householder; ++hh)
                copy_channels(full_q_dim + int64_t(hh) * full_q_dim + int64_t(tp_rank) * local_gdp_q, local_gdp_q);
            for (int hh = 0; hh < full.gdp_householder; ++hh)
                copy_channels(full_q_dim + full_k_dim + int64_t(hh) * full.ssm_inner + int64_t(tp_rank) * local_inner,
                              local_inner);
            if (dst_ch != local_conv_dim)
                return make_error("Nemochonk::load: '{}' GDP conv1d shard width {} != expected {}", w->tensor->name,
                                  dst_ch, local_conv_dim);
            uploader.upload_bytes(arena, i, dst);
            break;
        }
        }
        w->data = arena.at(i);
    }
    std::vector<float> diag;
    if (full.n_layer > 0) {
        const size_t width = size_t(full.n_stream);
        diag.resize(size_t(full.n_layer) * 2 * width);
        std::vector<float> mix_buf(width * width);
        for (int il = 0; il < full.n_layer; ++il) {
            const NemochonkLayerWeights& lw = impl->weights.layers[size_t(il)];
            float* dst = diag.data() + size_t(il) * 2 * width;
            if (lw.hc_attn_mix.tensor != nullptr) {
                AM_CHECK(read_tensor_range(*lw.hc_attn_mix.tensor, 0, mix_buf.data(), width * width * sizeof(float)));
                for (size_t s = 0; s < width; ++s)
                    dst[s] = mix_buf[s * width + s];
            } else {
                for (size_t s = 0; s < width; ++s)
                    dst[s] = 0.0f;
            }
            if (lw.hc_ffn_mix.tensor != nullptr) {
                AM_CHECK(read_tensor_range(*lw.hc_ffn_mix.tensor, 0, mix_buf.data(), width * width * sizeof(float)));
                for (size_t s = 0; s < width; ++s)
                    dst[width + s] = mix_buf[s * width + s];
            } else {
                for (size_t s = 0; s < width; ++s)
                    dst[width + s] = 0.0f;
            }
        }
        AM_TRY(gpu::DeviceBuffer buf, gpu::DeviceBuffer::create(device, diag.size() * sizeof(float)));
        gpu::copy_async(buf.data(), diag.data(), diag.size() * sizeof(float), stream.get());
        impl->hc_diag.emplace(std::move(buf));
    }
    uploader.finish();
    impl->arena.emplace(std::move(arena));
    const double upload_ms = upload.elapsed_ms();

    if (model.has_mmproj()) {
        AM_TRY(nemochonk::vision::Model projector, nemochonk::vision::Model::load(model, device, tp_rank, tp_size));
        impl->vision.emplace(std::move(projector));
    }

    // Update impl->config to this rank's local sharded dimensions so KV, StateSlots, and step buffers follow.
    if (tp_size > 1) {
        c.n_head /= tp_size;
        c.ssm_n_k_head /= tp_size;
        c.ssm_n_v_head /= tp_size;
        c.ssm_inner /= tp_size;
        if (c.dense_ffn > 0)
            c.dense_ffn /= tp_size;
        if (c.expert_ffn > 0)
            c.expert_ffn /= tp_size;
    }

    const NemochonkWeights& w = impl->weights;
    ModelSpec& sp = impl->spec;
    sp.arch = model.arch();
    sp.n_vocab = c.n_vocab;
    sp.n_ctx_train = c.n_ctx_train;
    sp.n_embd = c.n_embd;
    sp.page_tokens = page_tokens;
    // The MTP KV layer is reserved whenever the MTP block is loaded into this model (inline, companion, or a
    // standalone draft merged in at load).
    sp.kv = {c.kv_geometry(page_tokens, w.has_mtp, kv_type)};
    sp.state = c.state_layout();
    sp.max_select_blocks = c.index_top_k;
    sp.prefill_span_tokens = 32768;
    sp.prefill_subchunk_tokens = int(nemochonk_detail::kSpanSubchunkTokens);
    sp.moe_layers = w.moe;
    sp.sampling_defaults = sampling_defaults_from_gguf(model);

    const std::string tp_tag = tp_size > 1 ? std::format(" [TP {}/{}]", tp_rank, tp_size) : std::string();
    if (tp_rank == 0) {
        const char* mtp_str = w.has_mtp ? " + MTP" : (c.has_mtp ? " + MTP (not loaded)" : "");
        log_info("model: nemochonk, {} layers ({} GDP, {} sparse MQA; {} dense FFN, {} MoE, {} GDP-only){}, {} x {} "
                 "residual streams, vocab {}, context {}",
                 full.n_layer, full.n_gdp_layers(), full.n_sparse_layers(), full.n_dense_ffn_layers(),
                 full.n_moe_ffn_layers(), full.n_gdp_only_layers(), mtp_str, full.n_stream, full.n_embd, full.n_vocab,
                 full.n_ctx_train);
        log_info(
            "model: {} routed experts (top {}, latent {}, width {}), scale {:.2f}, router bias space {}; sparse MQA "
            "{} heads x {}, {} KV head, indexer {} x {} top {}, GDP {} heads x {} / value {}, conv {}",
            full.n_expert, full.n_expert_used, full.moe_latent, full.expert_ffn, full.expert_scale,
            full.router_bias_space == kernels::RouterBiasSpace::Score ? "score" : "logit", full.n_head, full.head_dim,
            full.n_head_kv, full.index_n_head, full.index_head_dim, full.index_top_k, full.ssm_n_v_head, full.ssm_state,
            full.gdp_value_dim(), full.ssm_conv_kernel);
        if (impl->vision) {
            const nemochonk::vision::Model& v = *impl->vision;
            log_info("model: vision projector {}, {}, {} blocks, hidden {}, {}, {:.2f} GiB", v.path(),
                     v.config().projector_type, v.config().block_count, v.config().hidden, v.type_summary(),
                     gib(v.weight_bytes()));
        }
    }
    if (tp_size > 1)
        log_info("model{}: local shard GDP {}/{} heads x {}, sparse MQA {} heads x {}, dense FFN {}, expert FFN {}, "
                 "MoE latent {}, vocab slice [{}, {})",
                 tp_tag, c.ssm_n_v_head, c.ssm_n_k_head, c.ssm_state, c.n_head, c.head_dim, c.dense_ffn, c.expert_ffn,
                 c.moe_latent, impl->vocab_offset, impl->vocab_offset + impl->local_vocab);
    log_info("model{}: {:.2f} GiB dense on GPU {}, {:.0f} ms ({:.1f} GB/s)", tp_tag, gib(tensor_bytes), device,
             upload_ms, double(tensor_bytes) / (upload_ms * 1e6));
    return Nemochonk(std::move(impl));
}

} // namespace am
