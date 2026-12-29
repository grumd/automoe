#include "model/qwen4/qwen4_internal.h"

#include "base/cpu.h"

namespace am {

using namespace qwen4_detail;

namespace {

enum class TpShardKind { Full, RowRange, ColRange, GdnQkvz, GdnConv, GdnGate, GdnBetaAlpha, GdnHeadRows, GdnVec, GdnOut };

struct TpShard {
    TpShardKind kind = TpShardKind::Full;
    int64_t start = 0; // row_start or col_start
    int64_t count = 0; // row_count or col_count
};

void copy_tiled_rows(std::byte* dst, const std::byte* src, uint64_t row_b, int64_t src_base_row, int64_t fk,
                     int64_t lk, int64_t v_per_k, int64_t rows_per_head, int tp_rank) {
    const uint64_t tile_b = uint64_t(lk * rows_per_head) * row_b;
    for (int64_t t = 0; t < v_per_k; ++t) {
        const int64_t src_row = src_base_row + (t * fk + int64_t(tp_rank) * lk) * rows_per_head;
        std::memcpy(dst + uint64_t(t) * tile_b, src + uint64_t(src_row) * row_b, tile_b);
    }
}

} // namespace

Result<Qwen4> Qwen4::load(const GgufModel& model, int device, int tp_rank, int tp_size, bool load_mtp,
                          int page_tokens, KvType kv_type) {
    if (tp_size < 1 || tp_rank < 0 || tp_rank >= tp_size)
        return make_error("Qwen4::load: invalid tp_rank {} for tp_size {}", tp_rank, tp_size);
    // Arch kernels' one-time setup, on the device this rank loads on (the vision tower below reads its properties).
    gpu::set_device(device);
    AM_CHECK(kernels::arch_init());
    auto impl = std::make_unique<Impl>();
    impl->device = device;
    impl->tp_rank = tp_rank;
    impl->tp_size = tp_size;
    AM_TRY(impl->config, Qwen4Config::from_gguf(model));
    const Qwen4Config& c = impl->config;
    AM_TRY(std::vector<DenseWeight*> dense, bind_qwen4_weights(model, c, impl->weights, load_mtp));

    for (int il = 0; il < c.n_layer; ++il) {
        const LayerWeights& lw = impl->weights.layers[size_t(il)];
        if (c.layers[size_t(il)].mixer == MixerKind::Gdn && lw.gdn.conv1d.tensor->type != QuantType::F32)
            return make_error("'{}' has type {}, expected F32 for GDN conv1d", lw.gdn.conv1d.tensor->name,
                              quant_info(lw.gdn.conv1d.tensor->type)->name);
        if (c.layers[size_t(il)].ple) {
            const QuantType ple_conv = lw.ple.conv1d.tensor->type;
            if (ple_conv != QuantType::F16 && ple_conv != QuantType::BF16)
                return make_error("'{}' has type {}, expected F16 or BF16 for PLE conv1d", lw.ple.conv1d.tensor->name,
                                  quant_info(ple_conv)->name);
        }
    }

    // Vocab slice (full vocab when tp_size == 1).
    const int64_t base_vocab = c.n_vocab / tp_size;
    const int64_t rem_vocab = c.n_vocab % tp_size;
    impl->local_vocab = base_vocab + (tp_rank < rem_vocab ? 1 : 0);
    impl->vocab_offset = int64_t(tp_rank) * base_vocab + std::min<int64_t>(tp_rank, rem_vocab);

    std::unordered_map<const DenseWeight*, TpShard> shards;
    if (tp_size > 1) {
        const bool has_moe = c.n_expert > 0;
        const bool has_dense = c.dense_ffn > 0;
        if (c.n_head % tp_size != 0 || c.n_head_kv % tp_size != 0 || c.ssm_n_k_head % tp_size != 0 ||
            c.ssm_n_v_head % tp_size != 0 || (has_moe && (c.shared_ffn % tp_size != 0 || c.expert_ffn % tp_size != 0)) ||
            (has_dense && c.dense_ffn % tp_size != 0))
            return make_error("Qwen4::load: model dimensions (QSA {}/{}, GDN {}/{}, shared {}, expert {}, dense {}) "
                              "are not divisible by tp_size {}",
                              c.n_head, c.n_head_kv, c.ssm_n_k_head, c.ssm_n_v_head, c.shared_ffn, c.expert_ffn,
                              c.dense_ffn, tp_size);
        if (c.ssm_n_v_head % c.ssm_n_k_head != 0)
            return make_error("Qwen4::load: ssm_n_v_head {} is not a multiple of ssm_n_k_head {}", c.ssm_n_v_head,
                              c.ssm_n_k_head);

        const int64_t local_q_dim = (int64_t(c.n_head) / tp_size) * c.head_dim;
        const int64_t local_kv_dim = (int64_t(c.n_head_kv) / tp_size) * c.head_dim;
        const int64_t local_shared = int64_t(c.shared_ffn) / tp_size;
        const int64_t local_dense = int64_t(c.dense_ffn) / tp_size;
        const int64_t local_k_dim = (int64_t(c.ssm_n_k_head) / tp_size) * c.ssm_state;

        auto shard_ffn = [&](const LayerWeights& lw) -> Status {
            if (lw.is_moe) {
                const int64_t sbs = quant_info(lw.ffn.shared_down.tensor->type)->block_elems;
                if (local_shared % sbs != 0)
                    return make_error("Qwen4::load: '{}' col width {} is not a multiple of block_size {}",
                                      lw.ffn.shared_down.tensor->name, local_shared, sbs);
                shards[&lw.ffn.shared_gate] = {TpShardKind::RowRange, int64_t(tp_rank) * local_shared, local_shared};
                shards[&lw.ffn.shared_up] = {TpShardKind::RowRange, int64_t(tp_rank) * local_shared, local_shared};
                shards[&lw.ffn.shared_down] = {TpShardKind::ColRange, int64_t(tp_rank) * local_shared, local_shared};
            } else {
                const int64_t dbs = quant_info(lw.dense_ffn.down.tensor->type)->block_elems;
                if (local_dense % dbs != 0)
                    return make_error("Qwen4::load: '{}' col width {} is not a multiple of block_size {}",
                                      lw.dense_ffn.down.tensor->name, local_dense, dbs);
                shards[&lw.dense_ffn.gate] = {TpShardKind::RowRange, int64_t(tp_rank) * local_dense, local_dense};
                shards[&lw.dense_ffn.up] = {TpShardKind::RowRange, int64_t(tp_rank) * local_dense, local_dense};
                shards[&lw.dense_ffn.down] = {TpShardKind::ColRange, int64_t(tp_rank) * local_dense, local_dense};
            }
            return {};
        };

        shards[&impl->weights.global.output] = {TpShardKind::RowRange, impl->vocab_offset, impl->local_vocab};
        for (int il = 0; il < c.n_layer; ++il) {
            const LayerWeights& lw = impl->weights.layers[size_t(il)];
            if (c.layers[size_t(il)].mixer == MixerKind::Gdn) {
                const int64_t bs = quant_info(lw.gdn.out.tensor->type)->block_elems;
                if (local_k_dim % bs != 0)
                    return make_error("Qwen4::load: '{}' tiled col width {} is not a multiple of block_size {}",
                                      lw.gdn.out.tensor->name, local_k_dim, bs);
                if (lw.gdn.qkv_gate.tensor != nullptr) {
                    shards[&lw.gdn.qkv_gate] = {TpShardKind::GdnQkvz, 0, 0};
                } else {
                    shards[&lw.gdn.qkv] = {TpShardKind::GdnConv, 0, 0};
                    shards[&lw.gdn.gate] = {TpShardKind::GdnGate, 0, 0};
                }
                if (lw.gdn.beta_alpha.tensor != nullptr) {
                    shards[&lw.gdn.beta_alpha] = {TpShardKind::GdnBetaAlpha, 0, 0};
                } else {
                    shards[&lw.gdn.beta] = {TpShardKind::GdnHeadRows, 0, 0};
                    shards[&lw.gdn.alpha] = {TpShardKind::GdnHeadRows, 0, 0};
                }
                shards[&lw.gdn.conv1d] = {TpShardKind::GdnConv, 0, 0};
                shards[&lw.gdn.dt_bias] = {TpShardKind::GdnVec, 0, 0};
                shards[&lw.gdn.a] = {TpShardKind::GdnVec, 0, 0};
                shards[&lw.gdn.out] = {TpShardKind::GdnOut, 0, 0};
            } else {
                const int64_t bs = quant_info(lw.qsa.out.tensor->type)->block_elems;
                if (local_q_dim % bs != 0)
                    return make_error("Qwen4::load: '{}' col width {} is not a multiple of block_size {}",
                                      lw.qsa.out.tensor->name, local_q_dim, bs);
                shards[&lw.qsa.q] = {TpShardKind::RowRange, int64_t(tp_rank) * 2 * local_q_dim, 2 * local_q_dim};
                shards[&lw.qsa.k] = {TpShardKind::RowRange, int64_t(tp_rank) * local_kv_dim, local_kv_dim};
                shards[&lw.qsa.v] = {TpShardKind::RowRange, int64_t(tp_rank) * local_kv_dim, local_kv_dim};
                shards[&lw.qsa.out] = {TpShardKind::ColRange, int64_t(tp_rank) * local_q_dim, local_q_dim};
            }
            AM_CHECK(shard_ffn(lw));
        }
        if (impl->weights.has_mtp) {
            const LayerWeights& lw = impl->weights.mtp.layer;
            const int64_t bs = quant_info(lw.qsa.out.tensor->type)->block_elems;
            if (local_q_dim % bs != 0)
                return make_error("Qwen4::load: '{}' col width {} is not a multiple of block_size {}",
                                  lw.qsa.out.tensor->name, local_q_dim, bs);
            shards[&lw.qsa.q] = {TpShardKind::RowRange, int64_t(tp_rank) * 2 * local_q_dim, 2 * local_q_dim};
            shards[&lw.qsa.k] = {TpShardKind::RowRange, int64_t(tp_rank) * local_kv_dim, local_kv_dim};
            shards[&lw.qsa.v] = {TpShardKind::RowRange, int64_t(tp_rank) * local_kv_dim, local_kv_dim};
            shards[&lw.qsa.out] = {TpShardKind::ColRange, int64_t(tp_rank) * local_q_dim, local_q_dim};
            AM_CHECK(shard_ffn(lw));
        }
    }

    const int64_t fk = c.ssm_n_k_head;
    const int64_t fv = c.ssm_n_v_head;
    const int64_t lk = fk / tp_size;
    const int64_t lv = fv / tp_size;
    const int64_t v_per_k = fk > 0 ? fv / fk : 1;
    const int64_t sd = c.ssm_state;

    // Determine sharded dimensions and byte sizes for every dense weight.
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
        case TpShardKind::GdnQkvz:
            n_out = 2 * lk * sd + 2 * lv * sd;
            break;
        case TpShardKind::GdnConv:
            n_out = 2 * lk * sd + lv * sd;
            break;
        case TpShardKind::GdnGate:
            n_out = lv * sd;
            break;
        case TpShardKind::GdnBetaAlpha:
            n_out = 2 * lv;
            break;
        case TpShardKind::GdnHeadRows:
            n_out = lv;
            break;
        case TpShardKind::GdnVec:
            n_in = lv;
            break;
        case TpShardKind::GdnOut:
            n_in = lv * sd;
            break;
        }
        w->n_in = n_in;
        w->n_out = n_out;
        items.push_back(DenseArena::matrix(w->tensor->type, n_in, n_out));
        tensor_bytes += items.back().bytes;
    }
    DenseArena arena = DenseArena::plan(items);

    // The arena keeps binding order and the router is a whole number of alignment units, so each layer's shared scale
    // directly follows its router; checked before anything is allocated.
    const auto offset_of = [&](const DenseWeight& w) {
        return arena.offset(size_t(std::ranges::find(dense, &w) - dense.begin()));
    };
    for (const LayerWeights& l : impl->weights.layers) {
        if (!l.is_moe)
            continue;
        const FfnWeights& f = l.ffn;
        if (offset_of(f.shared_scale) != offset_of(f.router) + f.router.tensor->bytes)
            return make_error("'{}' does not directly follow '{}' in VRAM, so they can't be one matmul",
                              f.shared_scale.tensor->name, f.router.tensor->name);
    }
    if (impl->weights.has_mtp && impl->weights.mtp.layer.is_moe) {
        const FfnWeights& f = impl->weights.mtp.layer.ffn;
        if (offset_of(f.shared_scale) != offset_of(f.router) + f.router.tensor->bytes)
            return make_error("'{}' does not directly follow '{}' in VRAM, so they can't be one matmul",
                              f.shared_scale.tensor->name, f.router.tensor->name);
    }

    if (Status st = arena.allocate(device); !st)
        return make_error("dense weights need {:.2f} GiB of VRAM on device {}: {}", gib(arena.total_bytes()), device,
                          st.error().message);

    // Stream directly via pread + double-buffered pinned staging (no bulk mmap page cache or heap staging bloat).
    const Stopwatch upload;
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    AM_TRY(DenseUploader uploader, DenseUploader::create(device, arena, stream.get()));
    std::vector<std::byte> src_buf;
    std::vector<std::byte> dst_buf;
    for (size_t i = 0; i < dense.size(); ++i) {
        DenseWeight* w = dense[i];
        const auto it = shards.find(w);
        const TpShard sh = it != shards.end() ? it->second : TpShard{};
        const uint64_t full_rb = row_bytes(*quant_info(w->tensor->type), w->tensor->ne[0]);
        const uint64_t local_rb = row_bytes(*quant_info(w->tensor->type), w->n_in);

        if (sh.kind == TpShardKind::Full) {
            AM_CHECK(uploader.upload_range(arena, i, *w->tensor, 0));
        } else if (sh.kind == TpShardKind::RowRange) {
            AM_CHECK(uploader.upload_range(arena, i, *w->tensor, uint64_t(sh.start) * full_rb));
        } else {
            src_buf.resize(size_t(w->tensor->bytes));
            AM_CHECK(read_tensor_range(*w->tensor, 0, src_buf));
            drop_tensor_cache(*w->tensor);
            dst_buf.resize(size_t(arena.item_bytes(i)));
            const std::byte* src = src_buf.data();
            std::byte* dst = dst_buf.data();
            if (sh.kind == TpShardKind::ColRange) {
                const uint64_t col_off = row_bytes(*quant_info(w->tensor->type), sh.start);
                for (int64_t r = 0; r < w->n_out; ++r)
                    std::memcpy(dst + uint64_t(r) * local_rb, src + uint64_t(r) * full_rb + col_off, local_rb);
            } else if (sh.kind == TpShardKind::GdnQkvz || sh.kind == TpShardKind::GdnConv) {
                const uint64_t k_bytes = uint64_t(lk * sd) * full_rb;
                const uint64_t v_bytes = uint64_t(lv * sd) * full_rb;
                std::memcpy(dst, src + uint64_t(int64_t(tp_rank) * lk * sd) * full_rb, k_bytes);
                std::memcpy(dst + k_bytes, src + uint64_t((fk + int64_t(tp_rank) * lk) * sd) * full_rb, k_bytes);
                copy_tiled_rows(dst + 2 * k_bytes, src, full_rb, 2 * fk * sd, fk, lk, v_per_k, sd, tp_rank);
                if (sh.kind == TpShardKind::GdnQkvz) {
                    copy_tiled_rows(dst + 2 * k_bytes + v_bytes, src, full_rb, 2 * fk * sd + fv * sd, fk, lk, v_per_k,
                                    sd, tp_rank);
                }
            } else if (sh.kind == TpShardKind::GdnGate) {
                copy_tiled_rows(dst, src, full_rb, 0, fk, lk, v_per_k, sd, tp_rank);
            } else if (sh.kind == TpShardKind::GdnBetaAlpha) {
                const uint64_t seg_b = uint64_t(lv) * full_rb;
                copy_tiled_rows(dst, src, full_rb, 0, fk, lk, v_per_k, 1, tp_rank);
                copy_tiled_rows(dst + seg_b, src, full_rb, fv, fk, lk, v_per_k, 1, tp_rank);
            } else if (sh.kind == TpShardKind::GdnHeadRows) {
                copy_tiled_rows(dst, src, full_rb, 0, fk, lk, v_per_k, 1, tp_rank);
            } else if (sh.kind == TpShardKind::GdnVec) {
                copy_tiled_rows(dst, src, sizeof(float), 0, fk, lk, v_per_k, 1, tp_rank);
            } else if (sh.kind == TpShardKind::GdnOut) {
                const uint64_t tile_b = row_bytes(*quant_info(w->tensor->type), lk * sd);
                for (int64_t r = 0; r < w->n_out; ++r) {
                    const std::byte* srow = src + uint64_t(r) * full_rb;
                    std::byte* drow = dst + uint64_t(r) * local_rb;
                    for (int64_t t = 0; t < v_per_k; ++t) {
                        const uint64_t src_off =
                            row_bytes(*quant_info(w->tensor->type), (t * fk + int64_t(tp_rank) * lk) * sd);
                        std::memcpy(drow + uint64_t(t) * tile_b, srow + src_off, tile_b);
                    }
                }
            }
            uploader.upload_bytes(arena, i, dst);
        }
        w->data = arena.at(i);
    }
    uploader.finish();
    impl->arena.emplace(std::move(arena));
    const double upload_ms = upload.elapsed_ms();

    if (model.has_mmproj()) {
        AM_TRY(vision::Model projector, vision::Model::load(model, device, tp_rank, tp_size));
        impl->vision.emplace(std::move(projector));
    }

    // Update impl->config to this rank's local dimensions so KV, StateSlots, and step buffers follow automatically.
    if (tp_size > 1) {
        impl->config.n_head /= tp_size;
        impl->config.n_head_kv /= tp_size;
        impl->config.ssm_n_k_head /= tp_size;
        impl->config.ssm_n_v_head /= tp_size;
        impl->config.ssm_inner /= tp_size;
        impl->config.shared_ffn /= tp_size;
        impl->config.expert_ffn /= tp_size;
        impl->config.dense_ffn /= tp_size;
    }

    // Rank 0 reads the PLE rows; the loader pairs the other ranks with it (read_step_inputs_from).
    if (const TensorInfo* table = impl->weights.global.ple_table; table != nullptr && tp_rank == 0) {
        const int io_threads = std::max(1, int(detect_cpu().physical_core_cpus.size()));
        AM_TRY(impl->ple_io, PleIo::open(*table, model.files()[size_t(table->file_index)],
                                         ple_hash_config(impl->config), device, io_threads));
        log_info("model: PLE rows: {} I/O threads", io_threads);
    }

    const Qwen4Config& lc = impl->config;
    const auto n_qsa = std::ranges::count(lc.layers, MixerKind::Qsa, &LayerConfig::mixer);
    const auto n_ple = std::ranges::count(lc.layers, true, &LayerConfig::ple);

    ModelSpec& sp = impl->spec;
    sp.arch = model.arch();
    sp.n_vocab = lc.n_vocab;
    sp.n_ctx_train = lc.n_ctx_train;
    sp.n_embd = lc.n_embd;
    sp.page_tokens = page_tokens;
    sp.kv = {lc.kv_geometry(page_tokens, impl->weights.has_mtp, kv_type)};
    sp.state = lc.state_layout();
    sp.max_select_blocks = lc.index_top_k / lc.index_compress_ratio + 1;
    sp.moe_layers = impl->weights.moe;
    sp.sampling_defaults = sampling_defaults_from_gguf(model);

    const std::string tp_tag = tp_size > 1 ? std::format(" [TP {}/{}]", tp_rank, tp_size) : std::string();
    if (tp_rank == 0) {
        const char* mtp_str = impl->weights.has_mtp ? " + MTP" : (lc.has_mtp ? " + MTP (not loaded)" : "");
        log_info("model: qwen4exp, {} layers ({} GDN, {} QSA, {} PLE){}, {} x {} residual streams, low rank {}, vocab {}",
                 lc.n_layer, lc.n_layer - n_qsa, n_qsa, n_ple, mtp_str, lc.hc_count, lc.n_embd, lc.hc_rank, lc.n_vocab);
        if (impl->vision) {
            const vision::Model& v = *impl->vision;
            log_info("model: vision projector {}, {}, {} blocks, hidden {}, {}, {:.2f} GiB", v.path(),
                     v.config().projector_type, v.config().block_count, v.config().hidden, v.type_summary(),
                     gib(v.weight_bytes()));
        }
    }
    if (lc.n_expert > 0) {
        log_info("model{}: {} routed experts (top {}, local width {}), shared width {}, QSA {}/{} heads x {}, GDN {}/{} "
                 "heads x {}",
                 tp_tag, lc.n_expert, lc.n_expert_used, lc.expert_ffn, lc.shared_ffn, lc.n_head, lc.n_head_kv,
                 lc.head_dim, lc.ssm_n_v_head, lc.ssm_n_k_head, lc.ssm_state);
    } else {
        log_info("model{}: dense FFN (local width {}), QSA {}/{} heads x {}, GDN {}/{} heads x {}",
                 tp_tag, lc.dense_ffn, lc.n_head, lc.n_head_kv, lc.head_dim, lc.ssm_n_v_head, lc.ssm_n_k_head,
                 lc.ssm_state);
    }
    log_info("model{}: {:.2f} GiB dense on GPU {}, {:.0f} ms ({:.1f} GB/s)", tp_tag, gib(tensor_bytes), device,
             upload_ms, double(tensor_bytes) / (upload_ms * 1e6));
    return Qwen4(std::move(impl));
}


} // namespace am
