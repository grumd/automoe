#include "base/cpu.h"
#include "model/hy_v4_flash/hy_v4_flash_internal.h"

#include <unordered_map>

namespace am {

using namespace hy_v4_flash_detail;

namespace {

enum class TpShardKind { Full, RowRange, ColRange, VecRange };

struct TpShard {
    TpShardKind kind = TpShardKind::Full;
    int64_t start = 0;
    int64_t count = 0;
};

} // namespace

Result<HyV4Flash> HyV4Flash::load(const GgufModel& model, int device, int page_tokens, KvType kv_type, int tp_rank,
                                  int tp_size) {
    if (tp_size < 1 || tp_rank < 0 || tp_rank >= tp_size)
        return make_error("HyV4Flash::load: invalid tp_rank {} for tp_size {}", tp_rank, tp_size);
    if (tp_size != 1 && tp_size != 2)
        return make_error("HyV4Flash::load: tensor parallelism supports tp_size 1 or 2, got {}", tp_size);

    auto impl = std::make_unique<Impl>();
    impl->device = device;
    impl->tp_rank = tp_rank;
    impl->tp_size = tp_size;
    AM_TRY(impl->config, HyV4FlashConfig::from_gguf(model));
    const HyV4FlashConfig& c = impl->config;
    if (c.indexer_kpool > 0 && page_tokens % c.indexer_kpool != 0)
        return make_error("hy_v4_flash: page_tokens {} must be a multiple of indexer_kpool {}", page_tokens,
                          c.indexer_kpool);
    AM_CHECK(validate_hy_v4_flash_tp_config(c, tp_size));

    AM_TRY(std::vector<DenseWeight*> dense, bind_hy_v4_flash_weights(model, c, impl->weights));

    // Vocab slice (full vocab when tp_size == 1).
    const int64_t base_vocab = c.n_vocab / tp_size;
    const int64_t rem_vocab = c.n_vocab % tp_size;
    impl->local_vocab = base_vocab + (tp_rank < rem_vocab ? 1 : 0);
    impl->vocab_offset = int64_t(tp_rank) * base_vocab + std::min<int64_t>(tp_rank, rem_vocab);

    std::unordered_map<const DenseWeight*, TpShard> shards;
    if (tp_size > 1) {
        const auto row = [&](const DenseWeight& w, int64_t start, int64_t count) -> Status {
            if (count <= 0)
                return make_error("HyV4Flash::load: '{}' has an empty row shard", w.tensor->name);
            shards[&w] = {.kind = TpShardKind::RowRange, .start = start, .count = count};
            return {};
        };
        const auto col = [&](const DenseWeight& w, int64_t start, int64_t count) -> Status {
            if (count <= 0)
                return make_error("HyV4Flash::load: '{}' has an empty column shard", w.tensor->name);
            const QuantInfo* q = quant_info(w.tensor->type);
            if (start % q->block_elems != 0 || count % q->block_elems != 0)
                return make_error("HyV4Flash::load: '{}' column shard [{}, {}) is not aligned to whole {} blocks of "
                                  "{} values",
                                  w.tensor->name, start, start + count, q->name, q->block_elems);
            shards[&w] = {.kind = TpShardKind::ColRange, .start = start, .count = count};
            return {};
        };
        const auto vec = [&](const DenseWeight& w, int64_t start, int64_t count) -> Status {
            if (w.tensor->type != QuantType::F32)
                return make_error("HyV4Flash::load: '{}' has type {}, expected F32 for a sharded vector",
                                  w.tensor->name, quant_info(w.tensor->type)->name);
            if (count <= 0)
                return make_error("HyV4Flash::load: '{}' has an empty vector shard", w.tensor->name);
            shards[&w] = {.kind = TpShardKind::VecRange, .start = start, .count = count};
            return {};
        };

        AM_CHECK(row(impl->weights.global.output, impl->vocab_offset, impl->local_vocab));

        for (int il = 0; il < c.n_layer; ++il) {
            const HyV4FlashLayerConfig& lc = c.layers[size_t(il)];
            const HyV4FlashLayerWeights& lw = impl->weights.layers[size_t(il)];
            const int64_t local_head = lc.n_head / tp_size;

            AM_CHECK(vec(lw.attn_sinks, int64_t(tp_rank) * local_head, local_head));
            AM_CHECK(row(lw.wq_b, int64_t(tp_rank) * local_head * c.head_dim_k, local_head * c.head_dim_k));
            // wk_b [n_nope, kv_lora, n_head] and wv_b [kv_lora, v_mla, n_head] are contiguous by head along dim 2.
            AM_CHECK(row(lw.wk_b, int64_t(tp_rank) * local_head * c.kv_lora_rank, local_head * c.kv_lora_rank));
            AM_CHECK(row(lw.wv_b, int64_t(tp_rank) * local_head * c.head_dim_v, local_head * c.head_dim_v));
            AM_CHECK(row(lw.wqkv_gate, int64_t(tp_rank) * local_head * c.head_dim_v, local_head * c.head_dim_v));
            AM_CHECK(col(lw.wo, int64_t(tp_rank) * local_head * c.head_dim_v, local_head * c.head_dim_v));

            if (il < c.n_layer_dense_lead) {
                const int64_t local_ff = lc.n_ff / tp_size;
                AM_CHECK(row(lw.dense_ffn.gate, int64_t(tp_rank) * local_ff, local_ff));
                AM_CHECK(row(lw.dense_ffn.up, int64_t(tp_rank) * local_ff, local_ff));
                AM_CHECK(col(lw.dense_ffn.down, int64_t(tp_rank) * local_ff, local_ff));
            } else if (c.n_expert_shared > 0) {
                const int64_t local_sh = (int64_t(lc.n_ff_exp) * int64_t(c.n_expert_shared)) / tp_size;
                AM_CHECK(row(lw.moe.gate_shexp, int64_t(tp_rank) * local_sh, local_sh));
                AM_CHECK(row(lw.moe.up_shexp, int64_t(tp_rank) * local_sh, local_sh));
                AM_CHECK(col(lw.moe.down_shexp, int64_t(tp_rank) * local_sh, local_sh));
            }
        }

        // Expert banks are sliced by ExpertStore; validate local-width quant block divisibility before upload.
        for (const MoeLayerDesc& d : impl->weights.moe) {
            if (d.down == nullptr)
                continue;
            const int64_t local_ff_exp = c.layers[size_t(d.layer)].n_ff_exp / tp_size;
            const QuantInfo* q = quant_info(d.down->type);
            if (local_ff_exp % q->block_elems != 0)
                return make_error("HyV4Flash::load: tensor '{}' local expert width {} is not a whole {} block of {} "
                                  "values",
                                  d.down->name, local_ff_exp, q->name, q->block_elems);
        }
    }

    gpu::set_device(device);
    AM_CHECK(kernels::arch_init());

    // Read the 1-element scalar output_hc_scale.weight on host for ihc_head_reduce.
    {
        const TensorInfo& hs = *impl->weights.global.hc_head_scale.tensor;
        std::byte buf[sizeof(float)]{};
        AM_CHECK(read_tensor_range(hs, 0, buf));
        std::memcpy(&impl->hc_head_scale_host, buf, sizeof(float));
    }

    std::vector<DenseArena::Item> items;
    items.reserve(dense.size());
    uint64_t tensor_bytes = 0;
    for (DenseWeight* w : dense) {
        const auto it = shards.find(w);
        const TpShard sh = it != shards.end() ? it->second : TpShard{};
        if (sh.kind == TpShardKind::Full) {
            items.push_back(DenseArena::whole(*w));
        } else {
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
            case TpShardKind::VecRange:
                n_in = sh.count;
                n_out = 1;
                break;
            }
            if (n_in <= 0 || n_out <= 0)
                return make_error("HyV4Flash::load: '{}' has a non-positive local shape {} x {}", w->tensor->name, n_in,
                                  n_out);
            w->n_in = n_in;
            w->n_out = n_out;
            items.push_back(DenseArena::matrix(w->tensor->type, n_in, n_out));
        }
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
    for (size_t i = 0; i < dense.size(); ++i) {
        DenseWeight* w = dense[i];
        const auto it = shards.find(w);
        const TpShard sh = it != shards.end() ? it->second : TpShard{};
        const QuantInfo* qi = quant_info(w->tensor->type);
        const uint64_t full_rb = row_bytes(*qi, w->tensor->ne[0]);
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
            const uint64_t local_rb = row_bytes(*qi, w->n_in);
            const uint64_t col_off = row_bytes(*qi, sh.start);
            for (int64_t r = 0; r < w->n_out; ++r)
                std::memcpy(dst_buf.data() + uint64_t(r) * local_rb, src + uint64_t(r) * full_rb + col_off, local_rb);
            uploader.upload_bytes(arena, i, dst_buf.data());
            break;
        }
        }
        w->data = arena.at(i);
    }
    uploader.finish();
    impl->arena.emplace(std::move(arena));
    const double upload_ms = upload.elapsed_ms();

    if (model.has_mmproj()) {
        AM_TRY(hy_v4_flash::vision::Model projector, hy_v4_flash::vision::Model::load(model, device, tp_rank, tp_size));
        impl->vision.emplace(std::move(projector));
    }

    // Rank 0 reads the Engram table; the loader pairs rank 1 with it via read_step_inputs_from().
    if (const TensorInfo* table = impl->weights.per_layer_tok_embd;
        table != nullptr && c.n_engram_modules() > 0 && tp_rank == 0) {
        const int io_threads = std::max(1, int(detect_cpu().physical_core_cpus.size()));
        AM_TRY(impl->engram_io,
               EngramIo::open(*table, model.files()[size_t(table->file_index)], c, device, io_threads));
        log_info("model: Engram rows: {} modules x {} heads, {} I/O threads", c.n_engram_modules(), c.engram_n_heads(),
                 io_threads);
    }

    impl->spec = c.model_spec(page_tokens, impl->weights.moe, kv_type);

    const std::string tp_tag = tp_size > 1 ? std::format(" [TP {}/{}]", tp_rank, tp_size) : std::string();
    if (tp_rank == 0) {
        log_info("model: hy_v4_flash, {} layers ({} sparse, {} SWA window {}, {} Engram), {} x {} residual streams, "
                 "vocab {}",
                 c.n_layer, c.n_sparse_layers(), c.n_swa_layers(), c.window, c.n_engram_modules(), c.hc_count, c.n_embd,
                 c.n_vocab);
        log_info("model: MLA q_lora {}, kv_lora {}, head_k {}, head_v {}, n_rot {}; {} dense lead, {} routed experts "
                 "(top {}, latent {}, shared {})",
                 c.q_lora_rank, c.kv_lora_rank, c.head_dim_k, c.head_dim_v, c.n_rot, c.n_layer_dense_lead, c.n_expert,
                 c.n_expert_used, c.expert_latent_dim(), c.n_expert_shared);
    }
    if (tp_size > 1)
        log_info("model{}: vocab slice [{}, {})", tp_tag, impl->vocab_offset, impl->vocab_offset + impl->local_vocab);
    log_info("model{}: {:.2f} GiB dense on GPU {}, {:.0f} ms ({:.1f} GB/s)", tp_tag, gib(tensor_bytes), device,
             upload_ms, double(tensor_bytes) / (upload_ms * 1e6));
    return HyV4Flash(std::move(impl));
}

} // namespace am
