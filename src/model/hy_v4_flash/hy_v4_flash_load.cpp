#include "base/cpu.h"
#include "model/hy_v4_flash/hy_v4_flash_internal.h"

namespace am {

using namespace hy_v4_flash_detail;

Result<HyV4Flash> HyV4Flash::load(const GgufModel& model, int device, int page_tokens, KvType kv_type) {
    if (model.has_mmproj())
        return make_error("hy_v4_flash: the vision projector (--mmproj) is not supported yet; load the text model "
                          "alone");
    gpu::set_device(device);
    AM_CHECK(kernels::arch_init());

    auto impl = std::make_unique<Impl>();
    impl->device = device;
    AM_TRY(impl->config, HyV4FlashConfig::from_gguf(model));
    const HyV4FlashConfig& c = impl->config;
    if (c.indexer_kpool > 0 && page_tokens % c.indexer_kpool != 0)
        return make_error("hy_v4_flash: page_tokens {} must be a multiple of indexer_kpool {}", page_tokens,
                          c.indexer_kpool);

    AM_TRY(std::vector<DenseWeight*> dense, bind_hy_v4_flash_weights(model, c, impl->weights));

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
    for (const DenseWeight* w : dense) {
        items.push_back(DenseArena::whole(*w));
        tensor_bytes += items.back().bytes;
    }
    DenseArena arena = DenseArena::plan(items);
    if (Status st = arena.allocate(device); !st)
        return make_error("dense weights need {:.2f} GiB of VRAM on device {}: {}", gib(arena.total_bytes()), device,
                          st.error().message);

    const Stopwatch upload;
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    AM_TRY(DenseUploader uploader, DenseUploader::create(device, arena, stream.get()));
    for (size_t i = 0; i < dense.size(); ++i) {
        AM_CHECK(uploader.upload_range(arena, i, *dense[i]->tensor, 0));
        dense[i]->data = arena.at(i);
    }
    uploader.finish();
    impl->arena.emplace(std::move(arena));
    const double upload_ms = upload.elapsed_ms();

    if (const TensorInfo* table = impl->weights.per_layer_tok_embd; table != nullptr && c.n_engram_modules() > 0) {
        const int io_threads = std::max(1, int(detect_cpu().physical_core_cpus.size()));
        AM_TRY(impl->engram_io,
               EngramIo::open(*table, model.files()[size_t(table->file_index)], c, device, io_threads));
        log_info("model: Engram rows: {} modules x {} heads, {} I/O threads", c.n_engram_modules(), c.engram_n_heads(),
                 io_threads);
    }

    impl->spec = c.model_spec(page_tokens, impl->weights.moe, kv_type);

    log_info("model: hy_v4_flash, {} layers ({} sparse, {} SWA window {}, {} Engram), {} x {} residual streams, vocab "
             "{}",
             c.n_layer, c.n_sparse_layers(), c.n_swa_layers(), c.window, c.n_engram_modules(), c.hc_count, c.n_embd,
             c.n_vocab);
    log_info("model: MLA q_lora {}, kv_lora {}, head_k {}, head_v {}, n_rot {}; {} dense lead, {} routed experts "
             "(top {}, latent {}, shared {})",
             c.q_lora_rank, c.kv_lora_rank, c.head_dim_k, c.head_dim_v, c.n_rot, c.n_layer_dense_lead, c.n_expert,
             c.n_expert_used, c.expert_latent_dim(), c.n_expert_shared);
    log_info("model: {:.2f} GiB dense on GPU {}, {:.0f} ms ({:.1f} GB/s)", gib(tensor_bytes), device, upload_ms,
             double(tensor_bytes) / (upload_ms * 1e6));
    return HyV4Flash(std::move(impl));
}

} // namespace am
