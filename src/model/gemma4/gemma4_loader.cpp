#include "model/gemma4/gemma4_loader.h"

#include "base/log.h"
#include "base/time.h"
#include "gpu/device.h"
#include "kernels/attention.h"
#include "model/gemma4/gemma4_internal.h"

#include <format>
#include <utility>

namespace am {

namespace {

double gib(uint64_t bytes) {
    return double(bytes) / double(1ull << 30);
}

} // namespace

Result<Gemma4> Gemma4::load(const GgufModel& model, int device, int page_tokens, KvType kv_type) {
    if (model.has_mmproj())
        return make_error("gemma4: the vision projector (--mmproj) is not supported yet; load the text model alone");
    if (kv_type != KvType::F16)
        return make_error("--kv-cache-type {}: gemma4 needs an f16 KV cache for now (its attention reads f16 only)",
                          kv_type_name(kv_type));
    gpu::set_device(device);
    AM_CHECK(kernels::attention_init());

    auto impl = std::make_unique<Impl>();
    impl->device = device;
    AM_TRY(impl->config, Gemma4Config::from_gguf(model));
    const Gemma4Config& c = impl->config;
    AM_TRY(std::vector<DenseWeight*> dense, bind_gemma4_weights(model, c, impl->weights));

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
    for (size_t i = 0; i < dense.size(); ++i) {
        arena.upload(i, dense[i]->tensor->data, stream.get());
        dense[i]->data = arena.at(i);
    }
    stream.sync();
    impl->arena.emplace(std::move(arena));
    const double upload_ms = upload.elapsed_ms();

    ModelSpec& sp = impl->spec;
    sp.arch = model.arch();
    sp.n_vocab = c.n_vocab;
    sp.n_ctx_train = c.n_ctx_train;
    sp.n_embd = c.n_embd;
    sp.page_tokens = page_tokens;
    sp.kv = c.kv_layout(page_tokens, kv_type);
    sp.moe_layers = impl->weights.moe;
    sp.sampling_defaults = sampling_defaults_from_gguf(model);

    log_info("model: gemma4, {} layers ({} sliding window {}, {} global), {} x {} heads, vocab {}, softcap {}",
             c.n_layer, c.n_sliding_layers(), c.window, c.n_global_layers(), c.n_embd, c.n_head, c.n_vocab,
             c.final_logit_softcap);
    log_info("model: attention sliding {} KV heads x {}, global {} KV heads x {}; dense MLP {}, {} routed experts "
             "(top {}, width {})",
             c.sliding.n_head_kv, c.sliding.head_dim, c.global.n_head_kv, c.global.head_dim, c.dense_ffn, c.n_expert,
             c.n_expert_used, c.expert_ffn);
    log_info("model: {:.2f} GiB dense on GPU {}, {:.0f} ms ({:.1f} GB/s)", gib(tensor_bytes), device, upload_ms,
             double(tensor_bytes) / (upload_ms * 1e6));
    return Gemma4(std::move(impl));
}

namespace {

class Gemma4Loader final : public ModelLoader {
public:
    std::string_view arch() const override { return "gemma4"; }

    Result<LoadedModel> load(const GgufModel& gguf, const LoadRequest& req) const override {
        if (!req.drafts.empty())
            return make_error("--spec {}: gemma4 has no drafters of its own (only the engine's ngram)",
                              req.drafts.front().kind);
        if (req.devices.size() != 1)
            return make_error("gemma4 runs on one GPU: tensor parallelism (--tp {}) is not supported yet",
                              req.devices.size());
        AM_TRY(Gemma4 m, Gemma4::load(gguf, req.devices[0], req.page_tokens, req.kv_type));
        LoadedModel out;
        out.ranks.push_back(std::make_unique<Gemma4>(std::move(m)));
        return out;
    }
};

} // namespace

const ModelLoader& gemma4_loader() {
    static const Gemma4Loader loader;
    return loader;
}

} // namespace am
