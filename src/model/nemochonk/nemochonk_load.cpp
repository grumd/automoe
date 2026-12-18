#include "base/log.h"
#include "base/time.h"
#include "gpu/device.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/kernels.h"
#include "model/nemochonk/nemochonk_internal.h"

#include <format>
#include <optional>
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

} // namespace

Result<Nemochonk> Nemochonk::load(const GgufModel& model, int device, int tp_rank, int tp_size, bool load_mtp,
                                  int page_tokens, KvType kv_type, const GgufModel* mtp_draft) {
    if (tp_size < 1 || tp_rank < 0 || tp_rank >= tp_size)
        return make_error("Nemochonk::load: invalid tp_rank {} for tp_size {}", tp_rank, tp_size);
    if (tp_size != 1)
        return make_error("Nemochonk::load: tensor parallelism (tp_size {}) is not supported yet", tp_size);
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

    gpu::set_device(device);
    AM_CHECK(kernels::arch_init());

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
    std::vector<float> diag;
    if (c.n_layer > 0) {
        const size_t width = size_t(c.n_stream);
        diag.resize(size_t(c.n_layer) * 2 * width);
        for (int il = 0; il < c.n_layer; ++il) {
            const NemochonkLayerWeights& lw = impl->weights.layers[size_t(il)];
            const auto* attn = lw.hc_attn_mix.tensor != nullptr
                                   ? reinterpret_cast<const float*>(lw.hc_attn_mix.tensor->data)
                                   : nullptr;
            const auto* ffn =
                lw.hc_ffn_mix.tensor != nullptr ? reinterpret_cast<const float*>(lw.hc_ffn_mix.tensor->data) : nullptr;
            float* dst = diag.data() + size_t(il) * 2 * width;
            for (size_t s = 0; s < width; ++s) {
                dst[s] = attn != nullptr ? attn[s * width + s] : 0.0f;
                dst[width + s] = ffn != nullptr ? ffn[s * width + s] : 0.0f;
            }
        }
        AM_TRY(gpu::DeviceBuffer buf, gpu::DeviceBuffer::create(device, diag.size() * sizeof(float)));
        gpu::copy_async(buf.data(), diag.data(), diag.size() * sizeof(float), stream.get());
        impl->hc_diag.emplace(std::move(buf));
    }
    stream.sync();
    impl->arena.emplace(std::move(arena));
    const double upload_ms = upload.elapsed_ms();

    if (model.has_mmproj()) {
        AM_TRY(nemochonk::vision::Model projector, nemochonk::vision::Model::load(model, device, tp_rank, tp_size));
        impl->vision.emplace(std::move(projector));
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
    sp.moe_layers = w.moe;
    sp.sampling_defaults = sampling_defaults_from_gguf(model);

    if (tp_rank == 0) {
        const char* mtp_str = w.has_mtp ? " + MTP" : (c.has_mtp ? " + MTP (not loaded)" : "");
        log_info("model: nemochonk, {} layers ({} GDP, {} sparse MQA; {} dense FFN, {} MoE, {} GDP-only){}, {} x {} "
                 "residual streams, vocab {}, context {}",
                 c.n_layer, c.n_gdp_layers(), c.n_sparse_layers(), c.n_dense_ffn_layers(), c.n_moe_ffn_layers(),
                 c.n_gdp_only_layers(), mtp_str, c.n_stream, c.n_embd, c.n_vocab, c.n_ctx_train);
        log_info(
            "model: {} routed experts (top {}, latent {}, width {}), scale {:.2f}, router bias space {}; sparse MQA "
            "{} heads x {}, {} KV head, indexer {} x {} top {}, GDP {} heads x {} / value {}, conv {}",
            c.n_expert, c.n_expert_used, c.moe_latent, c.expert_ffn, c.expert_scale,
            c.router_bias_space == kernels::RouterBiasSpace::Score ? "score" : "logit", c.n_head, c.head_dim,
            c.n_head_kv, c.index_n_head, c.index_head_dim, c.index_top_k, c.ssm_n_v_head, c.ssm_state,
            c.gdp_value_dim(), c.ssm_conv_kernel);
        if (impl->vision) {
            const nemochonk::vision::Model& v = *impl->vision;
            log_info("model: vision projector {}, {}, {} blocks, hidden {}, {}, {:.2f} GiB", v.path(),
                     v.config().projector_type, v.config().block_count, v.config().hidden, v.type_summary(),
                     gib(v.weight_bytes()));
        }
    }
    log_info("model: {:.2f} GiB dense on GPU {}, {:.0f} ms ({:.1f} GB/s)", gib(tensor_bytes), device, upload_ms,
             double(tensor_bytes) / (upload_ms * 1e6));
    return Nemochonk(std::move(impl));
}

} // namespace am
