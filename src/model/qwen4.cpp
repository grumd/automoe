#include "model/qwen4.h"

#include "base/log.h"
#include "base/time.h"
#include "gpu/memory.h"
#include "gpu/stream.h"

#include <algorithm>
#include <optional>
#include <utility>

namespace am {

namespace {

constexpr uint64_t kTensorAlign = 256; // every dense tensor starts 256-byte aligned in the arena

double gib(uint64_t bytes) {
    return double(bytes) / double(1ull << 30);
}

} // namespace

struct Qwen4::Impl {
    Qwen4Config config;
    Qwen4Weights weights;
    std::optional<gpu::DeviceBuffer> arena;
};

Result<Qwen4> Qwen4::load(const GgufModel& model, int device) {
    const Stopwatch timer;
    auto impl = std::make_unique<Impl>();
    AM_TRY(impl->config, Qwen4Config::from_gguf(model));
    const Qwen4Config& c = impl->config;
    AM_TRY(std::vector<DenseWeight*> dense, bind_qwen4_weights(model, c, impl->weights));

    std::vector<uint64_t> offsets;
    uint64_t total = 0;
    uint64_t tensor_bytes = 0;
    for (const DenseWeight* w : dense) {
        total = (total + kTensorAlign - 1) / kTensorAlign * kTensorAlign;
        offsets.push_back(total);
        total += w->tensor->bytes;
        tensor_bytes += w->tensor->bytes;
    }
    // The arena keeps binding order and the router is a whole number of alignment units, so each layer's shared scale
    // directly follows its router; checked before anything is allocated.
    const auto offset_of = [&](const DenseWeight& w) {
        return offsets[size_t(std::ranges::find(dense, &w) - dense.begin())];
    };
    for (const LayerWeights& l : impl->weights.layers) {
        const FfnWeights& f = l.ffn;
        if (offset_of(f.shared_scale) != offset_of(f.router) + f.router.tensor->bytes)
            return make_error("'{}' does not directly follow '{}' in VRAM, so they can't be one matmul",
                              f.shared_scale.tensor->name, f.router.tensor->name);
    }

    auto arena = gpu::DeviceBuffer::create(device, total);
    if (!arena)
        return make_error("dense weights need {:.2f} GiB of VRAM on device {}: {}", gib(total), device,
                          arena.error().message);
    impl->arena.emplace(std::move(arena).value());

    // Straight from the mmap: the driver stages pageable memory itself.
    const Stopwatch upload;
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    auto* base = static_cast<std::byte*>(impl->arena->data());
    for (size_t i = 0; i < dense.size(); ++i) {
        gpu::copy_async(base + offsets[i], dense[i]->tensor->data, dense[i]->tensor->bytes, stream);
        dense[i]->data = base + offsets[i];
    }
    stream.sync();
    const double upload_ms = upload.elapsed_ms();

    const auto n_qsa = std::ranges::count(c.layers, MixerKind::Qsa, &LayerConfig::mixer);
    const auto n_ple = std::ranges::count(c.layers, true, &LayerConfig::ple);
    log_info("model: qwen4exp, {} layers ({} GDN, {} QSA, {} PLE){}, {} x {} residual streams, low rank {}, vocab {}",
             c.n_layer, c.n_layer - n_qsa, n_qsa, n_ple, c.has_mtp ? " + MTP (not loaded)" : "", c.hc_count, c.n_embd,
             c.hc_rank, c.n_vocab);
    log_info("model: {} routed experts (top {}, width {}), shared expert width {}, QSA {}/{} heads x {}, GDN {}/{} "
             "heads x {}",
             c.n_expert, c.n_expert_used, c.expert_ffn, c.shared_ffn, c.n_head, c.n_head_kv, c.head_dim, c.ssm_n_v_head,
             c.ssm_n_k_head, c.ssm_state);
    log_info("model: {} dense tensors, {} B ({:.2f} GiB) in VRAM on device {}, uploaded in {:.0f} ms ({:.1f} GB/s); "
             "load {:.0f} ms",
             dense.size(), tensor_bytes, gib(tensor_bytes), device, upload_ms, double(tensor_bytes) / (upload_ms * 1e6),
             timer.elapsed_ms());
    return Qwen4(std::move(impl));
}

Qwen4::Qwen4(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Qwen4::Qwen4(Qwen4&&) noexcept = default;
Qwen4& Qwen4::operator=(Qwen4&&) noexcept = default;
Qwen4::~Qwen4() = default;

const Qwen4Config& Qwen4::config() const {
    return impl_->config;
}

const Qwen4Weights& Qwen4::weights() const {
    return impl_->weights;
}

std::span<const MoeLayerDesc> Qwen4::moe_layers() const {
    return impl_->weights.moe;
}

size_t Qwen4::dense_bytes() const {
    return impl_->arena->bytes();
}

} // namespace am
