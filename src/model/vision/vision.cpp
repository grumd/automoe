#include "model/vision/vision.h"

#include "gpu/memory.h"
#include "gpu/stream.h"

#include <format>
#include <map>
#include <utility>
#include <vector>

namespace am::vision {

namespace {

constexpr uint64_t kTensorAlign = 256; // every vision tensor starts 256-byte aligned in the arena

uint64_t align_up(uint64_t x) {
    return (x + kTensorAlign - 1) / kTensorAlign * kTensorAlign;
}

std::string summarize_types(const std::vector<Weight*>& order) {
    std::map<QuantType, int> counts;
    for (const Weight* w : order)
        ++counts[w->tensor->type];
    std::string s;
    for (const auto& [type, n] : counts)
        s += std::format("{}{} x{}", s.empty() ? "" : ", ", quant_info(type)->name, n);
    return s;
}

} // namespace

struct Model::Impl {
    Impl(Config c, Weights w, std::string p, std::string t, uint64_t bytes, gpu::DeviceBuffer a)
        : config(std::move(c)), weights(std::move(w)), path(std::move(p)), types(std::move(t)), tensor_bytes(bytes),
          arena(std::move(a)) {}

    Config config;
    Weights weights;
    std::string path;
    std::string types;
    uint64_t tensor_bytes = 0;
    gpu::DeviceBuffer arena;
};

Result<Model> Model::load(const GgufModel& model, int device) {
    const int file = model.mmproj_file();
    if (file < 0)
        return make_error("{}: no mmproj companion was opened", model.files().front());
    const std::string path = model.files()[size_t(file)];

    AM_TRY(Config config, Config::from_mmproj(model));
    Weights weights;
    auto bound = bind_vision_weights(model, config, weights);
    if (!bound)
        return make_error("{}: {}", path, bound.error().message);
    std::vector<Weight*>& order = bound.value();

    std::vector<uint64_t> offsets;
    offsets.reserve(order.size());
    uint64_t total = 0;
    uint64_t tensor_bytes = 0;
    for (const Weight* w : order) {
        total = align_up(total);
        offsets.push_back(total);
        total += w->tensor->bytes;
        tensor_bytes += w->tensor->bytes;
    }

    AM_TRY(gpu::DeviceBuffer arena, gpu::DeviceBuffer::create(device, total));
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    auto* base = static_cast<std::byte*>(arena.data());
    for (size_t i = 0; i < order.size(); ++i) {
        gpu::copy_async(base + offsets[i], order[i]->tensor->data, order[i]->tensor->bytes, stream);
        order[i]->data = base + offsets[i];
    }
    stream.sync();

    const std::string types = summarize_types(order);
    auto impl =
        std::make_unique<Impl>(std::move(config), std::move(weights), path, types, tensor_bytes, std::move(arena));
    return Model(std::move(impl));
}

Model::Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;
Model::~Model() = default;

const Config& Model::config() const {
    return impl_->config;
}

const Weights& Model::weights() const {
    return impl_->weights;
}

const std::string& Model::path() const {
    return impl_->path;
}

uint64_t Model::weight_bytes() const {
    return impl_->tensor_bytes;
}

size_t Model::vram_bytes() const {
    return impl_->arena.bytes();
}

const std::string& Model::type_summary() const {
    return impl_->types;
}

} // namespace am::vision
