#include "model/nemochonk/nemochonk_internal.h"

#include <optional>
#include <utility>

namespace am {

Nemochonk::Nemochonk(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Nemochonk::Nemochonk(Nemochonk&&) noexcept = default;
Nemochonk& Nemochonk::operator=(Nemochonk&&) noexcept = default;
Nemochonk::~Nemochonk() = default;

const ModelSpec& Nemochonk::spec() const {
    return impl_->spec;
}

const NemochonkConfig& Nemochonk::config() const {
    return impl_->config;
}

const NemochonkWeights& Nemochonk::weights() const {
    return impl_->weights;
}

int Nemochonk::n_layers() const {
    return impl_->config.n_layer;
}

bool Nemochonk::has_mtp() const {
    return impl_->weights.has_mtp;
}

std::span<const MoeLayerDesc> Nemochonk::moe_layers() const {
    return impl_->weights.moe;
}

size_t Nemochonk::dense_bytes() const {
    return impl_->arena->total_bytes() + (impl_->vision ? impl_->vision->vram_bytes() : 0);
}

nemochonk::vision::Model* Nemochonk::vision() {
    return impl_->vision ? &*impl_->vision : nullptr;
}

const nemochonk::vision::Model* Nemochonk::vision() const {
    return impl_->vision ? &*impl_->vision : nullptr;
}

size_t Nemochonk::vision_max_image_tokens() const {
    return impl_->vision ? size_t(impl_->vision->config().max_image_tokens()) : 0;
}

Result<const float*> Nemochonk::encode_image_copy(const vision::Preprocessed& image, float* dst, cudaStream_t stream,
                                                  const TpComm* tp) {
    if (!impl_->vision)
        return make_error("encode_image_copy: no vision projector is loaded on this rank");
    return impl_->vision->encode_image_copy(image, dst, stream, tp);
}

float* Nemochonk::logits_ptr() const {
    return nullptr;
}

namespace {

Error no_forward(const char* what) {
    return make_error("Nemochonk::{}: the forward pass is not available yet", what);
}

} // namespace

Status Nemochonk::reserve(const StepLimits& limits) {
    (void)limits;
    return no_forward("reserve");
}

Status Nemochonk::reserve_elastic(gpu::ChunkPool& pool, const StepLimits& decode_limits,
                                  const StepLimits& max_prefill_limits) {
    (void)pool;
    (void)decode_limits;
    (void)max_prefill_limits;
    return no_forward("reserve_elastic");
}

void Nemochonk::release_elastic() {}

Status Nemochonk::resize_prefill(int max_tokens, bool split) {
    (void)max_tokens;
    (void)split;
    return no_forward("resize_prefill");
}

bool Nemochonk::pipeline_capable(int64_t n_tokens, int64_t min_tokens) const {
    (void)n_tokens;
    (void)min_tokens;
    return false;
}

int64_t Nemochonk::prefill_step_capacity() const {
    return 0;
}

size_t Nemochonk::step_bytes(const StepLimits& limits) const {
    (void)limits;
    return 0;
}

size_t Nemochonk::prefill_chunks_for(int max_tokens, bool split) const {
    (void)max_tokens;
    (void)split;
    return 0;
}

size_t Nemochonk::prefill_chunks_for(const StepLimits& limits, size_t chunk_bytes, bool split) const {
    (void)limits;
    (void)chunk_bytes;
    (void)split;
    return 0;
}

size_t Nemochonk::mapped_prefill_bytes() const {
    return 0;
}

size_t Nemochonk::fixed_step_bytes() const {
    return 0;
}

Result<const float*> Nemochonk::forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                        const char* dump_dir) {
    (void)plan;
    (void)rt;
    (void)stream;
    (void)dump_dir;
    return no_forward("forward");
}

Result<StepShape> Nemochonk::prepare(const StepPlan& plan, const ModelRuntime& rt) {
    (void)plan;
    (void)rt;
    return no_forward("prepare");
}

Result<const float*> Nemochonk::enqueue(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream,
                                        const char* dump_dir) {
    (void)shape;
    (void)rt;
    (void)stream;
    (void)dump_dir;
    return no_forward("enqueue");
}

void Nemochonk::fence_staging(cudaStream_t stream) {
    (void)stream;
}

} // namespace am
