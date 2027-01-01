#include "model/nemochonk/vision/vision.h"

#include "base/log.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/arch/pixtral_vision.h"
#include "kernels/arch/vision.h"
#include "kernels/kernels.h"
#include "kernels/norm.h"
#include "runtime/tp_comm.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <cuda_fp16.h>
#include <format>
#include <utility>
#include <vector>

namespace am::nemochonk::vision {

namespace {

constexpr size_t kWorkAlign = 256;

double gib(uint64_t bytes) {
    return double(bytes) / double(uint64_t(1) << 30);
}

kernels::WeightView view_of(const Weight& w) {
    return {w.data, w.tensor->type, w.n_in, w.n_out, row_bytes(*quant_info(w.tensor->type), w.n_in)};
}

const float* f32_of(const Weight& w) {
    return static_cast<const float*>(w.data);
}

const float* optional_f32(const Weight& w) {
    return w.tensor != nullptr ? static_cast<const float*>(w.data) : nullptr;
}

struct Work {
    float* raw = nullptr;         // [max_pixels * 3] the preprocessed image, planar RGB
    int32_t* positions = nullptr; // [2 * max_patch_tokens] 2D RoPE: the y plane, then the x plane
    float* x = nullptr;           // [max_patch_tokens, hidden] the residual stream
    float* norm = nullptr;        // [max_patch_tokens, hidden] normed / post-attention scratch
    float* qkv = nullptr;         // [3 * max_patch_tokens, local_hidden] q, then k, then v
    __half* qkv16 = nullptr;      // the same three buffers in F16, the tensor-core attention's input
    float* attn = nullptr;        // [max_patch_tokens, local_hidden] attention output
    float* gate = nullptr;        // [max_patch_tokens, local_ffn] SwiGLU gate
    float* up = nullptr;          // [max_patch_tokens, local_ffn] SwiGLU up / activation
    float* merged = nullptr;      // [max_image_tokens, local_hidden * merge^2] patch-merge input slice
    float* patch_proj = nullptr;  // [max_image_tokens, hidden] patch merger output
    float* adapter = nullptr;     // [max_image_tokens, local_projection] adapter input / GELU output
    float* result = nullptr;      // [max_image_tokens, projection_dim] image embeddings
    void* mm_ws = nullptr;
    size_t mm_ws_bytes = 0;
};

size_t mm_workspace_bytes(const Config& c, const Weights& w) {
    const int64_t max_patch = c.max_patch_tokens();
    const int64_t max_tokens = c.max_image_tokens();
    size_t bytes = 0;
    const auto need = [&](const Weight& weight, int64_t n_tokens) {
        bytes = std::max(bytes, kernels::matmul_workspace_bytes(weight.tensor->type, weight.n_in, n_tokens));
    };
    for (const BlockWeights& b : w.blocks) {
        need(b.attn_q, max_patch);
        need(b.attn_k, max_patch);
        need(b.attn_v, max_patch);
        need(b.attn_out, max_patch);
        need(b.ffn_gate, max_patch);
        need(b.ffn_up, max_patch);
        need(b.ffn_down, max_patch);
    }
    need(w.patch_merger, max_tokens);
    need(w.adapter_in, max_tokens);
    need(w.adapter_out, max_tokens);
    return bytes;
}

// The step buffers share one scratch arena whose tenants have disjoint lifetimes: raw image (patch embed only),
// attention q/k/v/qkv16/out and FFN gate/up (alternate halves of each block), and the post-block merger/adapter
// buffers (two ping-pong regions: merged/adapter and patch_proj/result). x and norm stay separate because they carry
// the residual and normed token rows through every block.
size_t layout_work(std::byte* base, const Config& c, int tp_rank, int tp_size, size_t mm_ws_bytes, Work& out) {
    size_t used = 0;
    const auto take = [&](size_t bytes) -> void* {
        used = (used + kWorkAlign - 1) / kWorkAlign * kWorkAlign;
        void* p = base != nullptr ? base + used : nullptr;
        used += bytes;
        return p;
    };
    const auto take_f32 = [&](int64_t n) { return static_cast<float*>(take(size_t(n) * sizeof(float))); };
    const auto align_up = [](size_t n) { return (n + kWorkAlign - 1) / kWorkAlign * kWorkAlign; };
    const int64_t max_tokens = c.max_image_tokens();
    const int64_t max_patch = c.max_patch_tokens();
    const int64_t hidden = c.hidden;
    const int64_t local_hidden = hidden / tp_size;
    const int64_t local_ffn = am::vision::tp_aligned_slice(c.ffn, tp_rank, tp_size).count;
    const int64_t local_proj = am::vision::tp_aligned_slice(c.projection_dim, tp_rank, tp_size).count;
    const int64_t merge2 = int64_t(c.spatial_merge) * c.spatial_merge;
    const int64_t side = int64_t(c.patch) * c.spatial_merge;
    const int64_t max_pixels = max_tokens * side * side;

    // Shared scratch tenants: offsets within each tenant layout are 256-byte aligned off the scratch base.
    const size_t qkv_bytes = align_up(size_t(3 * max_patch * local_hidden) * sizeof(float));
    const size_t qkv16_bytes = align_up(size_t(3 * max_patch * local_hidden) * sizeof(__half));
    const size_t attn_bytes = align_up(size_t(max_patch * local_hidden) * sizeof(float));
    const size_t attn_total = qkv_bytes + qkv16_bytes + attn_bytes;
    const size_t ffn_one = align_up(size_t(max_patch * local_ffn) * sizeof(float));
    const size_t ffn_total = 2 * ffn_one;
    const size_t raw_bytes = align_up(size_t(max_pixels * 3) * sizeof(float));
    const size_t post_a = align_up(std::max(size_t(max_tokens * local_hidden * merge2) * sizeof(float),
                                            size_t(max_tokens * local_proj) * sizeof(float)));
    const size_t post_b = align_up(std::max(size_t(max_tokens * hidden) * sizeof(float),
                                            size_t(max_tokens * c.projection_dim) * sizeof(float)));
    const size_t scratch_bytes = std::max({attn_total, ffn_total, raw_bytes, post_a + post_b});

    out.x = take_f32(max_patch * hidden);
    out.norm = take_f32(max_patch * hidden);
    out.positions = static_cast<int32_t*>(take(size_t(2 * max_patch) * sizeof(int32_t)));
    auto* const scratch = static_cast<std::byte*>(take(scratch_bytes));
    const auto at = [&](size_t off) { return scratch != nullptr ? scratch + off : nullptr; };

    out.raw = reinterpret_cast<float*>(at(0));
    out.qkv = reinterpret_cast<float*>(at(0));
    out.qkv16 = reinterpret_cast<__half*>(at(qkv_bytes));
    out.attn = reinterpret_cast<float*>(at(qkv_bytes + qkv16_bytes));
    out.gate = reinterpret_cast<float*>(at(0));
    out.up = reinterpret_cast<float*>(at(ffn_one));
    out.merged = reinterpret_cast<float*>(at(0));
    out.adapter = reinterpret_cast<float*>(at(0));
    out.patch_proj = reinterpret_cast<float*>(at(post_a));
    out.result = reinterpret_cast<float*>(at(post_a));
    out.mm_ws_bytes = mm_ws_bytes;
    out.mm_ws = take(mm_ws_bytes);
    return used;
}

} // namespace

struct Model::Impl {
    struct BlockViews {
        kernels::WeightView q, k, v, out, gate, up, down;
    };

    Impl(Config c, Weights w, std::string p, std::string t, uint64_t bytes, int rank, int world,
         DenseArena a, gpu::DeviceBuffer ws, gpu::PinnedBuffer raw, gpu::PinnedBuffer pos)
        : config(std::move(c)), weights(std::move(w)), path(std::move(p)), types(std::move(t)), tensor_bytes(bytes),
          tp_rank(rank), tp_size(world), arena(std::move(a)), workspace(std::move(ws)), raw_host(std::move(raw)),
          pos_host(std::move(pos)) {
        local_hidden = config.hidden / tp_size;
        local_heads = config.n_head / tp_size;
        local_ffn = am::vision::tp_aligned_slice(config.ffn, tp_rank, tp_size).count;
        local_projection = am::vision::tp_aligned_slice(config.projection_dim, tp_rank, tp_size).count;
        const size_t mm_ws = mm_workspace_bytes(config, weights);
        layout_work(static_cast<std::byte*>(workspace.data()), config, tp_rank, tp_size, mm_ws, work);
        views.reserve(weights.blocks.size());
        for (const BlockWeights& b : weights.blocks) {
            views.push_back(BlockViews{view_of(b.attn_q), view_of(b.attn_k), view_of(b.attn_v), view_of(b.attn_out),
                                       view_of(b.ffn_gate), view_of(b.ffn_up), view_of(b.ffn_down)});
        }
        patch = {weights.patch_embd.data,
                 weights.patch_embd.tensor->type,
                 int64_t(config.patch) * config.patch * 3,
                 int64_t(config.hidden),
                 row_bytes(*quant_info(weights.patch_embd.tensor->type),
                           int64_t(config.patch) * config.patch * 3)};
        patch_merger = view_of(weights.patch_merger);
        adapter_in = view_of(weights.adapter_in);
        adapter_out = view_of(weights.adapter_out);
    }

    Config config;
    Weights weights;
    std::string path;
    std::string types;
    uint64_t tensor_bytes = 0;
    int tp_rank = 0;
    int tp_size = 1;
    int64_t local_hidden = 0;
    int64_t local_heads = 0;
    int64_t local_ffn = 0;
    int64_t local_projection = 0;
    DenseArena arena;
    gpu::DeviceBuffer workspace;
    Work work;
    gpu::PinnedBuffer raw_host;
    gpu::PinnedBuffer pos_host;
    std::vector<BlockViews> views;
    kernels::WeightView patch, patch_merger, adapter_in, adapter_out;
};

Result<Model> Model::load(const GgufModel& model, int device, int tp_rank, int tp_size) {
    if (tp_size < 1 || tp_rank < 0 || tp_rank >= tp_size)
        return make_error("vision (nemochonk): invalid TP rank {}/{}", tp_rank, tp_size);
    const int file = model.mmproj_file();
    if (file < 0)
        return make_error("{}: no mmproj companion was opened", model.files().front());
    const std::string path = model.files()[size_t(file)];
    if (!kernels::vision_tc_supported())
        return make_error("{}: the Pixtral vision tower needs a device at SM 8.0 or newer (dense attention runs on "
                          "f16 tensor cores)",
                          path);

    AM_TRY(Config config, Config::from_mmproj(model));
    if (tp_size > 1) {
        const int64_t local_hidden = config.hidden / tp_size;
        const am::vision::TpSlice ffn = am::vision::tp_aligned_slice(config.ffn, tp_rank, tp_size);
        const am::vision::TpSlice proj = am::vision::tp_aligned_slice(config.projection_dim, tp_rank, tp_size);
        if (config.n_head % tp_size != 0 || config.hidden % tp_size != 0 ||
            local_hidden % am::vision::kFloatMatmulAlign != 0 || config.ffn % am::vision::kFloatMatmulAlign != 0 || ffn.count <= 0 ||
            config.projection_dim % am::vision::kFloatMatmulAlign != 0 || proj.count <= 0)
            return make_error("{}: vision dims (heads={}, hidden={}, ffn={}, projection={}) cannot be aligned-sharded "
                              "for tp_size {}",
                              path, config.n_head, config.hidden, config.ffn, config.projection_dim, tp_size);
    }

    AM_TRY(UploadedWeights up, upload_vision_weights(model, config, device, tp_rank, tp_size));

    const size_t mm_ws = mm_workspace_bytes(config, up.weights);
    Work measure;
    const size_t work_bytes = layout_work(nullptr, config, tp_rank, tp_size, mm_ws, measure);
    AM_TRY(gpu::DeviceBuffer workspace, gpu::DeviceBuffer::create(device, work_bytes));
    const int64_t side = int64_t(config.patch) * config.spatial_merge;
    const int64_t max_pixels = int64_t(config.max_image_tokens()) * side * side;
    AM_TRY(gpu::PinnedBuffer raw_host, gpu::PinnedBuffer::create(size_t(max_pixels) * 3 * sizeof(float)));
    AM_TRY(gpu::PinnedBuffer pos_host,
           gpu::PinnedBuffer::create(size_t(2 * config.max_patch_tokens()) * sizeof(int32_t)));

    auto impl = std::make_unique<Impl>(std::move(config), std::move(up.weights), path, std::move(up.type_summary),
                                       up.tensor_bytes, tp_rank, tp_size, std::move(up.arena), std::move(workspace),
                                       std::move(raw_host), std::move(pos_host));

    const Config& c = impl->config;
    const std::string tp_tag = tp_size > 1 ? std::format(" [TP {}/{}]", tp_rank, tp_size) : std::string();
    if (tp_rank == 0) {
        log_info("vision (nemochonk): {}, {} blocks, hidden {}, ffn {}, {} heads x {}, patch {}, merge {}, max image "
                 "size {}, max {} image tokens",
                 impl->path, c.block_count, c.hidden, c.ffn, c.n_head, c.head_dim, c.patch, c.spatial_merge,
                 c.max_image_size, c.max_image_tokens());
    }
    log_info("vision (nemochonk){}: {:.2f} GiB weights in the arena ({} tensor bytes), {:.2f} GiB fixed workspace, "
             "{:.2f} GiB total",
             tp_tag, gib(impl->arena.total_bytes()), impl->tensor_bytes, gib(impl->workspace.bytes()),
             gib(uint64_t(impl->arena.total_bytes()) + impl->workspace.bytes()));
    return Model(std::move(impl));
}

Model::Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;
Model::~Model() = default;

Result<const float*> Model::encode(const am::vision::Preprocessed& image, cudaStream_t stream, const TpComm* tp,
                                  EncodeCapture* capture) {
    const Config& c = impl_->config;
    const Work& w = impl_->work;
    const int tp_rank = impl_->tp_rank;
    const int tp_size = impl_->tp_size;
    if (tp_size > 1 && tp == nullptr)
        return make_error("vision (nemochonk): TP={} projector requires a TpComm", tp_size);
    const int64_t nx = image.grid.nx; // image tokens per side
    const int64_t ny = image.grid.ny;
    if (nx <= 0 || ny <= 0)
        return make_error("vision (nemochonk): encode got an empty {}x{} token grid", nx, ny);
    const int64_t side = int64_t(c.patch) * c.spatial_merge;
    if (image.width != nx * side || image.height != ny * side)
        return make_error("vision (nemochonk): encode got a {}x{} image for a {}x{} grid ({} pixel token sides)",
                          image.width, image.height, nx, ny, side);
    if (image.data.size() != size_t(image.width) * size_t(image.height) * 3)
        return make_error("vision (nemochonk): encode got {} values for a {}x{}x3 planar image", image.data.size(),
                          image.width, image.height);
    const int64_t tokens = nx * ny;
    if (tokens > c.max_image_tokens())
        return make_error("vision (nemochonk): encode got {} image tokens, the fixed workspace covers {}", tokens,
                          c.max_image_tokens());
    const int64_t patch_w = nx * c.spatial_merge;
    const int64_t patch_h = ny * c.spatial_merge;
    const int64_t n_patch = patch_w * patch_h;
    const int64_t hidden = c.hidden;
    const int64_t local_hidden = impl_->local_hidden;
    const int64_t local_heads = impl_->local_heads;
    const int64_t local_ffn = impl_->local_ffn;
    const int64_t local_projection = impl_->local_projection;

    std::memcpy(impl_->raw_host.host(), image.data.data(), image.data.size() * sizeof(float));
    auto* pos_host = static_cast<int32_t*>(impl_->pos_host.host());
    for (int64_t t = 0; t < n_patch; ++t) {
        pos_host[t] = int32_t(t / patch_w);
        pos_host[n_patch + t] = int32_t(t % patch_w);
    }
    const size_t raw_bytes = image.data.size() * sizeof(float);
    gpu::copy_async(w.raw, impl_->raw_host.host(), raw_bytes, stream);
    gpu::copy_async(w.positions, pos_host, size_t(2 * n_patch) * sizeof(int32_t), stream);

    kernels::pixtral_patch_embed(w.raw, impl_->patch, optional_f32(impl_->weights.patch_bias), w.x, patch_w, patch_h,
                                 c.patch, stream);
    kernels::rms_norm(w.x, f32_of(impl_->weights.pre_ln), w.x, n_patch, hidden, 1, c.eps, stream);

    float* q = w.qkv;
    float* k = w.qkv + n_patch * local_hidden;
    float* v = w.qkv + 2 * n_patch * local_hidden;
    __half* q16 = w.qkv16;
    __half* k16 = w.qkv16 + n_patch * local_hidden;
    __half* v16 = w.qkv16 + 2 * n_patch * local_hidden;
    const kernels::Workspace mm_ws{w.mm_ws, w.mm_ws_bytes};

    for (size_t il = 0; il < impl_->views.size(); ++il) {
        const BlockWeights& bw = impl_->weights.blocks[il];
        const Impl::BlockViews& bv = impl_->views[il];

        kernels::rms_norm(w.x, f32_of(bw.ln1_weight), w.norm, n_patch, hidden, 1, c.eps, stream);
        kernels::matmul(bv.q, w.norm, q, n_patch, mm_ws, stream);
        kernels::matmul(bv.k, w.norm, k, n_patch, mm_ws, stream);
        kernels::matmul(bv.v, w.norm, v, n_patch, mm_ws, stream);
        kernels::pixtral_rope_2d(q, w.positions, q, n_patch, local_heads, c.head_dim, c.rope_theta, stream);
        kernels::pixtral_rope_2d(k, w.positions, k, n_patch, local_heads, c.head_dim, c.rope_theta, stream);
        kernels::f32_to_f16(q, q16, n_patch * local_hidden, stream);
        kernels::f32_to_f16(k, k16, n_patch * local_hidden, stream);
        kernels::f32_to_f16(v, v16, n_patch * local_hidden, stream);
        kernels::pixtral_attention_dense_tc(q16, k16, v16, w.attn, n_patch, local_heads, c.head_dim, 0.0f, stream);

        kernels::matmul(bv.out, w.attn, w.norm, n_patch, mm_ws, stream);
        if (tp_size > 1)
            tp->all_reduce_f32(tp_rank, w.norm, n_patch * hidden, stream);
        kernels::add_inplace(w.x, w.norm, n_patch * hidden, stream);

        kernels::rms_norm(w.x, f32_of(bw.ln2_weight), w.norm, n_patch, hidden, 1, c.eps, stream);
        kernels::matmul(bv.gate, w.norm, w.gate, n_patch, mm_ws, stream);
        kernels::matmul(bv.up, w.norm, w.up, n_patch, mm_ws, stream);
        kernels::glu(kernels::GluAct::Silu, w.gate, w.up, w.up, n_patch, local_ffn, stream);
        kernels::matmul(bv.down, w.up, w.norm, n_patch, mm_ws, stream);
        if (tp_size > 1)
            tp->all_reduce_f32(tp_rank, w.norm, n_patch * hidden, stream);
        kernels::add_inplace(w.x, w.norm, n_patch * hidden, stream);
        if (capture != nullptr && capture->layer_out != nullptr && capture->layer_out[il] != nullptr)
            gpu::copy_async(capture->layer_out[il], w.x, size_t(n_patch * hidden) * sizeof(float), stream);
    }

    kernels::rms_norm(w.x, f32_of(impl_->weights.pre_mm_norm), w.norm, n_patch, hidden, 1, c.eps, stream);
    const int64_t feature_begin = int64_t(tp_rank) * local_hidden;
    kernels::pixtral_patch_merge_reorder(w.norm, w.merged, patch_w, patch_h, hidden, feature_begin, local_hidden,
                                         c.spatial_merge, stream);
    kernels::matmul(impl_->patch_merger, w.merged, w.patch_proj, tokens, mm_ws, stream);
    if (tp_size > 1)
        tp->all_reduce_f32(tp_rank, w.patch_proj, tokens * hidden, stream);

    kernels::matmul(impl_->adapter_in, w.patch_proj, w.adapter, tokens, mm_ws, stream);
    if (const float* bias = optional_f32(impl_->weights.adapter_in_bias))
        kernels::add_bias(w.adapter, bias, tokens, local_projection, stream);
    kernels::gelu_tanh(w.adapter, w.adapter, tokens * local_projection, stream);
    kernels::matmul(impl_->adapter_out, w.adapter, w.result, tokens, mm_ws, stream);
    if (tp_size > 1)
        tp->all_reduce_f32(tp_rank, w.result, tokens * c.projection_dim, stream);
    if (const float* bias = optional_f32(impl_->weights.adapter_out_bias))
        kernels::add_bias(w.result, bias, tokens, c.projection_dim, stream);
    return static_cast<const float*>(w.result);
}

Result<const float*> Model::encode_image_copy(const am::vision::Preprocessed& image, float* dst, cudaStream_t stream,
                                              const TpComm* tp) {
    if (image.image_tokens() <= 0)
        return make_error("vision (nemochonk): encode_image_copy got an empty token grid");
    AM_TRY(const float* embeddings, encode(image, stream, tp));
    const size_t n = size_t(image.image_tokens()) * size_t(impl_->config.projection_dim);
    gpu::copy_async(dst, embeddings, n * sizeof(float), stream);
    gpu::sync_stream(stream);
    return dst;
}

const Config& Model::config() const {
    return impl_->config;
}

const Weights& Model::weights() const {
    return impl_->weights;
}

am::vision::PreprocessConfig Model::preprocess_config() const {
    const Config& c = impl_->config;
    am::vision::PreprocessConfig out;
    out.patch = c.patch;
    out.spatial_merge = c.spatial_merge;
    out.target_size_rule = am::vision::TargetSizeRule::LongestEdge;
    out.min_pixels = 0;
    out.max_pixels = 0;
    out.longest_edge = c.max_image_size;
    out.mean = c.image_mean;
    out.std = c.image_std;
    out.resize_filter = am::vision::ResizeFilter::FloatBicubic;
    return out;
}

am::vision::PromptSpec Model::prompt_spec() const {
    return {.layout = am::vision::PromptLayout::RowsBreakEnd,
            .start_token = {},
            .image_token = "[IMG]",
            .break_token = "[IMG_BREAK]",
            .end_token = "[IMG_END]",
            .mrope = false};
}

const std::string& Model::path() const {
    return impl_->path;
}

uint64_t Model::weight_bytes() const {
    return impl_->tensor_bytes;
}

size_t Model::workspace_bytes() const {
    return impl_->workspace.bytes();
}

size_t Model::vram_bytes() const {
    return impl_->arena.total_bytes() + impl_->workspace.bytes();
}

const std::string& Model::type_summary() const {
    return impl_->types;
}

} // namespace am::nemochonk::vision
