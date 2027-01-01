#include "model/hy_v4_flash/vision/vision.h"

#include "base/log.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/arch/hy_v4_vision.h"
#include "kernels/arch/pixtral_vision.h"
#include "kernels/arch/vision.h"
#include "kernels/kernels.h"
#include "kernels/norm.h"
#include "runtime/tp_comm.h"

#include <algorithm>
#include <cstring>
#include <cuda_fp16.h>
#include <format>
#include <utility>
#include <vector>

namespace am::hy_v4_flash::vision {

namespace {

constexpr size_t kWorkAlign = 256;

double gib(uint64_t bytes) {
    return double(bytes) / double(uint64_t(1) << 30);
}

kernels::WeightView view_of(const Weight& w) {
    return {w.data, w.tensor->type, w.n_in, w.n_out, row_bytes(*quant_info(w.tensor->type), w.n_in)};
}

kernels::WeightView rows_of(const kernels::WeightView& v, int64_t first, int64_t n_rows) {
    kernels::WeightView r = v;
    r.data = static_cast<const std::byte*>(v.data) + uint64_t(first) * v.row_bytes;
    r.n_out = n_rows;
    return r;
}

const float* f32_of(const Weight& w) {
    return static_cast<const float*>(w.data);
}

const float* optional_f32(const Weight& w) {
    return w.tensor != nullptr ? static_cast<const float*>(w.data) : nullptr;
}

struct Work {
    float* raw = nullptr;      // [max_pixels * 3] planar RGB image
    float* x = nullptr;        // [max_patch_tokens, hidden] residual stream
    float* norm = nullptr;     // [max_patch_tokens, hidden] normed / scratch
    float* qkv = nullptr;      // [3 * max_patch_tokens, local_hidden]
    __half* qkv16 = nullptr;   // [3 * max_patch_tokens, local_hidden] F16 for TC attention
    float* attn = nullptr;     // [max_patch_tokens, local_hidden]
    float* up = nullptr;       // [max_patch_tokens, local_ffn]
    float* merged = nullptr;   // [max_merged_tokens, hidden * merge^2]
    float* proj_mid = nullptr; // [max_merged_tokens, local_oc_mid]
    float* proj_out = nullptr; // [max_merged_tokens, projection_dim]
    float* result = nullptr;   // [max_output_tokens, projection_dim]
    void* mm_ws = nullptr;
    size_t mm_ws_bytes = 0;
};

size_t mm_workspace_bytes(const Config& c, const Weights& w) {
    const int64_t max_patch = c.max_patch_tokens();
    const int64_t max_merged = c.max_merged_tokens();
    size_t bytes = 0;
    const auto need = [&](const Weight& weight, int64_t n_tokens) {
        bytes = std::max(bytes, kernels::matmul_workspace_bytes(weight.tensor->type, weight.n_in, n_tokens));
    };
    for (const BlockWeights& b : w.blocks) {
        if (b.fused_qkv) {
            need(b.attn_qkv_weight, max_patch);
        } else {
            need(b.attn_q_weight, max_patch);
            need(b.attn_k_weight, max_patch);
            need(b.attn_v_weight, max_patch);
        }
        need(b.attn_out_weight, max_patch);
        need(b.ffn_up_weight, max_patch);
        need(b.ffn_down_weight, max_patch);
    }
    need(w.mm0_weight, max_merged);
    need(w.mm2_weight, max_merged);
    return bytes;
}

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

    const int64_t max_merged = c.max_merged_tokens();
    const int64_t max_patch = c.max_patch_tokens();
    const int64_t max_output = c.max_output_tokens();
    const int64_t hidden = c.hidden;
    const int64_t local_hidden = hidden / tp_size;
    const int64_t local_ffn = am::vision::tp_aligned_slice(c.ffn, tp_rank, tp_size).count;
    const int64_t local_oc = am::vision::tp_aligned_slice(c.oc_mid, tp_rank, tp_size).count;
    const int64_t merge2 = int64_t(c.spatial_merge) * c.spatial_merge;
    const int64_t side = int64_t(c.patch) * c.spatial_merge;
    const int64_t max_pixels = max_merged * side * side;

    const size_t raw_bytes = align_up(size_t(max_pixels * 3) * sizeof(float));
    const size_t qkv_bytes = align_up(size_t(3 * max_patch * local_hidden) * sizeof(float));
    const size_t qkv16_bytes = align_up(size_t(3 * max_patch * local_hidden) * sizeof(__half));
    const size_t attn_bytes = align_up(size_t(max_patch * local_hidden) * sizeof(float));
    const size_t attn_total = qkv_bytes + qkv16_bytes + attn_bytes;
    const size_t ffn_total = align_up(size_t(max_patch * local_ffn) * sizeof(float));

    // Post-ViT projector ping-pong: merged/proj_out at offset 0, proj_mid at post_a.
    const size_t post_a = align_up(std::max(size_t(max_merged * hidden * merge2) * sizeof(float),
                                            size_t(max_merged * c.projection_dim) * sizeof(float)));
    const size_t post_b = align_up(size_t(max_merged * local_oc) * sizeof(float));
    const size_t scratch_bytes = std::max({raw_bytes, attn_total, ffn_total, post_a + post_b});

    out.x = take_f32(max_patch * hidden);
    out.norm = take_f32(max_patch * hidden);
    out.result = take_f32(max_output * c.projection_dim);
    auto* const scratch = static_cast<std::byte*>(take(scratch_bytes));
    const auto at = [&](size_t off) { return scratch != nullptr ? scratch + off : nullptr; };

    out.raw = reinterpret_cast<float*>(at(0));
    out.qkv = reinterpret_cast<float*>(at(0));
    out.qkv16 = reinterpret_cast<__half*>(at(qkv_bytes));
    out.attn = reinterpret_cast<float*>(at(qkv_bytes + qkv16_bytes));
    out.up = reinterpret_cast<float*>(at(0));
    out.merged = reinterpret_cast<float*>(at(0));
    out.proj_out = reinterpret_cast<float*>(at(0));
    out.proj_mid = reinterpret_cast<float*>(at(post_a));
    out.mm_ws_bytes = mm_ws_bytes;
    out.mm_ws = take(mm_ws_bytes);
    return used;
}

} // namespace

struct Model::Impl {
    struct BlockViews {
        kernels::WeightView q, k, v, out, ffn_up, ffn_down;
    };

    Impl(Config c, Weights w, std::string p, std::string t, uint64_t bytes, int rank, int world, DenseArena a,
         gpu::DeviceBuffer ws, gpu::PinnedBuffer raw)
        : config(std::move(c)), weights(std::move(w)), path(std::move(p)), types(std::move(t)), tensor_bytes(bytes),
          tp_rank(rank), tp_size(world), arena(std::move(a)), workspace(std::move(ws)), raw_host(std::move(raw)) {
        local_hidden = config.hidden / tp_size;
        local_heads = config.n_head / tp_size;
        local_ffn = am::vision::tp_aligned_slice(config.ffn, tp_rank, tp_size).count;
        local_oc_mid = am::vision::tp_aligned_slice(config.oc_mid, tp_rank, tp_size).count;
        const size_t mm_ws = mm_workspace_bytes(config, weights);
        layout_work(static_cast<std::byte*>(workspace.data()), config, tp_rank, tp_size, mm_ws, work);
        views.reserve(weights.blocks.size());
        for (const BlockWeights& b : weights.blocks) {
            if (b.fused_qkv) {
                const kernels::WeightView qkv = view_of(b.attn_qkv_weight);
                views.push_back(BlockViews{rows_of(qkv, 0, local_hidden), rows_of(qkv, local_hidden, local_hidden),
                                           rows_of(qkv, 2 * local_hidden, local_hidden), view_of(b.attn_out_weight),
                                           view_of(b.ffn_up_weight), view_of(b.ffn_down_weight)});
            } else {
                views.push_back(BlockViews{view_of(b.attn_q_weight), view_of(b.attn_k_weight), view_of(b.attn_v_weight),
                                           view_of(b.attn_out_weight), view_of(b.ffn_up_weight),
                                           view_of(b.ffn_down_weight)});
            }
        }
        patch = {weights.patch_embd.data, weights.patch_embd.tensor->type, int64_t(config.patch) * config.patch * 3,
                 int64_t(config.hidden),
                 row_bytes(*quant_info(weights.patch_embd.tensor->type), int64_t(config.patch) * config.patch * 3)};
        mm0 = view_of(weights.mm0_weight);
        mm2 = view_of(weights.mm2_weight);
    }

    Config config;
    Weights weights;
    std::string path;
    std::string types;
    std::string start_token;
    std::string image_token;
    std::string end_token;
    uint64_t tensor_bytes = 0;
    int tp_rank = 0;
    int tp_size = 1;
    int64_t local_hidden = 0;
    int64_t local_heads = 0;
    int64_t local_ffn = 0;
    int64_t local_oc_mid = 0;
    DenseArena arena;
    gpu::DeviceBuffer workspace;
    Work work;
    gpu::PinnedBuffer raw_host;
    std::vector<BlockViews> views;
    kernels::WeightView patch, mm0, mm2;
};

Result<Model> Model::load(const GgufModel& model, int device, int tp_rank, int tp_size) {
    if (tp_size < 1 || tp_rank < 0 || tp_rank >= tp_size)
        return make_error("vision (hy_v4_flash): invalid TP rank {}/{}", tp_rank, tp_size);
    const int file = model.mmproj_file();
    if (file < 0)
        return make_error("{}: no mmproj companion was opened", model.files().front());
    const std::string path = model.files()[size_t(file)];
    if (!kernels::vision_tc_supported())
        return make_error("{}: the Hy4.1-flash vision tower needs a device at SM 8.0 or newer (dense attention runs "
                          "on f16 tensor cores)",
                          path);

    AM_TRY(Config config, Config::from_mmproj(model));
    if (tp_size > 1) {
        const int64_t local_hidden = config.hidden / tp_size;
        const am::vision::TpSlice ffn = am::vision::tp_aligned_slice(config.ffn, tp_rank, tp_size);
        const am::vision::TpSlice oc = am::vision::tp_aligned_slice(config.oc_mid, tp_rank, tp_size);
        if (config.n_head % tp_size != 0 || config.hidden % tp_size != 0 ||
            local_hidden % am::vision::kFloatMatmulAlign != 0 || config.ffn % am::vision::kFloatMatmulAlign != 0 ||
            ffn.count <= 0 || config.oc_mid % am::vision::kFloatMatmulAlign != 0 || oc.count <= 0)
            return make_error("{}: vision dims (heads={}, hidden={}, ffn={}, oc_mid={}) cannot be aligned-sharded for "
                              "tp_size {}",
                              path, config.n_head, config.hidden, config.ffn, config.oc_mid, tp_size);
    }

    AM_TRY(UploadedWeights up, upload_vision_weights(model, config, device, tp_rank, tp_size));

    const size_t mm_ws = mm_workspace_bytes(config, up.weights);
    Work measure;
    const size_t work_bytes = layout_work(nullptr, config, tp_rank, tp_size, mm_ws, measure);
    AM_TRY(gpu::DeviceBuffer workspace, gpu::DeviceBuffer::create(device, work_bytes));
    const int64_t side = int64_t(config.patch) * config.spatial_merge;
    const int64_t max_pixels = int64_t(config.max_merged_tokens()) * side * side;
    AM_TRY(gpu::PinnedBuffer raw_host, gpu::PinnedBuffer::create(size_t(max_pixels) * 3 * sizeof(float)));

    auto impl = std::make_unique<Impl>(std::move(config), std::move(up.weights), path, std::move(up.type_summary),
                                       up.tensor_bytes, tp_rank, tp_size, std::move(up.arena), std::move(workspace),
                                       std::move(raw_host));

    // Detect checkpoint-specific HYTK suffix (e.g. ":opensource" or ":6124c78e") from tokenizer vocabulary.
    std::string hytk = ":opensource";
    if (auto toks = model.strs("tokenizer.ggml.tokens"); toks) {
        constexpr std::string_view kPrefix = "<\xef\xbd\x9c" "hy_image\xe2\x96\x81start";
        constexpr std::string_view kSuffix = "\xef\xbd\x9c>";
        for (const std::string_view tok : toks.value()) {
            if (tok.size() >= kPrefix.size() + kSuffix.size() && tok.starts_with(kPrefix) && tok.ends_with(kSuffix)) {
                hytk = std::string(tok.substr(kPrefix.size(), tok.size() - kPrefix.size() - kSuffix.size()));
                break;
            }
        }
    }
    impl->start_token = std::format("<\xef\xbd\x9c" "hy_image\xe2\x96\x81start{}\xef\xbd\x9c>", hytk);
    impl->image_token = std::format("<\xef\xbd\x9c" "hy_image\xe2\x96\x81pad{}\xef\xbd\x9c>", hytk);
    impl->end_token = std::format("<\xef\xbd\x9c" "hy_image\xe2\x96\x81" "end{}\xef\xbd\x9c>", hytk);

    const Config& c = impl->config;
    const std::string tp_tag = tp_size > 1 ? std::format(" [TP {}/{}]", tp_rank, tp_size) : std::string();
    if (tp_rank == 0) {
        log_info("vision (hy_v4_flash): {}, {} blocks, hidden {}, ffn {}, {} heads x {}, patch {}, merge {}, {}x{} "
                 "pos grid, oc_mid {}, max {} output tokens",
                 impl->path, c.block_count, c.hidden, c.ffn, c.n_head, c.head_dim, c.patch, c.spatial_merge, c.n_grid,
                 c.n_grid, c.oc_mid, c.max_output_tokens());
    }
    log_info("vision (hy_v4_flash){}: {:.2f} GiB weights in the arena ({} tensor bytes), {:.2f} GiB fixed workspace, "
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
        return make_error("vision (hy_v4_flash): TP={} projector requires a TpComm", tp_size);
    const int64_t side = int64_t(c.patch) * c.spatial_merge;
    if (image.width <= 0 || image.height <= 0 || image.width % side != 0 || image.height % side != 0)
        return make_error("vision (hy_v4_flash): encode got a {}x{} image, must be positive multiples of {}",
                          image.width, image.height, side);
    const int64_t ow = image.width / side;
    const int64_t oh = image.height / side;
    if (image.grid.nx != ow + 1 || image.grid.ny != oh)
        return make_error("vision (hy_v4_flash): encode got {}x{} grid for {}x{} image, expected {}x{}", image.grid.nx,
                          image.grid.ny, image.width, image.height, ow + 1, oh);
    if (image.data.size() != size_t(image.width) * size_t(image.height) * 3)
        return make_error("vision (hy_v4_flash): encode got {} values for a {}x{}x3 planar image", image.data.size(),
                          image.width, image.height);
    const int64_t n_merged = ow * oh;
    const int64_t n_out_tokens = (ow + 1) * oh;
    if (n_merged > c.max_merged_tokens() || n_out_tokens > c.max_output_tokens())
        return make_error("vision (hy_v4_flash): encode got {} merged ({} output) tokens, workspace covers {} ({})",
                          n_merged, n_out_tokens, c.max_merged_tokens(), c.max_output_tokens());

    const int64_t pw = ow * c.spatial_merge;
    const int64_t ph = oh * c.spatial_merge;
    const int64_t n_patch = pw * ph;
    const int64_t hidden = c.hidden;
    const int64_t local_hidden = impl_->local_hidden;
    const int64_t local_heads = impl_->local_heads;
    const int64_t local_ffn = impl_->local_ffn;
    const int64_t local_oc = impl_->local_oc_mid;

    std::memcpy(impl_->raw_host.host(), image.data.data(), image.data.size() * sizeof(float));
    gpu::copy_async(w.raw, impl_->raw_host.host(), image.data.size() * sizeof(float), stream);

    kernels::pixtral_patch_embed(w.raw, impl_->patch, optional_f32(impl_->weights.patch_bias), w.x, pw, ph, c.patch,
                                 stream);
    kernels::hy_v4_pos_embed_resize(f32_of(impl_->weights.position_embd), c.n_grid, hidden, ph, pw, w.x,
                                    /*add_inplace=*/true, stream);
    if (impl_->weights.pre_ln_weight.tensor != nullptr)
        kernels::layer_norm(w.x, f32_of(impl_->weights.pre_ln_weight), optional_f32(impl_->weights.pre_ln_bias), w.x,
                            n_patch, hidden, c.eps, stream);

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

        kernels::layer_norm(w.x, f32_of(bw.ln1_weight), optional_f32(bw.ln1_bias), w.norm, n_patch, hidden, c.eps,
                            stream);
        kernels::matmul(bv.q, w.norm, q, n_patch, mm_ws, stream);
        kernels::matmul(bv.k, w.norm, k, n_patch, mm_ws, stream);
        kernels::matmul(bv.v, w.norm, v, n_patch, mm_ws, stream);
        if (bw.fused_qkv) {
            if (const float* qb = optional_f32(bw.attn_qkv_bias)) {
                kernels::add_bias(q, qb, n_patch, local_hidden, stream);
                kernels::add_bias(k, qb + local_hidden, n_patch, local_hidden, stream);
                kernels::add_bias(v, qb + 2 * local_hidden, n_patch, local_hidden, stream);
            }
        } else {
            if (const float* qb = optional_f32(bw.attn_q_bias))
                kernels::add_bias(q, qb, n_patch, local_hidden, stream);
            if (const float* kb = optional_f32(bw.attn_k_bias))
                kernels::add_bias(k, kb, n_patch, local_hidden, stream);
            if (const float* vb = optional_f32(bw.attn_v_bias))
                kernels::add_bias(v, vb, n_patch, local_hidden, stream);
        }

        kernels::f32_to_f16(q, q16, n_patch * local_hidden, stream);
        kernels::f32_to_f16(k, k16, n_patch * local_hidden, stream);
        kernels::f32_to_f16(v, v16, n_patch * local_hidden, stream);
        kernels::attention_dense_tc(q16, k16, v16, w.attn, n_patch, local_heads, c.head_dim, 0.0f, stream);

        kernels::matmul(bv.out, w.attn, w.norm, n_patch, mm_ws, stream);
        if (tp_size > 1)
            tp->all_reduce_f32(tp_rank, w.norm, n_patch * hidden, stream);
        if (const float* ob = optional_f32(bw.attn_out_bias))
            kernels::add_bias(w.norm, ob, n_patch, hidden, stream);
        kernels::add_inplace(w.x, w.norm, n_patch * hidden, stream);

        kernels::layer_norm(w.x, f32_of(bw.ln2_weight), optional_f32(bw.ln2_bias), w.norm, n_patch, hidden, c.eps,
                            stream);
        kernels::matmul(bv.ffn_up, w.norm, w.up, n_patch, mm_ws, stream);
        if (const float* ub = optional_f32(bw.ffn_up_bias))
            kernels::add_bias(w.up, ub, n_patch, local_ffn, stream);
        kernels::gelu_tanh(w.up, w.up, n_patch * local_ffn, stream);
        kernels::matmul(bv.ffn_down, w.up, w.norm, n_patch, mm_ws, stream);
        if (tp_size > 1)
            tp->all_reduce_f32(tp_rank, w.norm, n_patch * hidden, stream);
        if (const float* db = optional_f32(bw.ffn_down_bias))
            kernels::add_bias(w.norm, db, n_patch, hidden, stream);
        kernels::add_inplace(w.x, w.norm, n_patch * hidden, stream);

        if (capture != nullptr && capture->layer_out != nullptr && capture->layer_out[il] != nullptr)
            gpu::copy_async(capture->layer_out[il], w.x, size_t(n_patch * hidden) * sizeof(float), stream);
    }

    if (impl_->weights.post_ln_weight.tensor != nullptr)
        kernels::layer_norm(w.x, f32_of(impl_->weights.post_ln_weight), optional_f32(impl_->weights.post_ln_bias), w.x,
                            n_patch, hidden, c.eps, stream);

    kernels::rms_norm(w.x, f32_of(impl_->weights.mm_pre_norm), w.norm, n_patch, hidden, 1, c.eps, stream);
    kernels::hy_v4_conv2x2_gather(w.norm, w.merged, ph, pw, hidden, c.spatial_merge, stream);
    kernels::matmul(impl_->mm0, w.merged, w.proj_mid, n_merged, mm_ws, stream);
    if (const float* b = optional_f32(impl_->weights.mm0_bias))
        kernels::add_bias(w.proj_mid, b, n_merged, local_oc, stream);
    kernels::hy_v4_gelu_erf(w.proj_mid, w.proj_mid, n_merged * local_oc, stream);
    kernels::matmul(impl_->mm2, w.proj_mid, w.proj_out, n_merged, mm_ws, stream);
    if (tp_size > 1)
        tp->all_reduce_f32(tp_rank, w.proj_out, n_merged * c.projection_dim, stream);
    if (const float* b = optional_f32(impl_->weights.mm2_bias))
        kernels::add_bias(w.proj_out, b, n_merged, c.projection_dim, stream);
    kernels::hy_v4_append_newline(w.proj_out, f32_of(impl_->weights.image_newline), w.result, oh, ow, c.projection_dim,
                                  stream);
    return static_cast<const float*>(w.result);
}

Result<const float*> Model::encode_image_copy(const am::vision::Preprocessed& image, float* dst, cudaStream_t stream,
                                              const TpComm* tp) {
    if (image.image_tokens() <= 0)
        return make_error("vision (hy_v4_flash): encode_image_copy got an empty token grid");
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
    out.target_size_rule = am::vision::TargetSizeRule::SmartResize;
    out.min_pixels = c.min_pixels;
    out.max_pixels = c.max_pixels;
    out.mean = c.image_mean;
    out.std = c.image_std;
    out.resize_filter = am::vision::ResizeFilter::PillowBicubic;
    out.extra_cols_per_row = 1;
    return out;
}

am::vision::PromptSpec Model::prompt_spec() const {
    return {.layout = am::vision::PromptLayout::StartPadsEnd,
            .start_token = impl_->start_token,
            .image_token = impl_->image_token,
            .break_token = {},
            .end_token = impl_->end_token,
            .mrope = true};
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

} // namespace am::hy_v4_flash::vision
