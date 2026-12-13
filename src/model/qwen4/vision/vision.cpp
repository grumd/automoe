#include "model/qwen4/vision/vision.h"

#include "base/log.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/activations.h"
#include "kernels/kernels.h"
#include "kernels/arch/vision.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <cuda_fp16.h>
#include <format>
#include <map>
#include <utility>
#include <vector>

namespace am::vision {

namespace {

constexpr uint64_t kTensorAlign = 256; // every vision tensor starts 256-byte aligned in the arena
constexpr size_t kWorkAlign = 256;     // and every workspace buffer in the tower's workspace

uint64_t align_up(uint64_t x) {
    return (x + kTensorAlign - 1) / kTensorAlign * kTensorAlign;
}

double gib(uint64_t bytes) {
    return double(bytes) / double(uint64_t(1) << 30);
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

kernels::WeightView view_of(const Weight& w) {
    const int64_t n_in = w.tensor->ne[0];
    const int64_t n_out = w.tensor->ne[1];
    return {w.data, w.storage, n_in, n_out, row_bytes(*quant_info(w.storage), n_in)};
}

// The `n_rows` rows of `v` starting at row `first`: the q, k and v bands of the fused qkv weight, whose rows are
// contiguous in GGUF order.
kernels::WeightView rows_of(const kernels::WeightView& v, int64_t first, int64_t n_rows) {
    kernels::WeightView r = v;
    r.data = static_cast<const std::byte*>(v.data) + uint64_t(first) * v.row_bytes;
    r.n_out = n_rows;
    return r;
}

const float* f32_of(const Weight& w) {
    return static_cast<const float*>(w.data);
}

bool float_type(QuantType type) {
    return type == QuantType::F32 || type == QuantType::F16 || type == QuantType::BF16;
}

// kernels.h: our quantized matmul takes n_in in whole 256-value MMQ K tiles. That is this engine's contract, not
// llama.cpp's: at the pinned commit ggml's CUDA MMQ takes Q8_0 at any K (the CUDA buffer pads each quantized row to
// MATRIX_ROW_PADDING and the q8_1 tiles use the padded width), so the reference Q8_0 dumps come from int8 MMQ.
constexpr int64_t kQuantKTile = 256;

// Q8_0 -> F16 for a weight our matmul cannot take, the Q8_0 projector's 1152-wide qkv/out/up rows: value = f16(d * q)
// with d f16 and q int8, so the f32 product is exact and the one rounding equals an f16 multiply. The F16 path then
// rounds activations to f16 and accumulates in fp32 where the reference's MMQ quantizes them to q8_1; the two sides
// run different arithmetic rather than one being an accumulation type we could copy.
void dequantize_q8_0_to_f16(const void* src, void* dst, int64_t n_values) {
    if (n_values % 32 != 0)
        fatal("vision: a Q8_0 weight of {} values is not whole 32-value blocks", n_values);
    const auto* in = static_cast<const std::byte*>(src);
    auto* out = static_cast<uint16_t*>(dst);
    for (int64_t b = 0; b < n_values / 32; ++b) {
        const std::byte* block = in + b * 34;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, block, sizeof(d_bits));
        const float d = __half2float(*reinterpret_cast<__half*>(&d_bits));
        for (int i = 0; i < 32; ++i) {
            int8_t q = 0;
            std::memcpy(&q, block + 2 + i, sizeof(q));
            const __half h = __float2half_rn(d * float(q));
            out[b * 32 + i] = __half_as_ushort(h);
        }
    }
}

// The bytes one tensor takes in the arena: its file bytes, or the F16 copy of a dequantized weight.
size_t storage_bytes(const Weight& w) {
    if (w.storage == w.tensor->type)
        return w.tensor->bytes;
    return size_t(w.tensor->ne[0]) * size_t(w.tensor->ne[1]) * sizeof(uint16_t);
}

// Vision RoPE base (qwen3vl.cpp's ggml_rope_multi freq_base; its n_ctx 32768 only feeds YaRN, which is off).
constexpr float kRopeFreqBase = 10000.0f;

// The fixed workspace of one tower, carved once at load for kMaxImageTokens image tokens; encode() only reads these
// pointers. The block loop reuses the two patch-stage buffers: the patch conv and the position add are done before
// the first block, so `patch` becomes the normed activation and `pos` the post-attention residual scratch.
struct Work {
    float* raw = nullptr;         // [max_pixels * 3] the preprocessed image, planar RGB
    int32_t* positions = nullptr; // [2 * max_tokens] vision RoPE: the y plane, then the x plane
    __half* patch_w[2] = {};      // [hidden, 3*patch*patch] the two temporal patch kernels, packed to F16 at load
    float* patch = nullptr;       // [max_tokens, hidden] patch embed, then the normed activation
    float* pos = nullptr;         // [max_tokens, hidden] resized positions, then the post-attention scratch
    float* x = nullptr;           // [max_tokens, hidden] the residual stream
    float* qkv = nullptr;         // [3 * max_tokens, hidden] q, k, v; later the merger's [T, 4*hidden] input
    __half* qkv16 = nullptr;      // the same three buffers in F16, the tensor-core attention's input
    float* attn = nullptr;        // [max_tokens, hidden] the attention output
    float* up = nullptr;          // [max_tokens, ffn] the FFN up projection and its activation
    float* result = nullptr;      // [max_image_tokens, projection] the image embeddings
    void* patch_ws = nullptr;
    size_t patch_ws_bytes = 0;
    void* mm_ws = nullptr;
    size_t mm_ws_bytes = 0;
};

int64_t max_tokens_of(const Config& c) {
    return int64_t(kMaxImageTokens) * c.spatial_merge * c.spatial_merge;
}

int64_t max_pixels_of(const Config& c) {
    const int64_t side = int64_t(c.patch) * c.spatial_merge;
    return int64_t(kMaxImageTokens) * side * side;
}

// The largest matmul workspace the tower's quantized weights need (zero when every weight is F16/BF16).
size_t mm_workspace(const Config& c, const Weights& w) {
    size_t bytes = 0;
    const int64_t n_patch = max_tokens_of(c);
    const auto need = [&](const Weight& weight, int64_t n_tokens) {
        const kernels::WeightView v = view_of(weight);
        bytes = std::max(bytes, kernels::matmul_workspace_bytes(v.type, v.n_in, n_tokens));
    };
    for (const BlockWeights& b : w.blocks) {
        need(b.attn_qkv_weight, n_patch);
        need(b.attn_out_weight, n_patch);
        need(b.ffn_up_weight, n_patch);
        need(b.ffn_down_weight, n_patch);
    }
    need(w.mm0_weight, kMaxImageTokens);
    need(w.mm2_weight, kMaxImageTokens);
    return bytes;
}

// Measures (base == nullptr) or carves the tower's workspace for the largest image, and returns its size.
size_t layout_work(std::byte* base, const Config& c, const Weights& w, Work& out) {
    size_t used = 0;
    const auto take = [&](size_t bytes) -> void* {
        used = (used + kWorkAlign - 1) / kWorkAlign * kWorkAlign;
        void* p = base != nullptr ? base + used : nullptr;
        used += bytes;
        return p;
    };
    const auto take_f32 = [&](int64_t n) {
        return static_cast<float*>(take(size_t(n) * sizeof(float)));
    };
    const int64_t tokens = max_tokens_of(c);
    const int64_t hidden = c.hidden;

    out.raw = take_f32(max_pixels_of(c) * 3);
    out.positions = static_cast<int32_t*>(take(size_t(2 * tokens) * sizeof(int32_t)));
    for (__half*& wv : out.patch_w)
        wv = static_cast<__half*>(take(size_t(hidden) * size_t(3 * c.patch * c.patch) * sizeof(__half)));
    out.patch = take_f32(tokens * hidden);
    out.pos = take_f32(tokens * hidden);
    out.x = take_f32(tokens * hidden);
    out.qkv = take_f32(3 * tokens * hidden);
    out.qkv16 = static_cast<__half*>(take(size_t(3 * tokens * hidden) * sizeof(__half)));
    out.attn = take_f32(tokens * hidden);
    out.up = take_f32(tokens * c.ffn);
    out.result = take_f32(int64_t(kMaxImageTokens) * c.projection_dim);
    out.patch_ws_bytes = kernels::patch_embed_workspace_bytes(c.patch, tokens, hidden);
    out.patch_ws = take(out.patch_ws_bytes);
    out.mm_ws_bytes = mm_workspace(c, w);
    out.mm_ws = take(out.mm_ws_bytes);
    return used;
}

} // namespace

struct Model::Impl {
    // The matmul weights of one block, with the fused qkv weight already split into its three bands.
    struct BlockViews {
        std::array<kernels::WeightView, 3> qkv;
        kernels::WeightView attn_out, ffn_up, ffn_down;
    };

    Impl(Config c, Weights w, std::string p, std::string t, uint64_t bytes, gpu::DeviceBuffer a,
         gpu::DeviceBuffer ws, gpu::PinnedBuffer raw, gpu::PinnedBuffer pos)
        : config(std::move(c)), weights(std::move(w)), path(std::move(p)), types(std::move(t)), tensor_bytes(bytes),
          arena(std::move(a)), workspace(std::move(ws)), raw_host(std::move(raw)), pos_host(std::move(pos)) {
        layout_work(static_cast<std::byte*>(workspace.data()), config, weights, work);
        views.reserve(weights.blocks.size());
        for (const BlockWeights& b : weights.blocks) {
            const kernels::WeightView qkv = view_of(b.attn_qkv_weight);
            const int64_t n = config.hidden;
            views.push_back(BlockViews{{rows_of(qkv, 0, n), rows_of(qkv, n, n), rows_of(qkv, 2 * n, n)},
                                       view_of(b.attn_out_weight),
                                       view_of(b.ffn_up_weight),
                                       view_of(b.ffn_down_weight)});
        }
        mm0 = view_of(weights.mm0_weight);
        mm2 = view_of(weights.mm2_weight);
    }

    Config config;
    Weights weights;
    std::string path;
    std::string types;
    uint64_t tensor_bytes = 0;
    gpu::DeviceBuffer arena;
    gpu::DeviceBuffer workspace;
    Work work;
    gpu::PinnedBuffer raw_host; // the planar image staging encode() copies into
    gpu::PinnedBuffer pos_host; // the vision RoPE positions it computes on the host
    std::vector<BlockViews> views;
    kernels::WeightView mm0, mm2;
};

Result<Model> Model::load(const GgufModel& model, int device) {
    const int file = model.mmproj_file();
    if (file < 0)
        return make_error("{}: no mmproj companion was opened", model.files().front());
    const std::string path = model.files()[size_t(file)];
    // The patch conv is the reference's F16 GEMM (mma f16, Ampere+) and the attention is the tensor-core kernel, so the
    // tower has no path below SM 8.0: fail here, with the file named, rather than trap on the first image.
    if (!kernels::vision_tc_supported())
        return make_error("{}: the vision tower needs a device at SM 8.0 or newer (the patch conv and the attention "
                          "run on f16 tensor cores)",
                          path);

    AM_TRY(Config config, Config::from_mmproj(model));
    Weights weights;
    auto bound = bind_vision_weights(model, config, weights);
    if (!bound)
        return make_error("{}: {}", path, bound.error().message);
    std::vector<Weight*>& order = bound.value();

    // A quantized weight whose rows are not a whole MMQ K tile is uploaded dequantized (see dequantize_q8_0_to_f16);
    // dequantize_q8_0_to_f16 only knows Q8_0, so anything else must fail here rather than be misread.
    size_t n_dequantized = 0;
    for (Weight* w : order) {
        const int64_t n_in = w->tensor->ne[0];
        w->storage = float_type(w->tensor->type) || n_in % kQuantKTile == 0 ? w->tensor->type : QuantType::F16;
        if (w->storage == w->tensor->type)
            continue;
        if (w->tensor->type != QuantType::Q8_0)
            return make_error("{}: {} is {} with a {} value row, which the matmul cannot take; only Q8_0 can be "
                              "dequantized to F16",
                              path, w->tensor->name, quant_info(w->tensor->type)->name, n_in);
        if ((n_in * 2) % 16 != 0)
            return make_error("{}: {} has a {} value row, which the float matmul cannot take", path,
                              w->tensor->name, n_in);
        ++n_dequantized;
    }

    std::vector<uint64_t> offsets;
    offsets.reserve(order.size());
    uint64_t total = 0;
    uint64_t tensor_bytes = 0;
    for (const Weight* w : order) {
        total = align_up(total);
        offsets.push_back(total);
        total += storage_bytes(*w);
        tensor_bytes += w->tensor->bytes;
    }

    AM_TRY(gpu::DeviceBuffer arena, gpu::DeviceBuffer::create(device, total));
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    auto* base = static_cast<std::byte*>(arena.data());
    std::vector<std::byte> dequantized; // reused: the largest dequantized weight's F16 copy
    for (size_t i = 0; i < order.size(); ++i) {
        const Weight& w = *order[i];
        auto* dst = base + offsets[i];
        if (w.storage == w.tensor->type) {
            gpu::copy_async(dst, w.tensor->data, w.tensor->bytes, stream);
        } else {
            dequantized.resize(storage_bytes(w));
            dequantize_q8_0_to_f16(w.tensor->data, dequantized.data(), w.tensor->ne[0] * w.tensor->ne[1]);
            gpu::copy_async(dst, dequantized.data(), dequantized.size(), stream);
        }
        order[i]->data = dst;
    }
    stream.sync();

    Work measure;
    const size_t work_bytes = layout_work(nullptr, config, weights, measure);
    AM_TRY(gpu::DeviceBuffer workspace, gpu::DeviceBuffer::create(device, work_bytes));
    AM_TRY(gpu::PinnedBuffer raw_host,
           gpu::PinnedBuffer::create(size_t(max_pixels_of(config)) * 3 * sizeof(float)));
    AM_TRY(gpu::PinnedBuffer pos_host,
           gpu::PinnedBuffer::create(size_t(2 * max_tokens_of(config)) * sizeof(int32_t)));

    auto impl = std::make_unique<Impl>(std::move(config), std::move(weights), path, summarize_types(order), tensor_bytes,
                                       std::move(arena), std::move(workspace), std::move(raw_host),
                                       std::move(pos_host));

    // The reference's patch conv runs in F16 (ggml_conv_2d im2cols to F16, which is the operand whose type sets
    // cuBLAS's CUBLAS_COMPUTE_16F), so both temporal kernels are packed to F16 once here and the per-image conv is
    // that one F16 path, whatever the file stores.
    const int64_t patch_values = impl->config.hidden * 3 * impl->config.patch * impl->config.patch;
    for (size_t i = 0; i < impl->weights.patch_embd.size(); ++i) {
        const Weight& w = impl->weights.patch_embd[i];
        kernels::patch_embed_pack(w.tensor->type, w.data, impl->work.patch_w[i], patch_values, stream.get());
    }
    stream.sync();
    const Config& c = impl->config;
    log_info("vision: {}, {} blocks, hidden {}, ffn {}, {} heads x {}, patch {}, {}x{} position grid, max {} image "
             "tokens",
             impl->path, c.block_count, c.hidden, c.ffn, c.n_head, c.head_dim, c.patch, c.position_grid,
             c.position_grid, kMaxImageTokens);
    if (n_dequantized > 0)
        log_info("vision: {} of {} tensors are F16 copies of Q8_0 weights whose rows are not a whole {} value K tile",
                 n_dequantized, order.size(), kQuantKTile);
    log_info("vision: {:.2f} GiB weights in the arena ({} tensor bytes), {:.2f} GiB fixed workspace, {:.2f} GiB total",
             gib(impl->arena.bytes()), impl->tensor_bytes, gib(impl->workspace.bytes()),
             gib(uint64_t(impl->arena.bytes()) + impl->workspace.bytes()));
    return Model(std::move(impl));
}

Model::Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;
Model::~Model() = default;

Result<const float*> Model::encode(const Preprocessed& image, cudaStream_t stream, EncodeCapture* capture) {
    const Config& c = impl_->config;
    const Work& w = impl_->work;
    const int64_t nx = image.grid.nx;
    const int64_t ny = image.grid.ny;
    if (nx <= 0 || ny <= 0)
        return make_error("vision: encode got an empty {}x{} token grid", nx, ny);
    const int64_t side = int64_t(c.patch) * c.spatial_merge; // pixels per image token side
    if (image.width != nx * side || image.height != ny * side)
        return make_error("vision: encode got a {}x{} image for a {}x{} grid ({} pixel token sides)", image.width,
                          image.height, nx, ny, side);
    if (image.data.size() != size_t(image.width) * size_t(image.height) * 3)
        return make_error("vision: encode got {} values for a {}x{}x3 planar image", image.data.size(), image.width,
                          image.height);
    const int64_t tokens = nx * ny; // image tokens
    if (tokens > kMaxImageTokens)
        return make_error("vision: encode got {} image tokens, the fixed workspace covers {}", tokens, kMaxImageTokens);
    const int64_t n_patch = tokens * c.spatial_merge * c.spatial_merge; // vision tokens: 2x2 patches per image token
    const int64_t hidden = c.hidden;
    const int64_t n_blocks = int64_t(impl_->views.size());

    // Host side of the two per-image inputs: the planar image and the per-patch vision RoPE positions. The merge
    // order is qwen3vl's spatial-merge permute: image token i = ty*nx + tx, its four patches in (dy, dx) order.
    std::memcpy(impl_->raw_host.host(), image.data.data(), image.data.size() * sizeof(float));
    auto* pos_host = static_cast<int32_t*>(impl_->pos_host.host());
    for (int64_t t = 0; t < n_patch; ++t) {
        const int64_t i = t >> 2;
        pos_host[t] = int32_t(2 * (i / nx) + ((t >> 1) & 1)); // y
        pos_host[n_patch + t] = int32_t(2 * (i % nx) + (t & 1)); // x
    }
    const size_t raw_bytes = image.data.size() * sizeof(float);
    gpu::copy_async(w.raw, impl_->raw_host.host(), raw_bytes, stream);
    gpu::copy_async(w.positions, pos_host, size_t(2 * n_patch) * sizeof(int32_t), stream);

    // Patch embed in raster order (2nx x 2ny patches), then the learned positions resized to the patch grid and
    // added, then one reorder of both into the merge order the blocks, the RoPE and the merger run on.
    kernels::patch_embed(w.raw, w.patch_w[0], w.patch_w[1], f32_of(impl_->weights.patch_bias), w.patch, 2 * nx,
                         2 * ny, c.patch, c.hidden, {w.patch_ws, w.patch_ws_bytes}, stream);
    kernels::position_embed_resize(f32_of(impl_->weights.position_embd), w.pos, c.position_grid, 2 * nx, 2 * ny,
                                   c.hidden, stream);
    kernels::add_inplace(w.pos, w.patch, n_patch * hidden, stream);
    if (capture != nullptr) {
        if (capture->patch_bias != nullptr)
            kernels::patch_merge_reorder(w.patch, capture->patch_bias, nx, ny, c.hidden, stream);
        if (capture->inp_pos_emb != nullptr)
            kernels::patch_merge_reorder(w.pos, capture->inp_pos_emb, nx, ny, c.hidden, stream);
    }
    kernels::patch_merge_reorder(w.pos, w.x, nx, ny, c.hidden, stream);

    // 27 blocks. `patch` holds the normed activation from here on; `pos` is the post-attention residual scratch. Every
    // layer keeps its stream in `x`: once `pos` holds residual + attn_out, the FFN down projection overwrites the
    // layer's input, which the post-attention residual no longer needs.
    float* residual = w.x;
    float* other = w.pos;
    float* q = w.qkv;
    float* k = w.qkv + n_patch * hidden;
    float* v = w.qkv + 2 * n_patch * hidden;
    const kernels::Workspace mm_ws{w.mm_ws, w.mm_ws_bytes};
    for (int64_t il = 0; il < n_blocks; ++il) {
        const BlockWeights& bw = impl_->weights.blocks[size_t(il)];
        const Impl::BlockViews& bv = impl_->views[size_t(il)];

        kernels::layer_norm(residual, f32_of(bw.ln1_weight), f32_of(bw.ln1_bias), w.patch, n_patch, hidden, c.eps,
                            stream);
        kernels::matmul(bv.qkv[0], w.patch, q, n_patch, mm_ws, stream);
        kernels::matmul(bv.qkv[1], w.patch, k, n_patch, mm_ws, stream);
        kernels::matmul(bv.qkv[2], w.patch, v, n_patch, mm_ws, stream);
        const float* qkv_bias = f32_of(bw.attn_qkv_bias);
        kernels::add_bias(q, qkv_bias, n_patch, hidden, stream);
        kernels::add_bias(k, qkv_bias + hidden, n_patch, hidden, stream);
        kernels::add_bias(v, qkv_bias + 2 * hidden, n_patch, hidden, stream);
        kernels::rope_vision(q, w.positions, q, n_patch, c.n_head, c.head_dim, c.head_dim / 2, c.head_dim / 4,
                             kRopeFreqBase, stream);
        kernels::rope_vision(k, w.positions, k, n_patch, c.n_head, c.head_dim, c.head_dim / 2, c.head_dim / 4,
                             kRopeFreqBase, stream);
        // The tensor-core attention takes F16 q/k/v (one cast per buffer; the reference casts k/v in the graph and
        // scales q in f16 inside the kernel). Model::load refuses a device without SM 8.0, so the staging exists.
        kernels::f32_to_f16(q, w.qkv16, n_patch * hidden, stream);
        kernels::f32_to_f16(k, w.qkv16 + n_patch * hidden, n_patch * hidden, stream);
        kernels::f32_to_f16(v, w.qkv16 + 2 * n_patch * hidden, n_patch * hidden, stream);
        kernels::attention_dense_tc(w.qkv16, w.qkv16 + n_patch * hidden, w.qkv16 + 2 * n_patch * hidden, w.attn,
                                    n_patch, c.n_head, c.head_dim, 0.0f, stream);

        // The attention output's projection into the second stream, its bias, then the residual add.
        kernels::matmul(bv.attn_out, w.attn, other, n_patch, mm_ws, stream);
        kernels::add_bias(other, f32_of(bw.attn_out_bias), n_patch, hidden, stream);
        kernels::add_inplace(other, residual, n_patch * hidden, stream);

        kernels::layer_norm(other, f32_of(bw.ln2_weight), f32_of(bw.ln2_bias), w.patch, n_patch, hidden, c.eps,
                            stream);
        kernels::matmul(bv.ffn_up, w.patch, w.up, n_patch, mm_ws, stream);
        kernels::add_bias(w.up, f32_of(bw.ffn_up_bias), n_patch, c.ffn, stream);
        kernels::gelu_tanh(w.up, w.up, n_patch * c.ffn, stream);
        kernels::matmul(bv.ffn_down, w.up, residual, n_patch, mm_ws, stream);
        kernels::add_bias(residual, f32_of(bw.ffn_down_bias), n_patch, hidden, stream);
        kernels::add_inplace(residual, other, n_patch * hidden, stream);

        if (capture != nullptr && capture->layer_out != nullptr && capture->layer_out[il] != nullptr)
            gpu::copy_async(capture->layer_out[il], residual, size_t(n_patch * hidden) * sizeof(float), stream);
    }

    // Post LayerNorm, then the 2x2 merge is the row grouping the merge order already has: the [4T, hidden] buffer is
    // the merger's [T, 4*hidden] input, mm.0 + bias, GELU, mm.2 + bias.
    kernels::layer_norm(residual, f32_of(impl_->weights.post_ln_weight), f32_of(impl_->weights.post_ln_bias), w.patch,
                        n_patch, hidden, c.eps, stream);
    if (capture != nullptr && capture->norm_b != nullptr)
        gpu::copy_async(capture->norm_b, w.patch, size_t(n_patch * hidden) * sizeof(float), stream);
    const int64_t merger_in = hidden * c.spatial_merge * c.spatial_merge;
    kernels::matmul(impl_->mm0, w.patch, w.qkv, tokens, mm_ws, stream);
    kernels::add_bias(w.qkv, f32_of(impl_->weights.mm0_bias), tokens, merger_in, stream);
    if (capture != nullptr && capture->ffn_up_b != nullptr)
        gpu::copy_async(capture->ffn_up_b, w.qkv, size_t(tokens * merger_in) * sizeof(float), stream);
    kernels::gelu_tanh(w.qkv, w.qkv, tokens * merger_in, stream);
    kernels::matmul(impl_->mm2, w.qkv, w.result, tokens, mm_ws, stream);
    if (capture != nullptr && capture->ffn_down != nullptr)
        gpu::copy_async(capture->ffn_down, w.result, size_t(tokens * c.projection_dim) * sizeof(float), stream);
    kernels::add_bias(w.result, f32_of(impl_->weights.mm2_bias), tokens, c.projection_dim, stream);
    return static_cast<const float*>(w.result);
}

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

size_t Model::workspace_bytes() const {
    return impl_->workspace.bytes();
}

size_t Model::vram_bytes() const {
    return impl_->arena.bytes() + impl_->workspace.bytes();
}

const std::string& Model::type_summary() const {
    return impl_->types;
}

} // namespace am::vision
