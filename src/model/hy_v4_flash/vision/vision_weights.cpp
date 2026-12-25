#include "model/hy_v4_flash/vision/vision_weights.h"

#include "gpu/stream.h"
#include "kernels/kernels.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>

namespace am::hy_v4_flash::vision {

namespace {

std::string shape_str(std::span<const int64_t> ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i)
        s += std::format("{}{}", i ? ", " : "", ne[i]);
    return s + "]";
}

enum class Role {
    F32,    // norms, biases, learned position embedding, image_newline
    Matmul, // ViT linear weights (F32, BF16, F16, Q8_0)
    Conv,   // 4D conv2d projector weights flattened to 2D matmul (F32, F16, BF16)
    Patch,  // 4D patch conv kernel (F32, F16, BF16)
};

bool type_ok(Role role, QuantType type) {
    switch (role) {
    case Role::F32:
        return type == QuantType::F32;
    case Role::Matmul:
        return type == QuantType::F32 || type == QuantType::BF16 || type == QuantType::F16 || type == QuantType::Q8_0;
    case Role::Conv:
    case Role::Patch:
        return type == QuantType::F32 || type == QuantType::F16 || type == QuantType::BF16;
    }
    return false;
}

std::string_view expected_types(Role role) {
    switch (role) {
    case Role::F32:
        return "F32";
    case Role::Matmul:
        return "F32, BF16, F16 or Q8_0";
    case Role::Conv:
    case Role::Patch:
        return "F32, F16 or BF16";
    }
    return "";
}

class Binder {
public:
    Binder(const GgufModel& model, std::vector<Weight*>& order)
        : model_(model), order_(order), bound_(model.tensors().size(), false) {}

    Status bind(Weight& w, const std::string& name, Role role, std::initializer_list<int64_t> shape,
                bool required = true) {
        const TensorInfo* t = model_.tensor(name);
        if (t == nullptr) {
            if (!required) {
                w = Weight{};
                return {};
            }
            return make_error("missing tensor '{}'", name);
        }
        if (t->file_index != model_.mmproj_file())
            return make_error("tensor '{}' is in {}, not in the mmproj {}", name, model_.files()[size_t(t->file_index)],
                              model_.files()[size_t(model_.mmproj_file())]);
        const size_t index = size_t(t - model_.tensors().data());
        if (bound_[index])
            return make_error("tensor '{}' is bound to two roles", name);
        bound_[index] = true;

        std::array<int64_t, 4> want{1, 1, 1, 1};
        std::ranges::copy(shape, want.begin());
        if (t->ne != want)
            return make_error("tensor '{}' has shape {}, expected {}", name,
                              shape_str(std::span(t->ne).first(size_t(t->n_dims))),
                              shape_str(std::span(want).first(shape.size())));
        if (!type_ok(role, t->type))
            return make_error("tensor '{}' has type {}, expected {}", name, quant_info(t->type)->name,
                              expected_types(role));
        w.tensor = t;
        if (role == Role::Conv) {
            w.full_n_in = t->ne[0] * t->ne[1] * t->ne[2];
            w.n_in = w.full_n_in;
            w.n_out = t->ne[3];
            w.is_matmul = true;
        } else {
            w.full_n_in = t->ne[0];
            w.n_in = t->ne[0];
            w.n_out = t->ne[1];
            w.is_matmul = (role == Role::Matmul);
        }
        order_.push_back(&w);
        return {};
    }

    Status all_bound() const {
        for (size_t i = 0; i < bound_.size(); ++i) {
            const TensorInfo& t = model_.tensors()[i];
            if (!bound_[i] && t.file_index == model_.mmproj_file())
                return make_error("unknown tensor '{}' in the mmproj", t.name);
        }
        return {};
    }

private:
    const GgufModel& model_;
    std::vector<Weight*>& order_;
    std::vector<bool> bound_;
};

} // namespace

Result<std::vector<Weight*>> bind_vision_weights(const GgufModel& model, const Config& c, Weights& w) {
    if (!model.has_mmproj())
        return make_error("no mmproj companion was opened");
    std::vector<Weight*> order;
    Binder b(model, order);

    const int64_t hidden = c.hidden;
    const int64_t projection = c.projection_dim;
    const auto block = [](int il, std::string_view part) { return std::format("v.blk.{}.{}", il, part); };

    AM_CHECK(b.bind(w.patch_embd, "v.patch_embd.weight", Role::Patch, {c.patch, c.patch, 3, hidden}));
    AM_CHECK(b.bind(w.patch_bias, "v.patch_embd.bias", Role::F32, {hidden}, /*required=*/false));
    AM_CHECK(b.bind(w.position_embd, "v.position_embd.weight", Role::F32, {hidden, c.position_count()}));
    AM_CHECK(b.bind(w.pre_ln_weight, "v.pre_ln.weight", Role::F32, {hidden}, /*required=*/false));
    AM_CHECK(b.bind(w.pre_ln_bias, "v.pre_ln.bias", Role::F32, {hidden}, /*required=*/false));
    if (w.pre_ln_bias.tensor != nullptr && w.pre_ln_weight.tensor == nullptr)
        return make_error("v.pre_ln.bias is present without v.pre_ln.weight");

    w.blocks.resize(size_t(c.block_count));
    for (int il = 0; il < c.block_count; ++il) {
        BlockWeights& bw = w.blocks[size_t(il)];
        AM_CHECK(b.bind(bw.ln1_weight, block(il, "ln1.weight"), Role::F32, {hidden}));
        AM_CHECK(b.bind(bw.ln1_bias, block(il, "ln1.bias"), Role::F32, {hidden}, /*required=*/false));
        AM_CHECK(b.bind(bw.ln2_weight, block(il, "ln2.weight"), Role::F32, {hidden}));
        AM_CHECK(b.bind(bw.ln2_bias, block(il, "ln2.bias"), Role::F32, {hidden}, /*required=*/false));

        const bool has_fused = model.tensor(block(il, "attn_qkv.weight")) != nullptr;
        bw.fused_qkv = has_fused;
        if (has_fused) {
            AM_CHECK(b.bind(bw.attn_qkv_weight, block(il, "attn_qkv.weight"), Role::Matmul, {hidden, 3 * hidden}));
            AM_CHECK(b.bind(bw.attn_qkv_bias, block(il, "attn_qkv.bias"), Role::F32, {3 * hidden}, /*required=*/false));
        } else {
            AM_CHECK(b.bind(bw.attn_q_weight, block(il, "attn_q.weight"), Role::Matmul, {hidden, hidden}));
            AM_CHECK(b.bind(bw.attn_q_bias, block(il, "attn_q.bias"), Role::F32, {hidden}, /*required=*/false));
            AM_CHECK(b.bind(bw.attn_k_weight, block(il, "attn_k.weight"), Role::Matmul, {hidden, hidden}));
            AM_CHECK(b.bind(bw.attn_k_bias, block(il, "attn_k.bias"), Role::F32, {hidden}, /*required=*/false));
            AM_CHECK(b.bind(bw.attn_v_weight, block(il, "attn_v.weight"), Role::Matmul, {hidden, hidden}));
            AM_CHECK(b.bind(bw.attn_v_bias, block(il, "attn_v.bias"), Role::F32, {hidden}, /*required=*/false));
        }
        AM_CHECK(b.bind(bw.attn_out_weight, block(il, "attn_out.weight"), Role::Matmul, {hidden, hidden}));
        AM_CHECK(b.bind(bw.attn_out_bias, block(il, "attn_out.bias"), Role::F32, {hidden}, /*required=*/false));
        AM_CHECK(b.bind(bw.ffn_up_weight, block(il, "ffn_up.weight"), Role::Matmul, {hidden, c.ffn}));
        AM_CHECK(b.bind(bw.ffn_up_bias, block(il, "ffn_up.bias"), Role::F32, {c.ffn}, /*required=*/false));
        AM_CHECK(b.bind(bw.ffn_down_weight, block(il, "ffn_down.weight"), Role::Matmul, {c.ffn, hidden}));
        AM_CHECK(b.bind(bw.ffn_down_bias, block(il, "ffn_down.bias"), Role::F32, {hidden}, /*required=*/false));
    }

    AM_CHECK(b.bind(w.post_ln_weight, "v.post_ln.weight", Role::F32, {hidden}, /*required=*/false));
    AM_CHECK(b.bind(w.post_ln_bias, "v.post_ln.bias", Role::F32, {hidden}, /*required=*/false));
    if (w.post_ln_bias.tensor != nullptr && w.post_ln_weight.tensor == nullptr)
        return make_error("v.post_ln.bias is present without v.post_ln.weight");

    AM_CHECK(b.bind(w.mm_pre_norm, "mm.pre_norm.weight", Role::F32, {hidden}));
    AM_CHECK(b.bind(w.mm0_weight, "mm.0.weight", Role::Conv, {c.spatial_merge, c.spatial_merge, hidden, c.oc_mid}));
    AM_CHECK(b.bind(w.mm0_bias, "mm.0.bias", Role::F32, {c.oc_mid}, /*required=*/false));
    AM_CHECK(b.bind(w.mm2_weight, "mm.2.weight", Role::Conv, {1, 1, c.oc_mid, projection}));
    AM_CHECK(b.bind(w.mm2_bias, "mm.2.bias", Role::F32, {projection}, /*required=*/false));
    AM_CHECK(b.bind(w.image_newline, "v.image_newline", Role::F32, {projection}));

    AM_CHECK(b.all_bound());
    return order;
}

namespace {

std::string summarize_types(const std::vector<Weight*>& order) {
    std::map<QuantType, int> counts;
    for (const Weight* w : order)
        ++counts[w->tensor->type];
    std::string s;
    for (const auto& [type, n] : counts)
        s += std::format("{}{} x{}", s.empty() ? "" : ", ", quant_info(type)->name, n);
    return s;
}

bool is_1d_tensor(const TensorInfo& t) {
    return t.ne[1] == 1 && t.ne[2] == 1 && t.ne[3] == 1;
}

size_t storage_bytes(const Weight& w) {
    if (is_1d_tensor(*w.tensor))
        return size_t(w.n_in) * sizeof(float);
    if (w.is_matmul)
        return size_t(w.n_out) * row_bytes(*quant_info(w.tensor->type), w.n_in);
    return w.tensor->bytes;
}

uint64_t tail_bytes(const Weight& w) {
    return w.is_matmul ? kernels::matmul_tail_bytes(w.tensor->type, w.n_in) : 0;
}

enum class ShardKind { None, RowRange, QkvBands, ColRange };

struct Shard {
    ShardKind kind = ShardKind::None;
    int64_t start = 0;
    int64_t count = 0;
    int64_t stride = 0;
};

std::unordered_map<const Weight*, Shard> make_tp_shards(const Config& c, const Weights& w, int tp_rank, int tp_size) {
    std::unordered_map<const Weight*, Shard> shards;
    if (tp_size <= 1)
        return shards;
    const int64_t local_hidden = c.hidden / tp_size;
    const int64_t hidden_start = int64_t(tp_rank) * local_hidden;
    const am::vision::TpSlice ffn = am::vision::tp_aligned_slice(c.ffn, tp_rank, tp_size);
    const am::vision::TpSlice oc = am::vision::tp_aligned_slice(c.oc_mid, tp_rank, tp_size);
    for (const BlockWeights& b : w.blocks) {
        if (b.fused_qkv) {
            shards[&b.attn_qkv_weight] = {ShardKind::QkvBands, hidden_start, local_hidden, c.hidden};
            if (b.attn_qkv_bias.tensor != nullptr)
                shards[&b.attn_qkv_bias] = {ShardKind::QkvBands, hidden_start, local_hidden, c.hidden};
        } else {
            shards[&b.attn_q_weight] = {ShardKind::RowRange, hidden_start, local_hidden, 0};
            shards[&b.attn_k_weight] = {ShardKind::RowRange, hidden_start, local_hidden, 0};
            shards[&b.attn_v_weight] = {ShardKind::RowRange, hidden_start, local_hidden, 0};
            if (b.attn_q_bias.tensor != nullptr)
                shards[&b.attn_q_bias] = {ShardKind::RowRange, hidden_start, local_hidden, 0};
            if (b.attn_k_bias.tensor != nullptr)
                shards[&b.attn_k_bias] = {ShardKind::RowRange, hidden_start, local_hidden, 0};
            if (b.attn_v_bias.tensor != nullptr)
                shards[&b.attn_v_bias] = {ShardKind::RowRange, hidden_start, local_hidden, 0};
        }
        shards[&b.attn_out_weight] = {ShardKind::ColRange, hidden_start, local_hidden, 0};
        shards[&b.ffn_up_weight] = {ShardKind::RowRange, ffn.start, ffn.count, 0};
        if (b.ffn_up_bias.tensor != nullptr)
            shards[&b.ffn_up_bias] = {ShardKind::RowRange, ffn.start, ffn.count, 0};
        shards[&b.ffn_down_weight] = {ShardKind::ColRange, ffn.start, ffn.count, 0};
    }
    shards[&w.mm0_weight] = {ShardKind::RowRange, oc.start, oc.count, 0};
    if (w.mm0_bias.tensor != nullptr)
        shards[&w.mm0_bias] = {ShardKind::RowRange, oc.start, oc.count, 0};
    shards[&w.mm2_weight] = {ShardKind::ColRange, oc.start, oc.count, 0};
    return shards;
}

Status upload_one(const Weight& w, const Shard& sh, const DenseArena& arena, size_t i, DenseUploader& uploader,
                  std::vector<std::byte>& src_buf, std::vector<std::byte>& dst_buf) {
    const bool is_1d = is_1d_tensor(*w.tensor);
    const size_t dst_bytes = storage_bytes(w);
    const uint64_t src_rb = is_1d ? sizeof(float) : row_bytes(*quant_info(w.tensor->type), w.full_n_in);

    if (sh.kind == ShardKind::None || sh.kind == ShardKind::RowRange) {
        const uint64_t off = sh.kind == ShardKind::None ? 0 : uint64_t(sh.start) * src_rb;
        return uploader.upload_range(arena, i, *w.tensor, off);
    }

    src_buf.resize(size_t(w.tensor->bytes));
    AM_CHECK(read_tensor_range(*w.tensor, 0, src_buf));
    drop_tensor_cache(*w.tensor);
    dst_buf.resize(dst_bytes);
    const std::byte* src = src_buf.data();
    if (sh.kind == ShardKind::QkvBands) {
        const size_t band_dst_bytes = dst_bytes / 3;
        for (int64_t b = 0; b < 3; ++b) {
            const std::byte* band = src + uint64_t(b * sh.stride + sh.start) * src_rb;
            std::memcpy(dst_buf.data() + size_t(b) * band_dst_bytes, band, band_dst_bytes);
        }
    } else { // ColRange
        const uint64_t col_off = row_bytes(*quant_info(w.tensor->type), sh.start);
        const uint64_t local_rb = row_bytes(*quant_info(w.tensor->type), sh.count);
        for (int64_t r = 0; r < w.n_out; ++r)
            std::memcpy(dst_buf.data() + uint64_t(r) * local_rb, src + uint64_t(r) * src_rb + col_off, local_rb);
    }
    uploader.upload_bytes(arena, i, dst_buf.data());
    return {};
}

} // namespace

Result<UploadedWeights> upload_vision_weights(const GgufModel& model, const Config& config, int device, int tp_rank,
                                              int tp_size) {
    if (!model.has_mmproj())
        return make_error("no mmproj companion was opened");
    const std::string& path = model.files()[size_t(model.mmproj_file())];
    Weights weights;
    auto bound = bind_vision_weights(model, config, weights);
    if (!bound)
        return make_error("{}: {}", path, bound.error().message);
    std::vector<Weight*>& order = bound.value();

    const auto shards = make_tp_shards(config, weights, tp_rank, tp_size);
    for (Weight* w : order) {
        const auto it = shards.find(w);
        if (it == shards.end())
            continue;
        const Shard& sh = it->second;
        const bool is_1d = is_1d_tensor(*w->tensor);
        if (sh.kind == ShardKind::RowRange)
            (is_1d ? w->n_in : w->n_out) = sh.count;
        else if (sh.kind == ShardKind::QkvBands)
            (is_1d ? w->n_in : w->n_out) = 3 * sh.count;
        else if (sh.kind == ShardKind::ColRange)
            w->n_in = sh.count;
    }

    for (const Weight* w : order) {
        if (!w->is_matmul)
            continue;
        const QuantInfo* q = quant_info(w->tensor->type);
        if (w->n_in % int64_t(q->block_elems) != 0)
            return make_error("{}: {} has a local row of {} values, which is not whole {} blocks", path,
                              w->tensor->name, w->n_in, q->name);
        const auto it = shards.find(w);
        if (it != shards.end() && it->second.kind == ShardKind::ColRange &&
            it->second.start % int64_t(q->block_elems) != 0)
            return make_error("{}: {} column shard starts at {} values, not aligned to whole {} blocks", path,
                              w->tensor->name, it->second.start, q->name);
        if ((w->tensor->type == QuantType::F32 || w->tensor->type == QuantType::F16 ||
             w->tensor->type == QuantType::BF16) &&
            w->n_in % am::vision::kFloatMatmulAlign != 0)
            return make_error("{}: {} has a local row of {} values, not a multiple of {}", path, w->tensor->name,
                              w->n_in, am::vision::kFloatMatmulAlign);
    }

    std::vector<DenseArena::Item> items;
    items.reserve(order.size());
    uint64_t tensor_bytes = 0;
    for (const Weight* w : order) {
        items.push_back({.bytes = storage_bytes(*w), .tail = tail_bytes(*w)});
        tensor_bytes += storage_bytes(*w);
    }

    DenseArena arena = DenseArena::plan(items);
    AM_CHECK(arena.allocate(device));
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    AM_TRY(DenseUploader uploader, DenseUploader::create(device, arena, stream.get()));
    std::vector<std::byte> src_buf;
    std::vector<std::byte> dst_buf;
    for (size_t i = 0; i < order.size(); ++i) {
        const auto it = shards.find(order[i]);
        const Shard sh = it != shards.end() ? it->second : Shard{};
        AM_CHECK(upload_one(*order[i], sh, arena, i, uploader, src_buf, dst_buf));
        order[i]->data = arena.at(i);
    }
    uploader.finish();

    return UploadedWeights{.weights = std::move(weights),
                           .arena = std::move(arena),
                           .tensor_bytes = tensor_bytes,
                           .type_summary = summarize_types(order)};
}

} // namespace am::hy_v4_flash::vision
