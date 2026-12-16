#include "model/qwen4/vision/vision_weights.h"

#include "base/log.h"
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

namespace am::vision {

namespace {

std::string shape_str(std::span<const int64_t> ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i)
        s += std::format("{}{}", i ? ", " : "", ne[i]);
    return s + "]";
}

enum class Role {
    F32,    // norms, biases, the learned position embedding
    Matmul, // the tower and merger matmuls
    Patch,  // the patch conv kernels
};

bool type_ok(Role role, QuantType type) {
    switch (role) {
    case Role::F32:
        return type == QuantType::F32;
    case Role::Matmul:
        return type == QuantType::BF16 || type == QuantType::F16 || type == QuantType::Q8_0;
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
        return "BF16, F16 or Q8_0";
    case Role::Patch:
        return "F32, F16 or BF16";
    }
    return "";
}

class Binder {
public:
    Binder(const GgufModel& model, std::vector<Weight*>& order)
        : model_(model), order_(order), bound_(model.tensors().size(), false) {}

    Status bind(Weight& w, const std::string& name, Role role, std::initializer_list<int64_t> shape) {
        const TensorInfo* t = model_.tensor(name);
        if (t == nullptr)
            return make_error("missing tensor '{}'", name);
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
        w.n_in = t->ne[0];
        w.n_out = t->ne[1];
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
    const int64_t merged = int64_t(c.spatial_merge) * c.spatial_merge * hidden;
    const int64_t projection = c.projection_dim;
    const auto block = [](int il, std::string_view part) { return std::format("v.blk.{}.{}", il, part); };

    AM_CHECK(b.bind(w.patch_embd[0], "v.patch_embd.weight", Role::Patch, {c.patch, c.patch, 3, hidden}));
    AM_CHECK(b.bind(w.patch_embd[1], "v.patch_embd.weight.1", Role::Patch, {c.patch, c.patch, 3, hidden}));
    AM_CHECK(b.bind(w.patch_bias, "v.patch_embd.bias", Role::F32, {hidden}));
    AM_CHECK(b.bind(w.position_embd, "v.position_embd.weight", Role::F32, {hidden, c.position_count()}));

    w.blocks.resize(size_t(c.block_count));
    for (int il = 0; il < c.block_count; ++il) {
        BlockWeights& bq = w.blocks[size_t(il)];
        AM_CHECK(b.bind(bq.ln1_weight, block(il, "ln1.weight"), Role::F32, {hidden}));
        AM_CHECK(b.bind(bq.ln1_bias, block(il, "ln1.bias"), Role::F32, {hidden}));
        AM_CHECK(b.bind(bq.ln2_weight, block(il, "ln2.weight"), Role::F32, {hidden}));
        AM_CHECK(b.bind(bq.ln2_bias, block(il, "ln2.bias"), Role::F32, {hidden}));
        AM_CHECK(b.bind(bq.attn_qkv_weight, block(il, "attn_qkv.weight"), Role::Matmul, {hidden, 3 * hidden}));
        AM_CHECK(b.bind(bq.attn_qkv_bias, block(il, "attn_qkv.bias"), Role::F32, {3 * hidden}));
        AM_CHECK(b.bind(bq.attn_out_weight, block(il, "attn_out.weight"), Role::Matmul, {hidden, hidden}));
        AM_CHECK(b.bind(bq.attn_out_bias, block(il, "attn_out.bias"), Role::F32, {hidden}));
        AM_CHECK(b.bind(bq.ffn_up_weight, block(il, "ffn_up.weight"), Role::Matmul, {hidden, c.ffn}));
        AM_CHECK(b.bind(bq.ffn_up_bias, block(il, "ffn_up.bias"), Role::F32, {c.ffn}));
        AM_CHECK(b.bind(bq.ffn_down_weight, block(il, "ffn_down.weight"), Role::Matmul, {c.ffn, hidden}));
        AM_CHECK(b.bind(bq.ffn_down_bias, block(il, "ffn_down.bias"), Role::F32, {hidden}));
    }

    AM_CHECK(b.bind(w.post_ln_weight, "v.post_ln.weight", Role::F32, {hidden}));
    AM_CHECK(b.bind(w.post_ln_bias, "v.post_ln.bias", Role::F32, {hidden}));
    AM_CHECK(b.bind(w.mm0_weight, "mm.0.weight", Role::Matmul, {merged, merged}));
    AM_CHECK(b.bind(w.mm0_bias, "mm.0.bias", Role::F32, {merged}));
    AM_CHECK(b.bind(w.mm2_weight, "mm.2.weight", Role::Matmul, {merged, projection}));
    AM_CHECK(b.bind(w.mm2_bias, "mm.2.bias", Role::F32, {projection}));

    AM_CHECK(b.all_bound());
    return order;
}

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

size_t storage_bytes(const Weight& w) {
    if (w.tensor->n_dims == 1)
        return size_t(w.n_in) * sizeof(float);
    if (w.tensor->n_dims > 2)
        return w.tensor->bytes;
    return size_t(w.n_out) * row_bytes(*quant_info(w.tensor->type), w.n_in);
}

// The matmuls' zero tail after a matrix (kernels.h); vectors and the patch kernels have none.
uint64_t tail_bytes(const Weight& w) {
    return w.tensor->n_dims == 2 ? kernels::matmul_tail_bytes(w.tensor->type, w.n_in) : 0;
}

enum class ShardKind { None, RowRange, QkvBands, ColRange };

struct Shard {
    ShardKind kind = ShardKind::None;
    int64_t start = 0;  // row start, col start, or per-band offset
    int64_t count = 0;  // local rows, local cols, or per-band count
    int64_t stride = 0; // full band size for QkvBands
};

std::unordered_map<const Weight*, Shard> make_tp_shards(const Config& c, const Weights& w, int tp_rank, int tp_size) {
    std::unordered_map<const Weight*, Shard> shards;
    if (tp_size <= 1)
        return shards;
    const int64_t local_hidden = c.hidden / tp_size;
    const TpSlice ffn = tp_aligned_slice(c.ffn, tp_rank, tp_size);
    const int64_t local_merged = (int64_t(c.spatial_merge) * c.spatial_merge * c.hidden) / tp_size;
    for (const BlockWeights& b : w.blocks) {
        shards[&b.attn_qkv_weight] = {ShardKind::QkvBands, int64_t(tp_rank) * local_hidden, local_hidden, c.hidden};
        shards[&b.attn_qkv_bias] = {ShardKind::QkvBands, int64_t(tp_rank) * local_hidden, local_hidden, c.hidden};
        shards[&b.attn_out_weight] = {ShardKind::ColRange, int64_t(tp_rank) * local_hidden, local_hidden, 0};
        shards[&b.ffn_up_weight] = {ShardKind::RowRange, ffn.start, ffn.count, 0};
        shards[&b.ffn_up_bias] = {ShardKind::RowRange, ffn.start, ffn.count, 0};
        shards[&b.ffn_down_weight] = {ShardKind::ColRange, ffn.start, ffn.count, 0};
    }
    shards[&w.mm0_weight] = {ShardKind::RowRange, int64_t(tp_rank) * local_merged, local_merged, 0};
    shards[&w.mm0_bias] = {ShardKind::RowRange, int64_t(tp_rank) * local_merged, local_merged, 0};
    shards[&w.mm2_weight] = {ShardKind::ColRange, int64_t(tp_rank) * local_merged, local_merged, 0};
    return shards;
}

void upload_one(const Weight& w, const Shard& sh, std::byte* dst, std::vector<std::byte>& stage, gpu::Stream& stream) {
    const auto* src = static_cast<const std::byte*>(w.tensor->data);
    const bool is_1d = w.tensor->n_dims == 1;
    const size_t dst_bytes = storage_bytes(w);
    const uint64_t src_rb = is_1d ? sizeof(float) : row_bytes(*quant_info(w.tensor->type), w.tensor->ne[0]);
    if (const uint64_t tail = tail_bytes(w); tail > 0)
        gpu::memset_async(dst + dst_bytes, 0, tail, stream);

    if (sh.kind == ShardKind::None || sh.kind == ShardKind::RowRange) {
        const std::byte* band = sh.kind == ShardKind::None ? src : src + uint64_t(sh.start) * src_rb;
        gpu::copy_async(dst, band, dst_bytes, stream);
        return;
    }

    stage.resize(dst_bytes);
    if (sh.kind == ShardKind::QkvBands) {
        const size_t band_dst_bytes = dst_bytes / 3;
        for (int64_t b = 0; b < 3; ++b) {
            const std::byte* band = src + uint64_t(b * sh.stride + sh.start) * src_rb;
            std::memcpy(stage.data() + size_t(b) * band_dst_bytes, band, band_dst_bytes);
        }
    } else { // ColRange
        const uint64_t col_off = row_bytes(*quant_info(w.tensor->type), sh.start);
        const uint64_t local_rb = row_bytes(*quant_info(w.tensor->type), sh.count);
        for (int64_t r = 0; r < w.n_out; ++r)
            std::memcpy(stage.data() + uint64_t(r) * local_rb, src + uint64_t(r) * src_rb + col_off, local_rb);
    }
    gpu::copy_async(dst, stage.data(), dst_bytes, stream);
}

} // namespace

Result<UploadedWeights> upload_vision_weights(const GgufModel& model, const Config& config, int device, int tp_rank,
                                              int tp_size) {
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
        const bool is_1d = w->tensor->n_dims == 1;
        if (sh.kind == ShardKind::RowRange)
            (is_1d ? w->n_in : w->n_out) = sh.count;
        else if (sh.kind == ShardKind::QkvBands)
            (is_1d ? w->n_in : w->n_out) = 3 * sh.count;
        else if (sh.kind == ShardKind::ColRange)
            w->n_in = sh.count;
    }

    for (const Weight* w : order) {
        if (w->tensor->n_dims == 2 && w->n_in % int64_t(quant_info(w->tensor->type)->block_elems) != 0)
            return make_error("{}: {} has a local row of {} values, which is not whole {} blocks", path,
                              w->tensor->name, w->n_in, quant_info(w->tensor->type)->name);
    }

    std::vector<uint64_t> offsets;
    offsets.reserve(order.size());
    uint64_t total = 0;
    uint64_t tensor_bytes = 0;
    for (const Weight* w : order) {
        total = align_up(total);
        offsets.push_back(total);
        total += storage_bytes(*w) + tail_bytes(*w);
        tensor_bytes += shards.contains(w) ? w->tensor->bytes / uint64_t(tp_size) : w->tensor->bytes;
    }

    AM_TRY(gpu::DeviceBuffer arena, gpu::DeviceBuffer::create(device, total));
    AM_TRY(gpu::Stream stream, gpu::Stream::create(device));
    auto* base = static_cast<std::byte*>(arena.data());
    std::vector<std::byte> stage;
    for (size_t i = 0; i < order.size(); ++i) {
        const auto it = shards.find(order[i]);
        const Shard sh = it != shards.end() ? it->second : Shard{};
        auto* dst = base + offsets[i];
        upload_one(*order[i], sh, dst, stage, stream);
        order[i]->data = dst;
    }
    stream.sync();

    return UploadedWeights{.weights = std::move(weights),
                           .arena = std::move(arena),
                           .tensor_bytes = tensor_bytes,
                           .type_summary = summarize_types(order)};
}

} // namespace am::vision
