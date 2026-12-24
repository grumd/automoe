#include "model/nemochonk/vision/vision_weights.h"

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

namespace am::nemochonk::vision {

namespace {

std::string shape_str(std::span<const int64_t> ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i)
        s += std::format("{}{}", i ? ", " : "", ne[i]);
    return s + "]";
}

enum class Role {
    F32,    // norms and biases
    Vector, // the unused [IMG_BREAK] text embedding
    Matmul, // the tower, merger and adapter matmuls
    Patch,  // the patch conv kernel
};

bool type_ok(Role role, QuantType type) {
    switch (role) {
    case Role::F32:
        return type == QuantType::F32;
    case Role::Vector:
        return type == QuantType::F32 || type == QuantType::F16 || type == QuantType::BF16;
    case Role::Matmul:
        return type == QuantType::F32 || type == QuantType::BF16 || type == QuantType::F16 ||
               type == QuantType::Q8_0;
    case Role::Patch:
        return type == QuantType::F32 || type == QuantType::F16 || type == QuantType::BF16;
    }
    return false;
}

std::string_view expected_types(Role role) {
    switch (role) {
    case Role::F32:
        return "F32";
    case Role::Vector:
        return "F32, F16 or BF16";
    case Role::Matmul:
        return "F32, BF16, F16 or Q8_0";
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
                bool required = true, bool upload = true) {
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
        w.n_in = t->ne[0];
        w.n_out = t->ne[1];
        if (upload)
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
    const int64_t merged_in = int64_t(c.spatial_merge) * c.spatial_merge * hidden;
    const int64_t projection = c.projection_dim;
    const auto block = [](int il, std::string_view part) { return std::format("v.blk.{}.{}", il, part); };

    AM_CHECK(b.bind(w.patch_embd, "v.patch_embd.weight", Role::Patch, {c.patch, c.patch, 3, hidden}));
    AM_CHECK(b.bind(w.patch_bias, "v.patch_embd.bias", Role::F32, {hidden}, /*required=*/false));
    AM_CHECK(b.bind(w.pre_ln, "v.pre_ln.weight", Role::F32, {hidden}));

    w.blocks.resize(size_t(c.block_count));
    for (int il = 0; il < c.block_count; ++il) {
        BlockWeights& bq = w.blocks[size_t(il)];
        AM_CHECK(b.bind(bq.ln1_weight, block(il, "ln1.weight"), Role::F32, {hidden}));
        AM_CHECK(b.bind(bq.ln2_weight, block(il, "ln2.weight"), Role::F32, {hidden}));
        AM_CHECK(b.bind(bq.attn_q, block(il, "attn_q.weight"), Role::Matmul, {hidden, hidden}));
        AM_CHECK(b.bind(bq.attn_k, block(il, "attn_k.weight"), Role::Matmul, {hidden, hidden}));
        AM_CHECK(b.bind(bq.attn_v, block(il, "attn_v.weight"), Role::Matmul, {hidden, hidden}));
        AM_CHECK(b.bind(bq.attn_out, block(il, "attn_out.weight"), Role::Matmul, {hidden, hidden}));
        AM_CHECK(b.bind(bq.ffn_gate, block(il, "ffn_gate.weight"), Role::Matmul, {hidden, c.ffn}));
        AM_CHECK(b.bind(bq.ffn_up, block(il, "ffn_up.weight"), Role::Matmul, {hidden, c.ffn}));
        AM_CHECK(b.bind(bq.ffn_down, block(il, "ffn_down.weight"), Role::Matmul, {c.ffn, hidden}));
    }

    AM_CHECK(b.bind(w.pre_mm_norm, "mm.input_norm.weight", Role::F32, {hidden}));
    AM_CHECK(b.bind(w.patch_merger, "mm.patch_merger.weight", Role::Matmul, {merged_in, hidden}));
    AM_CHECK(b.bind(w.adapter_in, "mm.1.weight", Role::Matmul, {hidden, projection}));
    AM_CHECK(b.bind(w.adapter_in_bias, "mm.1.bias", Role::F32, {projection}, /*required=*/false));
    AM_CHECK(b.bind(w.adapter_out, "mm.2.weight", Role::Matmul, {projection, projection}));
    AM_CHECK(b.bind(w.adapter_out_bias, "mm.2.bias", Role::F32, {projection}, /*required=*/false));
    AM_CHECK(b.bind(w.img_break, "v.token_embd.img_break", Role::Vector, {projection}, /*required=*/false,
                    /*upload=*/false));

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

size_t storage_bytes(const Weight& w) {
    if (w.tensor->n_dims == 1)
        return size_t(w.n_in) * sizeof(float);
    if (w.tensor->n_dims > 2)
        return w.tensor->bytes;
    return size_t(w.n_out) * row_bytes(*quant_info(w.tensor->type), w.n_in);
}

uint64_t tail_bytes(const Weight& w) {
    return w.tensor->n_dims == 2 ? kernels::matmul_tail_bytes(w.tensor->type, w.n_in) : 0;
}

enum class ShardKind { None, RowRange, ColRange };

struct Shard {
    ShardKind kind = ShardKind::None;
    int64_t start = 0;
    int64_t count = 0;
    Shard() = default;
    Shard(ShardKind k, int64_t s, int64_t c) : kind(k), start(s), count(c) {}
};

std::unordered_map<const Weight*, Shard> make_tp_shards(const Config& c, const Weights& w, int tp_rank, int tp_size) {
    std::unordered_map<const Weight*, Shard> shards;
    if (tp_size <= 1)
        return shards;
    const int64_t local_hidden = c.hidden / tp_size;
    const am::vision::TpSlice ffn = am::vision::tp_aligned_slice(c.ffn, tp_rank, tp_size);
    const am::vision::TpSlice proj = am::vision::tp_aligned_slice(c.projection_dim, tp_rank, tp_size);
    const int64_t hidden_start = int64_t(tp_rank) * local_hidden;
    const int64_t local_merged_in = local_hidden * c.spatial_merge * c.spatial_merge;
    for (const BlockWeights& b : w.blocks) {
        shards[&b.attn_q] = {ShardKind::RowRange, hidden_start, local_hidden};
        shards[&b.attn_k] = {ShardKind::RowRange, hidden_start, local_hidden};
        shards[&b.attn_v] = {ShardKind::RowRange, hidden_start, local_hidden};
        shards[&b.attn_out] = {ShardKind::ColRange, hidden_start, local_hidden};
        shards[&b.ffn_gate] = {ShardKind::RowRange, ffn.start, ffn.count};
        shards[&b.ffn_up] = {ShardKind::RowRange, ffn.start, ffn.count};
        shards[&b.ffn_down] = {ShardKind::ColRange, ffn.start, ffn.count};
    }
    shards[&w.patch_merger] = {ShardKind::ColRange, hidden_start * int64_t(c.spatial_merge) * c.spatial_merge,
                              local_merged_in};
    shards[&w.adapter_in] = {ShardKind::RowRange, proj.start, proj.count};
    if (w.adapter_in_bias.tensor != nullptr)
        shards[&w.adapter_in_bias] = {ShardKind::RowRange, proj.start, proj.count};
    shards[&w.adapter_out] = {ShardKind::ColRange, proj.start, proj.count};
    return shards;
}

Status upload_one(const Weight& w, const Shard& sh, const DenseArena& arena, size_t i, DenseUploader& uploader,
                  std::vector<std::byte>& src_buf, std::vector<std::byte>& dst_buf) {
    const bool is_1d = w.tensor->n_dims == 1;
    const size_t dst_bytes = storage_bytes(w);
    const uint64_t src_rb = is_1d ? sizeof(float) : row_bytes(*quant_info(w.tensor->type), w.tensor->ne[0]);

    if (sh.kind == ShardKind::None || sh.kind == ShardKind::RowRange) {
        const uint64_t off = sh.kind == ShardKind::None ? 0 : uint64_t(sh.start) * src_rb;
        return uploader.upload_range(arena, i, *w.tensor, off);
    }

    src_buf.resize(size_t(w.tensor->bytes));
    AM_CHECK(read_tensor_range(*w.tensor, 0, src_buf));
    drop_tensor_cache(*w.tensor);
    dst_buf.resize(dst_bytes);
    const std::byte* src = src_buf.data();
    const uint64_t col_off = row_bytes(*quant_info(w.tensor->type), sh.start);
    const uint64_t local_rb = row_bytes(*quant_info(w.tensor->type), sh.count);
    for (int64_t r = 0; r < w.n_out; ++r)
        std::memcpy(dst_buf.data() + uint64_t(r) * local_rb, src + uint64_t(r) * src_rb + col_off, local_rb);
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
        const bool is_1d = w->tensor->n_dims == 1;
        if (sh.kind == ShardKind::RowRange)
            (is_1d ? w->n_in : w->n_out) = sh.count;
        else if (sh.kind == ShardKind::ColRange)
            w->n_in = sh.count;
    }

    for (const Weight* w : order) {
        if (w->tensor->n_dims != 2)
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

} // namespace am::nemochonk::vision
