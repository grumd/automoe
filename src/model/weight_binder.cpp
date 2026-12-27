#include "model/weight_binder.h"

#include "kernels/kernels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <span>

namespace am {

namespace {

std::string shape_str(std::span<const int64_t> ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i)
        s += std::format("{}{}", i ? ", " : "", ne[i]);
    return s + "]";
}

bool is_float(QuantType t) {
    return t == QuantType::F32 || t == QuantType::F16 || t == QuantType::BF16;
}

std::string replace_weight_suffix(std::string_view name, std::string_view suffix) {
    if (name.ends_with(".weight"))
        return std::string(name.substr(0, name.size() - 7)) + std::string(suffix);
    return {};
}

} // namespace

WeightBinder::WeightBinder(const GgufModel& model, std::vector<DenseWeight*>& dense)
    : m_(model), dense_(dense), bound_(model.tensors().size(), false) {}

Result<const TensorInfo*> WeightBinder::take(const std::string& name, std::initializer_list<int64_t> shape,
                                             std::string_view hint) {
    const TensorInfo* t = m_.tensor(name);
    if (t == nullptr)
        return make_error("missing tensor '{}'{}{}", name, hint.empty() ? "" : ": ", hint);
    bound_[size_t(t - m_.tensors().data())] = true;
    std::array<int64_t, 4> want{1, 1, 1, 1};
    std::ranges::copy(shape, want.begin());
    if (t->ne != want)
        return make_error("tensor '{}' has shape {}, expected {}", name,
                          shape_str(std::span(t->ne).first(size_t(t->n_dims))),
                          shape_str(std::span(want).first(shape.size())));
    return t;
}

Status WeightBinder::dense(DenseWeight& w, const std::string& name, WeightRole role,
                           std::initializer_list<int64_t> shape, std::string_view hint) {
    AM_TRY(w.tensor, take(name, shape, hint));
    const QuantType type = w.tensor->type;
    const std::string_view type_name = quant_info(type)->name;
    if (role == WeightRole::F32 && type != QuantType::F32)
        return make_error("tensor '{}' has type {}, expected F32", name, type_name);
    if (role == WeightRole::Matrix && !kernels::gpu_supports(type))
        return make_error("tensor '{}' has type {}, which has no GPU matmul", name, type_name);
    if (role == WeightRole::Conv && !is_float(type))
        return make_error("tensor '{}' has type {}, expected F32, F16 or BF16", name, type_name);
    if (role == WeightRole::Rows && !kernels::gpu_gathers(type))
        return make_error("tensor '{}' has type {}, which has no GPU row gather", name, type_name);
    if (role == WeightRole::Matrix && type == QuantType::NVFP4) {
        auto bind_scalar = [&](std::string_view suffix, float& dst) -> Status {
            const std::string sname = replace_weight_suffix(name, suffix);
            if (sname.empty())
                return {};
            const TensorInfo* st = m_.tensor(sname);
            if (st == nullptr)
                return {};
            const size_t idx = size_t(st - m_.tensors().data());
            if (bound_[idx])
                return {};
            if (st->type != QuantType::F32)
                return make_error("scale tensor '{}' has type {}, expected F32", sname, quant_info(st->type)->name);
            if (st->ne != std::array<int64_t, 4>{1, 1, 1, 1})
                return make_error("scale tensor '{}' has shape {}, expected [1]", sname,
                                  shape_str(std::span(st->ne).first(size_t(st->n_dims))));
            float val = 1.0f;
            AM_CHECK(read_tensor_range(*st, 0, &val, sizeof(val)));
            if (!std::isfinite(val))
                return make_error("scale tensor '{}' has non-finite value", sname);
            bound_[idx] = true;
            dst = val;
            return {};
        };
        AM_CHECK(bind_scalar(".scale", w.scale));
        AM_CHECK(bind_scalar(".input_scale", w.input_scale));
    }
    dense_.push_back(&w);
    return {};
}

Result<const TensorInfo*> WeightBinder::bank(const std::string& name, std::initializer_list<int64_t> shape) {
    AM_TRY(const TensorInfo* t, take(name, shape));
    if (!kernels::gpu_supports_ids(t->type))
        return make_error("expert bank '{}' has type {}, which has no GPU expert matmul", name,
                          quant_info(t->type)->name);
    return t;
}

Status WeightBinder::bank(const TensorInfo*& weight, const TensorInfo*& scale, const TensorInfo*& input_scale,
                          const std::string& name, std::initializer_list<int64_t> shape) {
    AM_TRY(weight, bank(name, shape));
    scale = nullptr;
    input_scale = nullptr;
    if (weight->type != QuantType::NVFP4)
        return {};
    const int64_t n_exp = weight->ne[2];
    auto bind_bank_scale = [&](std::string_view suffix, const TensorInfo*& dst) -> Status {
        const std::string sname = replace_weight_suffix(name, suffix);
        if (sname.empty())
            return {};
        const TensorInfo* st = m_.tensor(sname);
        if (st == nullptr)
            return {};
        const size_t idx = size_t(st - m_.tensors().data());
        if (bound_[idx])
            return {};
        if (st->type != QuantType::F32)
            return make_error("scale tensor '{}' has type {}, expected F32", sname, quant_info(st->type)->name);
        const std::array<int64_t, 4> want_vec{n_exp, 1, 1, 1};
        const std::array<int64_t, 4> want_scalar{1, 1, 1, 1};
        if (st->ne != want_vec && st->ne != want_scalar)
            return make_error("scale tensor '{}' has shape {}, expected [{}] or [1]", sname,
                              shape_str(std::span(st->ne).first(size_t(st->n_dims))), n_exp);
        bound_[idx] = true;
        dst = st;
        return {};
    };
    AM_CHECK(bind_bank_scale(".scale", scale));
    AM_CHECK(bind_bank_scale(".input_scale", input_scale));
    return {};
}

const TensorInfo* WeightBinder::first_unbound(const std::function<bool(const TensorInfo&)>& ignored) const {
    for (size_t i = 0; i < bound_.size(); ++i)
        if (!bound_[i] && !ignored(m_.tensors()[i]))
            return &m_.tensors()[i];
    return nullptr;
}

} // namespace am
