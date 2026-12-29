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
        AM_TRY(const TensorInfo* st, take_scale(name));
        if (st != nullptr) {
            if (st->ne != std::array<int64_t, 4>{1, 1, 1, 1})
                return make_error("scale tensor '{}' has shape {}, expected [1]", st->name,
                                  shape_str(std::span(st->ne).first(size_t(st->n_dims))));
            AM_CHECK(read_tensor_range(*st, 0, &w.scale, sizeof(w.scale)));
            if (!std::isfinite(w.scale))
                return make_error("scale tensor '{}' has non-finite value", st->name);
        }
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

Status WeightBinder::bank(const TensorInfo*& weight, const TensorInfo*& scale, const std::string& name,
                          std::initializer_list<int64_t> shape) {
    AM_TRY(weight, bank(name, shape));
    scale = nullptr;
    if (weight->type != QuantType::NVFP4)
        return {};
    AM_TRY(scale, take_scale(name));
    const int64_t n_exp = weight->ne[2];
    if (scale != nullptr && scale->ne != std::array<int64_t, 4>{n_exp, 1, 1, 1} &&
        scale->ne != std::array<int64_t, 4>{1, 1, 1, 1})
        return make_error("scale tensor '{}' has shape {}, expected [{}] or [1]", scale->name,
                          shape_str(std::span(scale->ne).first(size_t(scale->n_dims))), n_exp);
    return {};
}

Result<const TensorInfo*> WeightBinder::take_scale(const std::string& name) {
    constexpr std::string_view kWeight = ".weight";
    if (!name.ends_with(kWeight))
        return nullptr;
    const std::string stem = name.substr(0, name.size() - kWeight.size());
    const auto bind = [&](const TensorInfo* t) { bound_[size_t(t - m_.tensors().data())] = true; };
    if (const TensorInfo* t = m_.tensor(stem + ".input_scale"); t != nullptr)
        bind(t);
    const TensorInfo* t = m_.tensor(stem + ".scale");
    if (t == nullptr)
        return nullptr;
    if (t->type != QuantType::F32)
        return make_error("scale tensor '{}' has type {}, expected F32", t->name, quant_info(t->type)->name);
    bind(t);
    return t;
}

const TensorInfo* WeightBinder::first_unbound(const std::function<bool(const TensorInfo&)>& ignored) const {
    for (size_t i = 0; i < bound_.size(); ++i)
        if (!bound_[i] && !ignored(m_.tensors()[i]))
            return &m_.tensors()[i];
    return nullptr;
}

} // namespace am
