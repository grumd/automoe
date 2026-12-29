#include "model/weight_binder.h"

#include "base/log.h"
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
    const size_t idx = size_t(t - m_.tensors().data());
    if (bound_[idx])
        return make_error("tensor '{}' was already bound to another role", name);
    bound_[idx] = true;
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
    w.scale = 1.0f;
    if (role == WeightRole::Matrix || role == WeightRole::Rows) {
        ignore_input_scale(name);
        if (role == WeightRole::Rows || quant_has_tensor_scale(type))
            AM_CHECK(read_scalar_scale(w.scale, name));
    }
    dense_.push_back(&w);
    return {};
}

Status WeightBinder::rows_table(const TensorInfo*& table, float& out_scale, const std::string& name,
                                std::initializer_list<int64_t> shape, std::string_view hint) {
    AM_TRY(table, take(name, shape, hint));
    const QuantType type = table->type;
    const std::string_view type_name = quant_info(type)->name;
    if (!kernels::gpu_gathers(type))
        return make_error("tensor '{}' has type {}, which has no GPU row gather", name, type_name);
    if (table->ne[0] % 2 != 0)
        return make_error("tensor '{}' has type {} with row width {}, expected a multiple of 2 values", name, type_name,
                          table->ne[0]);
    ignore_input_scale(name);
    return read_scalar_scale(out_scale, name);
}

Result<const TensorInfo*> WeightBinder::bank(const std::string& name, std::initializer_list<int64_t> shape) {
    AM_TRY(const TensorInfo* t, take(name, shape));
    if (!kernels::gpu_supports_ids(t->type))
        return make_error("expert bank '{}' has type {}, which has no GPU expert matmul", name,
                          quant_info(t->type)->name);
    ignore_input_scale(name);
    return t;
}

Status WeightBinder::bank(const TensorInfo*& weight, const TensorInfo*& scale, const std::string& name,
                          std::initializer_list<int64_t> shape) {
    AM_TRY(weight, bank(name, shape));
    scale = nullptr;
    if (!quant_has_tensor_scale(weight->type))
        return {};
    AM_TRY(scale, take_scale(name));
    const int64_t n_exp = weight->ne[2];
    if (scale != nullptr && scale->ne != std::array<int64_t, 4>{n_exp, 1, 1, 1} &&
        scale->ne != std::array<int64_t, 4>{1, 1, 1, 1})
        return make_error("scale tensor '{}' has shape {}, expected [{}] or [1]", scale->name,
                          shape_str(std::span(scale->ne).first(size_t(scale->n_dims))), n_exp);
    return {};
}

void WeightBinder::ignore_input_scale(const std::string& name) {
    constexpr std::string_view kWeight = ".weight";
    if (!name.ends_with(kWeight))
        return;
    const std::string stem = name.substr(0, name.size() - kWeight.size());
    const TensorInfo* t = m_.tensor(stem + ".input_scale");
    if (t == nullptr)
        return;
    const size_t idx = size_t(t - m_.tensors().data());
    if (bound_[idx])
        return;
    bound_[idx] = true;
    if (!warned_input_scale_) {
        log_warn("model: ignoring .input_scale tensors (e.g. '{}'); activations are quantized dynamically", t->name);
        warned_input_scale_ = true;
    }
}

Result<const TensorInfo*> WeightBinder::take_scale(const std::string& name) {
    constexpr std::string_view kWeight = ".weight";
    if (!name.ends_with(kWeight))
        return nullptr;
    const std::string stem = name.substr(0, name.size() - kWeight.size());
    const TensorInfo* t = m_.tensor(stem + ".scale");
    if (t == nullptr)
        return nullptr;
    const size_t idx = size_t(t - m_.tensors().data());
    if (bound_[idx])
        return make_error("scale tensor '{}' was already bound to another role", t->name);
    if (t->type != QuantType::F32)
        return make_error("scale tensor '{}' has type {}, expected F32", t->name, quant_info(t->type)->name);
    bound_[idx] = true;
    return t;
}

Status WeightBinder::read_scalar_scale(float& out, const std::string& name) {
    out = 1.0f;
    AM_TRY(const TensorInfo* st, take_scale(name));
    if (st == nullptr)
        return {};
    if (st->ne != std::array<int64_t, 4>{1, 1, 1, 1})
        return make_error("scale tensor '{}' has shape {}, expected [1]", st->name,
                          shape_str(std::span(st->ne).first(size_t(st->n_dims))));
    AM_CHECK(read_tensor_range(*st, 0, &out, sizeof(out)));
    if (!std::isfinite(out))
        return make_error("scale tensor '{}' has non-finite value", st->name);
    return {};
}

const TensorInfo* WeightBinder::first_unbound(const std::function<bool(const TensorInfo&)>& ignored) const {
    for (size_t i = 0; i < bound_.size(); ++i)
        if (!bound_[i] && !ignored(m_.tensors()[i]))
            return &m_.tensors()[i];
    return nullptr;
}

} // namespace am
