#include "model/weight_binder.h"

#include "kernels/kernels.h"

#include <algorithm>
#include <array>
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

const TensorInfo* WeightBinder::first_unbound(const std::function<bool(const TensorInfo&)>& ignored) const {
    for (size_t i = 0; i < bound_.size(); ++i)
        if (!bound_[i] && !ignored(m_.tensors()[i]))
            return &m_.tensors()[i];
    return nullptr;
}

} // namespace am
