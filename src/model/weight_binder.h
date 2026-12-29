#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/dense_arena.h"

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

namespace am {

// What a dense tensor is used for, which fixes the types it may have.
enum class WeightRole {
    F32,    // F32 only: vectors (norm gammas, biases, scales) and F32-only matmuls (routers)
    Matrix, // a matmul weight: a type with GPU matmul kernels (quantized, F32, F16 or BF16)
    Conv,   // a depthwise conv weight: F32, F16 or BF16; F16 has no matmul
    Rows,   // gathered by row (token embeddings): a type get_rows handles
};

// Binds a GGUF's tensors to a family's weight roles, each at most once, checking shapes and types before anything is
// uploaded; afterwards the family checks that no tensor was left without a role.
class WeightBinder {
public:
    // Dense weights are appended to `dense` in binding order (a family's upload list).
    WeightBinder(const GgufModel& model, std::vector<DenseWeight*>& dense);

    // Looks up `name`, checks its shape and marks it bound. `hint` explains a missing tensor.
    Result<const TensorInfo*> take(const std::string& name, std::initializer_list<int64_t> shape,
                                   std::string_view hint = {});
    // Binds a dense weight of `role` and appends it to the upload list.
    Status dense(DenseWeight& w, const std::string& name, WeightRole role, std::initializer_list<int64_t> shape,
                 std::string_view hint = {});
    // A disk-backed gathered table (PLE / Engram): checks GPU gather support and even row width, and reads its
    // optional scalar .scale (1 when absent) without appending to the dense upload list.
    Status rows_table(const TensorInfo*& table, float& out_scale, const std::string& name,
                      std::initializer_list<int64_t> shape, std::string_view hint = {});
    // An expert bank: bound and checked before ExpertStore pins anything (the banks are most of the file). Does not
    // bind `<stem>.scale` (use the 4-arg overload unless the family owns that tensor itself, e.g. Gemma 4).
    Result<const TensorInfo*> bank(const std::string& name, std::initializer_list<int64_t> shape);
    // An expert bank plus its optional per-expert .scale tensor (nullptr when absent or not a tensor-scaled type).
    Status bank(const TensorInfo*& weight, const TensorInfo*& scale, const std::string& name,
                std::initializer_list<int64_t> shape);

    // The first tensor neither bound nor `ignored`, or nullptr.
    const TensorInfo* first_unbound(const std::function<bool(const TensorInfo&)>& ignored) const;

private:
    // Marks any `<stem>.input_scale` bound and logs a warning once: q8_1 quantizes activations dynamically.
    void ignore_input_scale(const std::string& name);
    // Binds and returns `<stem>.scale` if present (nullptr when absent). Fails if already bound or non-F32.
    Result<const TensorInfo*> take_scale(const std::string& name);
    // Binds and reads the optional scalar `<stem>.scale` (1 when absent).
    Status read_scalar_scale(float& out, const std::string& name);

    const GgufModel& m_;
    std::vector<DenseWeight*>& dense_;
    std::vector<bool> bound_;
    bool warned_input_scale_ = false;
};

} // namespace am
