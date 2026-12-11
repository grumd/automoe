#pragma once

// The oracle: single ops of unmodified upstream ggml (llama.cpp c59af87cb) on its CUDA backend, from host arrays.
// Linked only into tests labelled oracle; every kernel task compares its kernels against it.

#include <array>
#include <cstdint>
#include <functional>
#include <ggml.h>
#include <span>
#include <vector>

namespace am::oracle {

// One input of an op: a contiguous host array in ggml's shape (ne[0] varies fastest).
struct Input {
    ggml_type type = GGML_TYPE_F32;
    std::array<int64_t, 4> ne = {1, 1, 1, 1};
    const void* data = nullptr;
};

// Makes the op's result tensor from the input tensors, e.g. ggml_mul_mat(ctx, in[0], in[1]).
using BuildOp = std::function<ggml_tensor*(ggml_context* ctx, std::span<ggml_tensor* const> in)>;

// Computes the op on CUDA device 0 and returns its f32 result.
std::vector<float> run(std::span<const Input> inputs, const BuildOp& build);

// Builds a multi-output graph (e.g. router top-k returning ids and weights).
using BuildMultiOp = std::function<std::vector<ggml_tensor*>(ggml_context* ctx, std::span<ggml_tensor* const> in)>;

struct Output {
    ggml_type type = GGML_TYPE_F32;
    std::vector<uint8_t> bytes;

    std::vector<float> as_f32() const;
    std::vector<int32_t> as_i32() const;
};

std::vector<Output> run_multi(std::span<const Input> inputs, const BuildMultiOp& build);

// Seconds per op: a graph of n_ops copies of the op over the same inputs, computed reps times after 300 ms of
// warm-up (GPU clocks);
// the median wall-clock time of one compute (to synchronize) divided by n_ops.
double time_op(std::span<const Input> inputs, const BuildOp& build, int n_ops, int reps);

// ggml's reference quantization of n_rows rows of n_per_row values, on all cores.
std::vector<uint8_t> quantize(ggml_type type, std::span<const float> src, int64_t n_rows, int64_t n_per_row,
                              const float* imatrix = nullptr);

// Random weights in [-1, 1), quantized by quantize() in chunks so that large banks need little memory.
std::vector<uint8_t> random_quantized(ggml_type type, int64_t n_rows, int64_t n_per_row, uint64_t seed);

} // namespace am::oracle
