#pragma once

// Conventions for every kernel entry point in this module:
// - A free function taking raw device pointers, explicit sizes and a cudaStream_t last. Kernels never
//   allocate, never synchronize, and know nothing about models, layers or where memory came from.
// - Activations are fp32, row-major [n_tokens, n] and contiguous unless a stride argument says otherwise.
//   This matches llama.cpp's CUDA path, so per-layer parity is exact up to accumulation order.
// - Weights are consumed in GGUF layout, described by WeightView or BankView.
// - Scratch memory comes from the caller as a Workspace sized by the matching *_workspace_bytes().
// - Every entry point must be capturable in a CUDA graph.
//
// The quantized matmul family is declared here. Model ops (norms, RoPE, GDN, QSA, HC, PLE, router,
// sampler) are added by their implementation tasks in their own headers, following these conventions.

#include "base/result.h"
#include "gguf/quant.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

struct WeightView {
    const void* data = nullptr; // device-accessible: VRAM or mapped pinned host memory (zero-copy)
    QuantType type = QuantType::F32;
    int64_t n_in = 0;  // ne[0]
    int64_t n_out = 0; // ne[1]
    uint64_t row_bytes = 0;
};

// n_matrices same-shaped matrices, e.g. an expert bank or a cache slot pool. Matrix i starts at
// data + i * matrix_bytes.
struct BankView {
    const void* data = nullptr;
    QuantType type = QuantType::F32;
    int64_t n_in = 0;
    int64_t n_out = 0;
    uint64_t row_bytes = 0;
    uint64_t matrix_bytes = 0;
    int64_t n_matrices = 0;
};

struct Workspace {
    void* data = nullptr;
    size_t bytes = 0;
};

// Once per device at startup, with the device current: sets the kernels' launch attributes, so that calls need
// none. Fails if this build has no device code for the device; the floor is SM 7.5 (int8 tensor cores).
Status init();

// Whether this build has GPU and CPU matmul kernels for `type`. The loader rejects models with unsupported types.
bool gpu_supports(QuantType type);
bool cpu_supports(QuantType type);
// Whether matmul_ids takes `type`: the quantized types of gpu_supports, not F32 or BF16. Expert banks are checked
// with this.
bool gpu_supports_ids(QuantType type);

// Contracts of the matmuls (violations call fatal() where checked):
// - Quantized types: n_in is a multiple of 256, n_out is at least 4, and rows (and matrices) are whole blocks apart.
//   The weights may be read in the 16-byte aligned chunks that contain their bytes.
// - Float types (F32, BF16; matmul only): n_in is a multiple of 64, any n_out, and the weights and every weight row
//   are 16-byte aligned (checked).
// - x is 16-byte aligned (checked), and so is every row (n_in * 4 bytes).
// - ws.data is 256-byte aligned (checked). Workspace sizes are for the current device and cover every call with
//   up to n_tokens tokens. Float types need none.

// y[t, o] = sum_i W[o, i] * x[t, i] for t < n_tokens. Float weights accumulate in fp32; BF16 batches past the
// small-batch kernels round x to bf16, as ggml's cuBLAS path does.
size_t matmul_workspace_bytes(QuantType type, int64_t n_in, int64_t n_tokens);
// `sched_tokens` (0 = n_tokens) only picks the launch decomposition: a caller that splits one token range into two
// launches of half the rows passes the original row count so both halves keep the full range's tile configuration.
void matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, Workspace ws, cudaStream_t stream,
            int64_t sched_tokens = 0);

// Routed matmul over a bank: for every token t and route j < n_routes, with m = ids[t * n_routes + j],
// y[(t * n_routes + j), o] = sum_i bank[m][o, i] * x[t, i]. Routes with m < 0 are skipped (their rows
// are left untouched), which lets one launch cover only the routes resident in a given bank. Other ids must be
// below bank.n_matrices. One call routes to at most max_used distinct matrices (n_matrices for an expert bank, the
// layer's expert count for a cache with more slots): tile shapes and per-matrix work follow it, not n_matrices, and
// the result depends only on which routes share a matrix, not on the ids themselves.
size_t matmul_ids_workspace_bytes(QuantType type, int64_t n_in, int64_t n_matrices, int64_t max_used, int64_t n_tokens,
                                  int n_routes);
void matmul_ids(const BankView& bank, int64_t max_used, const float* x, const int32_t* ids, int64_t n_tokens,
                int n_routes, float* y, Workspace ws, cudaStream_t stream);

// True when running a weight over `n_full` and then `n_half` = n_full / 2 tokens takes the same launch
// decomposition, so every output row is bit-identical (the two-chunk prefill pipeline's gate). Conservative: a
// shape-dependent split (stream-k grouping, a different tile configuration) reports false.
bool matmul_split_exact(QuantType type, int64_t n_out, int64_t n_in, int64_t n_full, int64_t n_half);
// The same for a routed bank call with `n_routes` routes per token over `n_matrices` matrices.
bool matmul_ids_split_exact(QuantType type, int64_t n_out, int64_t n_in, int64_t n_full, int64_t n_half,
                            int n_routes, int64_t n_matrices);

// Whether get_rows dequantizes `type` (Q8_0, IQ4_NL).
bool gpu_gathers(QuantType type);

// out[r, c] = table[ids[r], c] dequantized to f32, for r < n_ids and c < n_cols. Table rows are row_bytes apart and
// hold n_cols values (whole blocks); ids must be valid rows. The table may be in VRAM or mapped pinned host memory.
void get_rows(QuantType type, const void* table, uint64_t row_bytes, int64_t n_cols, const int32_t* ids, int64_t n_ids,
              float* out, cudaStream_t stream);

} // namespace am::kernels
