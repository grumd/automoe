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
#include "kernels/q8_1_out.h"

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
    float scale = 1.0f;       // optional per-tensor output scale (NVFP4 weight_scale_2)
    float input_scale = 0.0f; // optional calibrated input scale for opt-in W4A4 (0 -> dynamic)
};

// n_matrices same-shaped matrices, e.g. an expert bank or a cache slot pool. Matrix i starts at
// static_cast<const char*>(data) + offsets[i] when offsets != nullptr, else data + i * matrix_bytes.
// Using byte offsets off `data` preserves global __restrict__ provenance so NVCC keeps LDG.E weight loads.
struct BankView {
    const void* data = nullptr;
    QuantType type = QuantType::F32;
    int64_t n_in = 0;
    int64_t n_out = 0;
    uint64_t row_bytes = 0;
    uint64_t matrix_bytes = 0;
    int64_t n_matrices = 0;
    const int64_t* offsets = nullptr;    // optional device array [n_matrices] of signed byte offsets from `data`
    const float* scales = nullptr;       // optional device array of per-expert FP32 output scales (NVFP4)
    const float* input_scales = nullptr; // optional device array of per-expert FP32 input scales (NVFP4 W4A4)
    const int32_t* scale_ids = nullptr;  // optional device array [n_rows] indexing scales/input_scales (nullptr -> ids)
};

struct Workspace {
    void* data = nullptr;
    size_t bytes = 0;
};

// Once per device at startup, with the device current: sets the kernels' launch attributes, so that calls need
// none. Fails if this build has no device code for the device; the floor is SM 7.5 (int8 tensor cores).
Status init();

// Opt-in native Blackwell (sm_120+) W4A4 NVFP4/MXFP4 tensor-core activations. Strictly off by default because 4-bit
// activation quantization can reduce precision relative to the default BF16/FP16 path. On non-Blackwell GPUs or
// builds without sm_120 device code, native_fp4_available() is false and calls stay on the default path.
void set_native_fp4(bool enabled);
bool native_fp4_enabled();
bool native_fp4_available();

// Whether this build has GPU and CPU matmul kernels for `type`. The loader rejects models with unsupported types.
bool gpu_supports(QuantType type);
bool cpu_supports(QuantType type);
// Whether matmul_ids takes `type`: every type of gpu_supports. Quantized banks take the routed mmvq/MMQ paths;
// F32, F16 and BF16 banks take the routed float matmul (no workspace). Expert banks are checked with this.
bool gpu_supports_ids(QuantType type);

// Whether `type` has an MMQ, and with it a dense or bank path past mmvq's token limit (AM_GPU_MMQ_TYPES).
bool gpu_has_mmq(QuantType type);

// The bytes past the end of a matrix of n_in-value rows that the matmuls may read (the zero tail below), rounded up
// to cover the 16-byte chunks that contain them; 0 for float types and for n_in a multiple of 256. A buffer holding
// such matrices keeps this many zeroed bytes after its last matrix.
uint64_t matmul_tail_bytes(QuantType type, int64_t n_in);

// Contracts of the matmuls (violations call fatal() where checked):
// - Quantized types: n_in is a whole number of blocks, n_out is at least 4, and rows (and matrices) are whole blocks
//   apart. The weights may be read in the 16-byte aligned chunks that contain their bytes.
// - Zero tail (quantized types whose n_in is not a multiple of 256): MMQ steps through every row 256 values at a
//   time, so it reads up to matmul_tail_bytes() past the end of each row against zero activations (ggml's padding
//   contract). Inside a matrix those bytes are the next row; past the last row of each matrix they must be readable
//   and decode to finite values: zeros, or the next matrix of the same type in a bank.
// - Float types (F32, F16, BF16; matmul only): n_in is a multiple of 16, any n_out, and the weights and every weight
//   row are 16-byte aligned (checked).
// - x is 16-byte aligned (checked), and so is every row (n_in * 4 bytes).
// - ws.data is 256-byte aligned (checked). Workspace sizes are for the current device and cover every call with
//   up to n_tokens tokens. F32 dense weights and routed float banks need none; BF16/F16 dense matmuls past the
//   small-batch paths use a rounded-to-T copy of x and size it with matmul_workspace_bytes.

// The q8_1 copy of one activation buffer, shared by several of its q8_1 consumers. The model makes one per producer
// (the contents of x must not change while it lives) and hands it to every consumer: the first one quantizes the
// layout its path needs, the rest reuse it, so those bytes are quantized once instead of once per consumer. A
// consumer whose path or layout differs quantizes its own copy, exactly as before. `buffer` is q8_1_bytes() of
// fixed device memory (a step buffer), so captured decode graphs and the two-chunk prefill halves keep their
// addresses.
class Q8_1Activations {
public:
    Q8_1Activations(const float* x, void* buffer, size_t bytes) : x_(x), buffer_(buffer), bytes_(bytes) {}
    const float* x() const { return x_; }

    // The matmuls' side of the buffer: the slot a consumer's q8_1 lives in, and whether it is already there; null
    // when the buffer cannot hold the path, so the consumer quantizes its own. `path` is Path plus one (0 when
    // empty), `layout` an MmqDsLayout. Not for model code.
    void* slot(int64_t n_in, int64_t n_tokens, int path, int layout, bool& filled);

    // Records that the producer already wrote q8_1's mmvq layout of x into the buffer, so the first mmvq consumer
    // skips its quantize (a consumer on another path still quantizes its own).
    void set_filled_mmvq(const Q8_1Out& q8_1, int64_t n_tokens);

private:
    const float* x_ = nullptr;
    void* buffer_ = nullptr;
    size_t bytes_ = 0;
    // What the buffer holds. Only the enqueue that fills it changes this, so a captured graph records one quantize
    // per layout.
    int64_t n_in_ = 0;
    int64_t n_tokens_ = 0;
    int path_ = 0;
    int layout_ = -1;
};

// Bytes of the shared q8_1 buffer for a producer of n_in-wide rows and at most n_tokens tokens: the largest of the
// layouts a consumer may ask for.
size_t q8_1_bytes(int64_t n_in, int64_t n_tokens);

// The most tokens for which a producer's q8_1 copy is consumed: the dense Q8_0 consumers (the activations the model
// fuses) all take the mmvq path up to this width on this device. A step past it must not ask producers to write the
// copy (a consumer would fall back to its own quantization).
int q8_1_shared_max_tokens();

// y[t, o] = sum_i W[o, i] * x[t, i] for t < n_tokens. Float weights accumulate in fp32; F16 and BF16 batches past
// the small-batch kernels round x to the weight's type, as ggml's cuBLAS path does.
size_t matmul_workspace_bytes(QuantType type, int64_t n_in, int64_t n_tokens);
void matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, Workspace ws, cudaStream_t stream);
// The same matmul, taking x's q8_1 from `qx` when qx already holds the layout this consumer's path needs, and
// quantizing it there otherwise (see Q8_1Activations).
void matmul(const WeightView& w, Q8_1Activations& qx, float* y, int64_t n_tokens, Workspace ws, cudaStream_t stream);

// Two matmuls that read the same activations (the model's qkv/beta, k/v and gate/up pairs), quantizing x once: one
// mmvq launch over both weight matrices when both take the mmvq path, two matmul calls otherwise. Same workspace
// size as one matmul.
void matmul_pair(const WeightView& w0, const WeightView& w1, Q8_1Activations& qx, float* y0, float* y1,
                 int64_t n_tokens, Workspace ws, cudaStream_t stream);

// Up to kMatmulMultiMax matmuls that share the same activations x (same n_in). Same-type subsets that all take the
// small-batch float matvec path (n_tokens <= 8) run as one fused mul_mat_vec_f_multi launch reading x once, and
// same-type BF16/F16 subsets on the tensor-core GEMM path share one rounded copy of x in ws for the whole call
// (matrices needing rounding or another type run separately). Anything not fused runs the individual matmul calls in
// order, reusing ws.
constexpr int kMatmulMultiMax = 6;
size_t matmul_multi_workspace_bytes(const WeightView* w, int n_matrices, int64_t n_tokens);
void matmul_multi(const WeightView* w, float* const* y, int n_matrices, const float* x, int64_t n_tokens, Workspace ws,
                  cudaStream_t stream);

// Routed matmul over a bank: for every token t and route j < n_routes, with m = ids[t * n_routes + j],
// y[(t * n_routes + j), o] = sum_i bank[m][o, i] * x[t, i]. When x_per_route is true, each route reads its own
// activation row x[(t * n_routes + j), i] (as in MoE down projection), so quantized mmvq dispatch still keys on the
// true token count n_tokens instead of n_tokens * n_routes; larger batches and non-mmvq bank types flatten to
// (n_tokens * n_routes, 1). Routes with m < 0 are skipped (their rows are left untouched), which lets one launch
// cover only the routes resident in a given bank. Other ids must be below bank.n_matrices. One call routes to at
// most max_used distinct matrices (n_matrices for an expert bank, the layer's expert count for a cache with more
// slots): tile shapes and per-matrix work follow it, not n_matrices, and the result depends only on which routes
// share a matrix, not on the ids themselves.
size_t matmul_ids_workspace_bytes(QuantType type, int64_t n_in, int64_t n_matrices, int64_t max_used, int64_t n_tokens,
                                  int n_routes, bool x_per_route = false);
void matmul_ids(const BankView& bank, int64_t max_used, const float* x, const int32_t* ids, int64_t n_tokens,
                int n_routes, float* y, Workspace ws, cudaStream_t stream, bool x_per_route = false);
// As above, reusing qx's q8_1 on the mmvq path (the route layouts depend on the ids and are never shared).
void matmul_ids(const BankView& bank, int64_t max_used, Q8_1Activations& qx, const int32_t* ids, int64_t n_tokens,
                int n_routes, float* y, Workspace ws, cudaStream_t stream);

// Whether get_rows dequantizes `type` (the AM_GPU_GATHER_TYPES set, quant_types.h).
bool gpu_gathers(QuantType type);

// out[r, c] = table[ids[r], c] dequantized to f32, for r < n_ids and c < n_cols. Table rows are row_bytes apart and
// hold n_cols values (an even count of whole blocks); ids must be valid rows. The table may be in VRAM or mapped
// pinned host memory.
void get_rows(QuantType type, const void* table, uint64_t row_bytes, int64_t n_cols, const int32_t* ids, int64_t n_ids,
              float* out, cudaStream_t stream);

} // namespace am::kernels
