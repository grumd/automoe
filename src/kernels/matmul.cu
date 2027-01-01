// kernels::matmul and kernels::matmul_ids: picks mmvq, few-row MMQ or MMQ for quantized weights and mmvf, mmf or the
// tiled GEMM for float weights, like ggml_cuda_mul_mat and ggml_cuda_mul_mat_id at llama.cpp c59af87cb
// (ggml-cuda.cu), and carves the workspace for them.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/float/gemm.cuh"
#include "kernels/float/mmf.cuh"
#include "kernels/float/mmvf.cuh"
#include "kernels/kernels.h"
#include "kernels/quant/mmq.cuh"
#include "kernels/quant/mmq_few.cuh"
#include "kernels/quant/mmvq.cuh"
#include "kernels/quant/quantize.cuh"

#include <algorithm>
#include <mutex>

namespace am::kernels {

namespace {

// Path selection, as in ggml_cuda_mul_mat and ggml_cuda_mul_mat_id at c59af87cb, for SM 7.5 and newer.

int device_cc() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    return info.cc_major * 100 + info.cc_minor * 10;
}

// The most tokens for which mmvq beats MMQ in dense matmuls, where it differs from MMVQ_MAX_BATCH_SIZE
// (ggml_cuda_should_use_mmvq, by exact compute capability).
struct MmvqLimit {
    int cc;
    QuantType type;
    int max_tokens;
};
constexpr MmvqLimit mmvq_dense_limits[] = {
    {CC_ORIN, QuantType::Q4_K, 1},      {CC_ORIN, QuantType::Q5_K, 1},      {CC_ORIN, QuantType::Q6_K, 1},
    {CC_BLACKWELL, QuantType::Q4_K, 5}, {CC_BLACKWELL, QuantType::Q5_K, 6}, {CC_BLACKWELL, QuantType::Q6_K, 7},
};

int mmvq_max_tokens_dense(QuantType type) {
    const int cc = device_cc();
    for (const MmvqLimit& l : mmvq_dense_limits)
        if (l.type == type && l.cc == cc)
            return l.max_tokens;
    return MMVQ_MAX_BATCH_SIZE;
}

// Routed matmuls (get_mmvq_mmid_max_batch). Upstream applies the per-type Turing/Ampere tuning only when the device
// runs device code older than Ada; Ada and newer, Volta and older use MMVQ_MAX_BATCH_SIZE.
struct RoutedMmvqLimit {
    QuantType type;
    int max_tokens;
};
constexpr RoutedMmvqLimit routed_mmvq_limits[] = {
    {QuantType::Q2_K, 7}, {QuantType::Q3_K, 5}, {QuantType::IQ3_S, 6}, {QuantType::IQ3_XXS, 7}, {QuantType::IQ2_S, 7},
};

int mmvq_max_tokens_routed(QuantType type) {
    const int arch = highest_compiled_arch(device_cc());
    if (arch < CC_TURING || arch >= CC_ADA_LOVELACE)
        return MMVQ_MAX_BATCH_SIZE;
    for (const RoutedMmvqLimit& l : routed_mmvq_limits)
        if (l.type == type)
            return l.max_tokens;
    return MMVQ_MAX_BATCH_SIZE;
}

// The few-row MMQ runs on Ampere to Blackwell (ggml_cuda_mmq_few_min_ncols), but on GB10 only with GB10 device
// code (an L2 prefetch), which isn't ported.
bool few_row_device() {
    const int cc = device_cc();
    return highest_compiled_arch(cc) >= CC_AMPERE && cc < CC_RUBIN && cc != CC_GB10;
}

int few_min_tokens_dense(QuantType type) {
    switch (type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        return QuantTraits<QuantType::name>::few_min_tokens;
        AM_GPU_FEW_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        return 0;
    }
}

constexpr int64_t kFewMaxTokens = MMQ_FEW_MAX_NCG * MMQ_FEW_NCOLS;

bool is_float(QuantType type);

// Quantized types only.
const QuantInfo& checked_info(QuantType type, int64_t n_in, const char* what) {
    const QuantInfo* q = quant_info(type);
    if (!gpu_supports(type) || is_float(type) || q == nullptr)
        fatal("{}: no GPU kernel for this quant type", what);
    if (n_in <= 0 || n_in % q->block_elems != 0)
        fatal("{}: n_in {} is not a whole number of {} blocks", what, n_in, q->name);
    return *q;
}

int64_t blocks(const QuantInfo& q, uint64_t bytes, const char* what) {
    if (bytes % q.block_bytes != 0)
        fatal("{}: stride of {} bytes is not a whole number of blocks", what, bytes);
    return int64_t(bytes / q.block_bytes);
}

MmqDsLayout ds_layout(QuantType type) {
    switch (type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        return QuantTraits<QuantType::name>::ds_layout;
        AM_GPU_MMQ_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        fatal("matmul: no quantized activation layout for this type");
    }
}

MmqFewLayout few_layout(QuantType type) {
    switch (type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        return mmq_few_layout<QuantType::name>();
        AM_GPU_FEW_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        fatal("matmul: no quantized activation layout for this type");
    }
}

int64_t padded(int64_t n_in) {
    return AM_PAD(n_in, int64_t(MATRIX_ROW_PADDING));
}

size_t mmvq_y_bytes(int64_t n_in, int64_t n_tokens) {
    return size_t(n_tokens * padded(n_in) / QK8_1) * sizeof(block_q8_1);
}

// Carves consecutive 256-byte aligned pieces off a workspace; with data == nullptr it only adds up sizes.
class Carver {
public:
    explicit Carver(void* data) : base_(static_cast<char*>(data)) {}

    template <class T>
    T* take(size_t bytes) {
        T* p = base_ ? reinterpret_cast<T*>(base_ + used_) : nullptr;
        used_ += AM_PAD(bytes, size_t(256));
        return p;
    }
    size_t used() const { return used_; }

private:
    char* base_;
    size_t used_ = 0;
};

enum class Path { mmvq, few, mmq };

// Dense: the few-row MMQ from the type's threshold up to 24 tokens; routed: from one token past mmvq. Either way only
// where mmq_few_fits() (row length, alignment) and, routed, where the pair sort's two ints per matrix fit into the
// default shared memory. A type without an MMQ (none today) has no path past mmvq's token limit.
Path dense_path(const WeightView& w, int64_t n_tokens) {
    const int few_min = few_min_tokens_dense(w.type);
    if (few_min > 0 && n_tokens >= few_min && few_row_device() &&
        mmq_few_fits(w.type, w.n_in, w.n_out, n_tokens, false, w.data, w.row_bytes, w.row_bytes * uint64_t(w.n_out)))
        return Path::few;
    const int mmvq_max = mmvq_max_tokens_dense(w.type);
    if (n_tokens <= mmvq_max)
        return Path::mmvq;
    if (!gpu_has_mmq(w.type))
        fatal("matmul: {} has no MMQ kernel and mmvq handles at most {} tokens", quant_info(w.type)->name, mmvq_max);
    return Path::mmq;
}

Path routed_path(const BankView& b, int64_t n_tokens) {
    const int mmvq_max = mmvq_max_tokens_routed(b.type);
    if (n_tokens <= mmvq_max)
        return Path::mmvq;
    if (b.offsets == nullptr && few_row_device() &&
        size_t(2 * b.n_matrices + 1) * sizeof(int) <= gpu::current_device_info().smem_per_block &&
        mmq_few_fits(b.type, b.n_in, b.n_out, n_tokens, true, b.data, b.row_bytes, b.matrix_bytes))
        return Path::few;
    if (!gpu_has_mmq(b.type))
        fatal("matmul_ids: {} has no MMQ kernel and mmvq handles at most {} tokens", quant_info(b.type)->name,
              mmvq_max);
    return Path::mmq;
}

// The contracts of kernels.h that the kernels rely on.
void check_call(const float* x, const Workspace& ws, int64_t n_out, const char* what) {
    if (uintptr_t(x) % 16 != 0)
        fatal("{}: activations must be 16-byte aligned", what);
    if (uintptr_t(ws.data) % 256 != 0)
        fatal("{}: the workspace must be 256-byte aligned", what);
    if (n_out < 1)
        fatal("{}: n_out {} is not positive", what, n_out);
}

// The workspace pieces of each path.
struct DenseParts {
    void* y;
    float* fixup;
};

DenseParts carve_dense(Carver& c, Path path, int64_t n_in, int64_t n_tokens) {
    switch (path) {
    case Path::mmvq:
        return {c.take<void>(mmvq_y_bytes(n_in, n_tokens)), nullptr};
    case Path::few:
        return {c.take<void>(mmq_few_y_bytes(n_in, n_tokens)), nullptr};
    case Path::mmq:
        break;
    }
    void* y = c.take<void>(mmq_y_bytes(n_in, n_tokens));
    return {y, c.take<float>(mmq_fixup_bytes())};
}

// Routed MMQ adds the route sort. Sizes cover every tile width (ids_dst is padded by J - 1, tile_spec has one tile
// per J columns plus one per used matrix).
struct RoutedParts {
    void* y;
    float* fixup;
    int32_t* ids_src1_inv;
    int32_t* ids_dst;
    MmidTileSpec* tile_spec;
    void* sort;
    int* pairs;
};

// The most matrices a call can route to: what the tile shapes and the per-matrix work are sized by.
int64_t used_matrices(int64_t n_matrices, int64_t max_used, int64_t n_rows) {
    return std::max<int64_t>(1, std::min({n_matrices, max_used, n_rows}));
}

RoutedParts carve_routed(Carver& c, Path path, int64_t n_in, int64_t n_matrices, int64_t max_used, int64_t n_tokens,
                         int n_routes, bool x_per_route) {
    RoutedParts p{};
    const int64_t n_rows = n_tokens * n_routes;
    const int64_t n_used = used_matrices(n_matrices, max_used, n_rows);
    switch (path) {
    case Path::mmvq:
        p.y = c.take<void>(mmvq_y_bytes(n_in, x_per_route ? n_rows : n_tokens));
        return p;
    case Path::few: {
        const int npairs_max = mmq_few_npairs_max(n_used, n_tokens, n_routes);
        p.y = c.take<void>(mmq_few_id_y_bytes(n_in, npairs_max));
        p.pairs = c.take<int>(size_t(npairs_max) * MMQ_FEW_PAIR_INTS * sizeof(int));
        return p;
    }
    case Path::mmq:
        break;
    }
    p.y = c.take<void>(mmq_y_bytes(n_in, n_rows));
    p.fixup = c.take<float>(mmq_fixup_bytes());
    p.ids_src1_inv = c.take<int32_t>(size_t(n_rows) * sizeof(int32_t));
    p.ids_dst = c.take<int32_t>(size_t(n_rows + 127) * sizeof(int32_t));
    p.tile_spec = c.take<MmidTileSpec>(size_t((n_rows + 7) / 8 + n_used) * sizeof(MmidTileSpec));
    p.sort = c.take<void>(route_sort_workspace_bytes(n_matrices, n_used));
    return p;
}

void check_workspace(const Carver& c, const Workspace& ws, const char* what) {
    if (c.used() > ws.bytes)
        fatal("{}: workspace of {} bytes, needs {}", what, ws.bytes, c.used());
}

// ---------------------------------------------------------------------------------------------------------------------
// Float weights: the small-batch kernels as ggml_cuda_should_use_mmvf / ggml_cuda_should_use_mmf pick them for NVIDIA,
// then the tiled GEMM where ggml calls cuBLAS. ggml multiplies F32 weights on TF32 tensor cores from 4 tokens on (mmf
// and cuBLAS); automoe keeps them in fp32: mmvf, the multi-row mmvf, then the SIMT GEMM.

bool is_float(QuantType type) {
    return type == QuantType::F32 || type == QuantType::F16 || type == QuantType::BF16;
}

enum class FloatPath { mmvf, mmf, gemm };

// F16 and BF16 on tensor cores (mmf and the GEMM's mma kernel); F32, and the two before Ampere, stay on the SIMT cores.
bool float_tensor_cores(QuantType type, int cc) {
    return (type == QuantType::BF16 || type == QuantType::F16) && highest_compiled_arch(cc) >= CC_AMPERE;
}

// The crossover to the GEMM (kernels_matmul_bench "float matmul crossover"): it was slower than the
// small-batch kernels at every token count they take, except for BF16 on tensor cores past mmf's 16 tokens, where it
// beat the multi-row mmvf whenever that launched more blocks than one wave of the SMs. So: the GEMM past mmvf's 32
// tokens, and for BF16 on tensor cores past 16 tokens unless mmvf's blocks fit in one wave.
constexpr int64_t kFloatTcSmallMaxTokens = MMF_MAX_COLS;
constexpr int64_t kFloatSmallMaxTokens = MMVF_MAX_BATCH_SIZE;

FloatPath float_path(const WeightView& w, int64_t n_tokens) {
    const int cc = device_cc();
    const bool tensor_cores = float_tensor_cores(w.type, cc);
    if (n_tokens > kFloatSmallMaxTokens)
        return FloatPath::gemm;
    if (tensor_cores && n_tokens > kFloatTcSmallMaxTokens)
        return mul_mat_vec_f_blocks(w.n_out, int(n_tokens)) <= gpu::current_device_info().sm_count ? FloatPath::mmvf
                                                                                                   : FloatPath::gemm;
    if (tensor_cores && mmf_fits(w.n_in, w.n_out, n_tokens)) {
        // mmf tiles 32 rows per block, so with few rows and a long row mmvf (a block per row) wins at small batches.
        const bool blackwell = cc >= CC_BLACKWELL;
        const int64_t max_tokens = blackwell ? MMVF_ONE_ROW_MAX_BATCH_SIZE : 5;
        const int64_t max_k = blackwell ? 6144 : 4096;
        if (w.n_in >= 1024 && n_tokens <= max_tokens &&
            w.n_out * n_tokens * 256 <= gpu::current_device_info().sm_count * std::min(w.n_in, max_k))
            return FloatPath::mmvf;
        return n_tokens == 1 ? FloatPath::mmvf : FloatPath::mmf;
    }
    return FloatPath::mmvf;
}

// n_in is a multiple of 16 (the SIMT GEMM's K tile); mmf, whose K tile is 64, is only taken where mmf_fits says so, and
// the tensor-core GEMM zero-fills the tail of a K tile that runs past n_in (the vision FFN's down projection has
// n_in = 4304 = 269 * 16).
void check_float_call(const WeightView& w, const float* x, const Workspace& ws) {
    if (w.n_in % 16 != 0)
        fatal("matmul: n_in {} of a float matrix is not a multiple of 16", w.n_in);
    const uint64_t elem = w.type == QuantType::F32 ? 4 : 2;
    if (uintptr_t(w.data) % 16 != 0 || w.row_bytes % 16 != 0 || w.row_bytes % elem != 0 ||
        w.row_bytes < uint64_t(w.n_in) * elem)
        fatal("matmul: float weights must be 16-byte aligned with whole rows of at least n_in values");
    if (uintptr_t(x) % 16 != 0)
        fatal("matmul: activations must be 16-byte aligned");
    if (uintptr_t(ws.data) % 256 != 0)
        fatal("matmul: the workspace must be 256-byte aligned");
}

void float_matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, Workspace ws, cudaStream_t stream) {
    const int64_t stride_row = int64_t(w.row_bytes / (w.type == QuantType::F32 ? 4 : 2));
    const FloatPath path = float_path(w, n_tokens);
    switch (path) {
    case FloatPath::mmvf: {
        MmvfArgs a{};
        a.type = w.type;
        a.x = w.data;
        a.y = x;
        a.dst = y;
        a.ncols_x = w.n_in;
        a.nrows_x = w.n_out;
        a.ncols_dst = int(n_tokens);
        a.stride_row_x = stride_row;
        a.stride_col_y = w.n_in;
        a.stride_col_dst = w.n_out;
        mul_mat_vec_f(a, stream);
        return;
    }
    case FloatPath::mmf:
        mul_mat_f({w.type, w.data, x, y, w.n_in, w.n_out, int(n_tokens), stride_row, w.n_in, w.n_out}, stream);
        return;
    case FloatPath::gemm:
        gemm({w.type, w.data, x, y, w.n_in, w.n_out, n_tokens, stride_row, float_tensor_cores(w.type, device_cc()),
              ws.data, ws.bytes},
             stream);
        return;
    }
}

} // namespace

// Pre-warms the device's per-context local-memory pool to >= 256 B/thread while the GPU is idle so no kernel inside a
// multi-rank collective forward pass triggers an implicit local-memory resize sync mid-step.
__global__ void k_prewarm_local_memory(uint32_t* sink) {
    volatile uint32_t scratch[64];
    const uint32_t idx = threadIdx.x & 63u;
    scratch[idx] = idx;
    if (sink != nullptr)
        *sink = scratch[idx];
}

Status init() {
    const int cc = device_cc();
    if (highest_compiled_arch(cc) < CC_TURING)
        return make_error("kernels: no device code for SM {}.{} in this build (the matmuls need SM 7.5+ and a "
                          "matching CMAKE_CUDA_ARCHITECTURES)",
                          cc / 100, cc % 100 / 10);
    mmq_init();
    if (few_row_device())
        mmq_few_init();
    k_prewarm_local_memory<<<1, 1>>>(nullptr);
    gpu::check_last_error("kernels::init local-memory prewarm");
    static std::once_flag logged;
    std::call_once(logged, [] {
        log_info("kernels: crossovers (measured): float GEMM {} tokens, F16/BF16 tensor cores {} tokens",
                 kFloatSmallMaxTokens, kFloatTcSmallMaxTokens);
    });
    return {};
}

bool gpu_supports(QuantType type) {
    switch (type) {
#define AM_CASE_(name) case QuantType::name:
        AM_GPU_QUANT_TYPES(AM_CASE_)
#undef AM_CASE_
    case QuantType::F32:
    case QuantType::F16:
    case QuantType::BF16:
        return true;
    default:
        return false;
    }
}

bool gpu_supports_ids(QuantType type) {
    return gpu_supports(type);
}

bool gpu_has_mmq(QuantType type) {
    switch (type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        return true;
        AM_GPU_MMQ_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        return false;
    }
}

uint64_t matmul_tail_bytes(QuantType type, int64_t n_in) {
    const QuantInfo* q = quant_info(type);
    if (is_float(type) || q == nullptr || n_in % MMQ_ITER_K == 0)
        return 0;
    // MMQ loads MMQ_ITER_K / block_elems blocks per step, so a row's last step reads up to the next multiple of
    // MMQ_ITER_K; a 16-byte chunk that holds the last of those bytes may reach 15 bytes further.
    const uint64_t over = row_bytes(*q, AM_PAD(n_in, int64_t(MMQ_ITER_K))) - row_bytes(*q, n_in);
    return AM_PAD(over + 15, uint64_t(16));
}

// Every path that a call with up to n_tokens tokens may take, each at its largest token count.
size_t matmul_workspace_bytes(QuantType type, int64_t n_in, int64_t n_tokens) {
    if (is_float(type)) {
        // The float GEMM rounds x to the weight type once per call on the tensor-core path.
        return gemm_workspace_bytes(type, n_in, n_tokens);
    }
    size_t bytes = 0;
    const auto path_bytes = [&](Path path, int64_t n) {
        Carver c(nullptr);
        carve_dense(c, path, n_in, n);
        bytes = std::max(bytes, c.used());
    };
    path_bytes(Path::mmvq, std::min<int64_t>(n_tokens, mmvq_max_tokens_dense(type)));
    const int few_min = few_min_tokens_dense(type);
    if (few_min > 0 && n_tokens >= few_min)
        path_bytes(Path::few, std::min(n_tokens, kFewMaxTokens));
    if (n_tokens > mmvq_max_tokens_dense(type) && gpu_has_mmq(type))
        path_bytes(Path::mmq, n_tokens);
    return bytes;
}

namespace {

// The q8_1 bytes one path needs for a producer of n_in values and n_tokens tokens.
size_t path_q8_1_bytes(Path path, int64_t n_in, int64_t n_tokens) {
    switch (path) {
    case Path::mmvq:
        return mmvq_y_bytes(n_in, n_tokens);
    case Path::few:
        return mmq_few_y_bytes(n_in, n_tokens);
    case Path::mmq:
        break;
    }
    return mmq_y_bytes(n_in, n_tokens);
}

// The dense mmvq call for one weight matrix: its q8_1 (the shared producer's when that holds this input's copy, else
// the carved buffer), the quantize when the buffer is empty, and the kernel arguments. matmul and matmul_pair use it so
// the two cannot drift.
MmvqArgs dense_mmvq(Carver& c, const WeightView& w, int64_t stride_row, const float* x, Q8_1Activations* shared,
                    float* y, int64_t n_tokens, cudaStream_t stream) {
    const DenseParts parts = carve_dense(c, Path::mmvq, w.n_in, n_tokens);
    void* qy = parts.y;
    bool filled = false;
    if (shared != nullptr) {
        if (void* s = shared->slot(w.n_in, n_tokens, int(Path::mmvq) + 1, -1, filled); s != nullptr)
            qy = s;
    }
    if (!filled)
        quantize_row_q8_1(x, qy, w.n_in, w.n_in, padded(w.n_in), n_tokens, stream);
    MmvqArgs a{};
    a.type = w.type;
    a.x = w.data;
    a.y = qy;
    a.dst = y;
    a.ncols_x = int(w.n_in);
    a.nrows_x = int(w.n_out);
    a.ncols_dst = int(n_tokens);
    a.stride_row_x = int(stride_row);
    a.stride_col_y = int(padded(w.n_in) / QK8_1);
    a.stride_col_dst = int(w.n_out);
    a.nchannels_dst = 1;
    a.out_scale.dense = w.scale;
    return a;
}

void matmul_impl(const WeightView& w, const float* x, Q8_1Activations* shared, float* y, int64_t n_tokens, Workspace ws,
                 cudaStream_t stream) {
    if (is_float(w.type)) {
        check_float_call(w, x, ws);
        if (n_tokens > 0)
            float_matmul(w, x, y, n_tokens, ws, stream);
        return;
    }
    const QuantInfo& q = checked_info(w.type, w.n_in, "matmul");
    if (n_tokens <= 0)
        return;
    check_call(x, ws, w.n_out, "matmul");
    const Path path = dense_path(w, n_tokens);
    Carver c(ws.data);
    const int64_t stride_row = blocks(q, w.row_bytes, "matmul");
    if (path == Path::mmvq) {
        const MmvqArgs a = dense_mmvq(c, w, stride_row, x, shared, y, n_tokens, stream);
        check_workspace(c, ws, "matmul");
        mul_mat_vec_q(a, stream);
        return;
    }
    const DenseParts parts = carve_dense(c, path, w.n_in, n_tokens);
    check_workspace(c, ws, "matmul");

    // A consumer of a shared producer takes the q8_1 the first consumer left; otherwise it quantizes its own.
    void* qy = parts.y;
    bool filled = false;
    const int layout = path == Path::few ? int(few_layout(w.type)) : int(ds_layout(w.type));
    if (shared != nullptr) {
        if (void* s = shared->slot(w.n_in, n_tokens, int(path) + 1, layout, filled); s != nullptr)
            qy = s;
    }

    if (path == Path::few) {
        if (!filled)
            quantize_mmq_few_q8_1(x, qy, few_layout(w.type), w.n_in, w.n_in, n_tokens, stream);
        MmqFewArgs a{};
        a.type = w.type;
        a.x = static_cast<const char*>(w.data);
        a.y = static_cast<const int4*>(qy);
        a.dst = y;
        a.n_in = int(w.n_in);
        a.nrows_x = int(w.n_out);
        a.ncols_dst = int(n_tokens);
        a.stride_row_x = int64_t(w.row_bytes);
        a.stride_col_dst = int(w.n_out);
        a.out_scale.dense = w.scale;
        mul_mat_q_few(a, stream);
        return;
    }

    const bool fallback = mmq_needs_fallback(w.n_out);
    const int J = mmq_tile_width(w.type, n_tokens, fallback);
    if (!filled)
        quantize_mmq_q8_1(x, qy, ds_layout(w.type), w.n_in, w.n_in, padded(w.n_in), n_tokens, stream);
    MmqArgs a{};
    a.type = w.type;
    a.x = static_cast<const char*>(w.data);
    a.y = static_cast<const int*>(qy);
    a.dst = y;
    a.tmp_fixup = parts.fixup;
    a.ncols_x = w.n_in;
    a.nrows_x = w.n_out;
    a.ncols_dst = n_tokens;
    a.stride_row_x = stride_row;
    a.ncols_y = n_tokens;
    a.stride_col_dst = w.n_out;
    a.ntj = (n_tokens + J - 1) / J;
    a.J = J;
    a.out_scale.dense = w.scale;
    mul_mat_q(a, stream);
}

} // namespace

size_t q8_1_bytes(int64_t n_in, int64_t n_tokens) {
    size_t bytes = std::max(path_q8_1_bytes(Path::mmvq, n_in, n_tokens), path_q8_1_bytes(Path::mmq, n_in, n_tokens));
    if (n_in % QK_K == 0)
        bytes = std::max(bytes, path_q8_1_bytes(Path::few, n_in, n_tokens));
    return bytes;
}

int q8_1_shared_max_tokens() {
    // The producers the model fuses feed dense Q8_0 matmuls; the few-row path starts at the type's threshold. A
    // device without the few-row kernels keeps mmvq up to its batch limit.
    const int mmvq_max = mmvq_max_tokens_dense(QuantType::Q8_0);
    const int few_min = few_min_tokens_dense(QuantType::Q8_0);
    if (few_min > 0 && few_row_device())
        return std::min(mmvq_max, few_min - 1);
    return mmvq_max;
}

void* Q8_1Activations::slot(int64_t n_in, int64_t n_tokens, int path, int layout, bool& filled) {
    if (buffer_ == nullptr || path_q8_1_bytes(Path(path - 1), n_in, n_tokens) > bytes_)
        return nullptr;
    filled = path_ == path && layout_ == layout && n_in_ == n_in && n_tokens_ == n_tokens;
    if (!filled) {
        n_in_ = n_in;
        n_tokens_ = n_tokens;
        path_ = path;
        layout_ = layout;
    }
    return buffer_;
}

void Q8_1Activations::set_filled_mmvq(const Q8_1Out& q8_1, int64_t n_tokens) {
    if (q8_1.data != buffer_)
        fatal("Q8_1Activations: the producer wrote {}, the consumers read {}", q8_1.data, buffer_);
    const size_t needed = q8_1.n_in > 0 && n_tokens > 0 ? path_q8_1_bytes(Path::mmvq, q8_1.n_in, n_tokens) : SIZE_MAX;
    if (needed > bytes_)
        fatal("Q8_1Activations: a {} x {} mmvq copy needs {} B, the buffer holds {}", q8_1.n_in, n_tokens, needed,
              bytes_);
    n_in_ = q8_1.n_in;
    n_tokens_ = n_tokens;
    path_ = int(Path::mmvq) + 1;
    layout_ = -1;
}

void matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, Workspace ws, cudaStream_t stream) {
    matmul_impl(w, x, nullptr, y, n_tokens, ws, stream);
}

void matmul(const WeightView& w, Q8_1Activations& qx, float* y, int64_t n_tokens, Workspace ws, cudaStream_t stream) {
    matmul_impl(w, qx.x(), &qx, y, n_tokens, ws, stream);
}

void matmul_pair(const WeightView& w0, const WeightView& w1, Q8_1Activations& qx, float* y0, float* y1,
                 int64_t n_tokens, Workspace ws, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    const bool pairable = w0.type == w1.type && !is_float(w0.type) && w0.n_in == w1.n_in &&
                          w0.row_bytes == w1.row_bytes && n_tokens <= MMVQ_MAX_BATCH_SIZE &&
                          dense_path(w0, n_tokens) == Path::mmvq && dense_path(w1, n_tokens) == Path::mmvq;
    if (!pairable) {
        matmul(w0, qx, y0, n_tokens, ws, stream);
        matmul(w1, qx, y1, n_tokens, ws, stream);
        return;
    }
    const QuantInfo& q = checked_info(w0.type, w0.n_in, "matmul_pair");
    check_call(qx.x(), ws, w0.n_out, "matmul_pair");
    check_call(qx.x(), ws, w1.n_out, "matmul_pair");
    Carver c(ws.data);
    const int64_t stride_row = blocks(q, w0.row_bytes, "matmul_pair");
    const MmvqArgs a = dense_mmvq(c, w0, stride_row, qx.x(), &qx, y0, n_tokens, stream);
    MmvqArgs b = a;
    b.x = w1.data;
    b.dst = y1;
    b.nrows_x = int(w1.n_out);
    b.stride_col_dst = int(w1.n_out);
    b.out_scale.dense = w1.scale;
    check_workspace(c, ws, "matmul_pair");
    if (!mmvq_pair_fits(a, b))
        fatal("matmul_pair: the two calls do not fit the paired kernel");
    mul_mat_vec_q_pair(a, b, stream);
}

namespace {

// Whether a quantized matrix takes the dense mmvq path for n_tokens, as matmul_impl would dispatch it.
bool quant_mmvq_eligible(const WeightView& w, int64_t n_tokens) {
    return !is_float(w.type) && gpu_supports(w.type) && n_tokens <= MMVQ_MAX_BATCH_SIZE &&
           dense_path(w, n_tokens) == Path::mmvq;
}

// Whether a float matrix takes the small-batch matvec path for n_tokens, as float_matmul would dispatch it.
bool float_mmvf_eligible(const WeightView& w, int64_t n_tokens) {
    return n_tokens <= MMVF_ONE_ROW_MAX_BATCH_SIZE && is_float(w.type) && float_path(w, n_tokens) == FloatPath::mmvf;
}

// Whether a float matrix takes the tensor-core GEMM (the path that rounds x into workspace), as float_matmul would
// dispatch it.
bool float_gemm_eligible(const WeightView& w, int64_t n_tokens) {
    return is_float(w.type) && float_tensor_cores(w.type, device_cc()) && float_path(w, n_tokens) == FloatPath::gemm;
}

// One fused launch over `idx` (same type and n_in, all on the mmvf path).
void float_matmul_multi(const WeightView* w, float* const* dst, const int* idx, int count, const float* x,
                        int64_t n_tokens, cudaStream_t stream) {
    const void* xp[MMVF_MAX_MATRICES] = {};
    int64_t nrows[MMVF_MAX_MATRICES] = {};
    int64_t stride[MMVF_MAX_MATRICES] = {};
    float* out[MMVF_MAX_MATRICES] = {};
    for (int m = 0; m < count; ++m) {
        const WeightView& wm = w[idx[m]];
        const uint64_t elem = wm.type == QuantType::F32 ? 4 : 2;
        xp[m] = wm.data;
        nrows[m] = wm.n_out;
        stride[m] = int64_t(wm.row_bytes / elem);
        out[m] = dst[idx[m]];
    }
    MmvfMultiArgs a{};
    a.type = w[idx[0]].type;
    a.x = xp;
    a.nrows_x = nrows;
    a.stride_row_x = stride;
    a.dst = out;
    a.y = x;
    a.ncols_x = w[idx[0]].n_in;
    a.n_matrices = count;
    a.ncols_dst = int(n_tokens);
    a.stride_col_y = w[idx[0]].n_in;
    mul_mat_vec_f_multi(a, stream);
}

} // namespace

size_t matmul_multi_workspace_bytes(const WeightView* w, int n_matrices, int64_t n_tokens) {
    if (n_matrices <= 0 || n_tokens <= 0)
        return 0;
    size_t bytes = 0;
    for (int m = 0; m < n_matrices; ++m)
        bytes = std::max(bytes, matmul_workspace_bytes(w[m].type, w[m].n_in, n_tokens));
    return bytes;
}

void matmul_multi(const WeightView* w, float* const* y, int n_matrices, const float* x, int64_t n_tokens, Workspace ws,
                  cudaStream_t stream) {
    if (n_tokens <= 0 || n_matrices <= 0)
        return;
    if (n_matrices > kMatmulMultiMax)
        fatal("matmul_multi: {} matrices (at most {})", n_matrices, kMatmulMultiMax);
    for (int m = 1; m < n_matrices; ++m)
        if (w[m].n_in != w[0].n_in)
            fatal("matmul_multi: matrix {} has n_in {}, matrix 0 has {}", m, w[m].n_in, w[0].n_in);
    static_assert(kMatmulMultiMax <= kMmvqMultiMax);
    bool done[kMatmulMultiMax] = {};

    // Quantized mmvq pass first: all mmvq-eligible matrices share one q8_1 copy in ws before any non-mmvq matrix can
    // reuse ws. Same-(type, row_bytes) subsets fuse into one mul_mat_vec_q_multi launch.
    bool mmvq_elig[kMatmulMultiMax] = {};
    int64_t mmvq_stride_row[kMatmulMultiMax] = {};
    int mmvq_count = 0;
    for (int m = 0; m < n_matrices; ++m) {
        if (quant_mmvq_eligible(w[m], n_tokens)) {
            const QuantInfo& q = checked_info(w[m].type, w[m].n_in, "matmul_multi");
            check_call(x, ws, w[m].n_out, "matmul_multi");
            mmvq_stride_row[m] = blocks(q, w[m].row_bytes, "matmul_multi");
            mmvq_elig[m] = true;
            ++mmvq_count;
        }
    }
    if (mmvq_count > 0) {
        Carver c(ws.data);
        void* qy_shared = carve_dense(c, Path::mmvq, w[0].n_in, n_tokens).y;
        check_workspace(c, ws, "matmul_multi");
        quantize_row_q8_1(x, qy_shared, w[0].n_in, w[0].n_in, padded(w[0].n_in), n_tokens, stream);
        const int blocks_y = int(padded(w[0].n_in) / QK8_1);
        for (int i = 0; i < n_matrices; ++i) {
            if (done[i] || !mmvq_elig[i])
                continue;
            int idx[kMatmulMultiMax];
            int count = 0;
            for (int j = i; j < n_matrices; ++j) {
                if (!done[j] && mmvq_elig[j] && w[j].type == w[i].type && w[j].row_bytes == w[i].row_bytes) {
                    idx[count++] = j;
                    done[j] = true;
                }
            }
            if (count >= 2) {
                MmvqMultiArgs a{};
                a.type = w[i].type;
                a.y = qy_shared;
                a.ncols_x = int(w[i].n_in);
                a.ncols_dst = int(n_tokens);
                a.stride_row_x = int(mmvq_stride_row[i]);
                a.stride_col_y = blocks_y;
                a.n_matrices = count;
                for (int k = 0; k < count; ++k) {
                    const int m = idx[k];
                    a.x[k] = w[m].data;
                    a.dst[k] = y[m];
                    a.nrows_x[k] = int(w[m].n_out);
                    a.stride_col_dst[k] = int(w[m].n_out);
                    a.out_scale[k] = w[m].scale;
                }
                mul_mat_vec_q_multi(a, stream);
            } else {
                const int m = idx[0];
                const WeightView& wm = w[m];
                MmvqArgs a{};
                a.type = wm.type;
                a.x = wm.data;
                a.y = qy_shared;
                a.dst = y[m];
                a.ncols_x = int(wm.n_in);
                a.nrows_x = int(wm.n_out);
                a.ncols_dst = int(n_tokens);
                a.stride_row_x = int(mmvq_stride_row[m]);
                a.stride_col_y = blocks_y;
                a.stride_col_dst = int(wm.n_out);
                a.nchannels_dst = 1;
                a.out_scale.dense = wm.scale;
                mul_mat_vec_q(a, stream);
            }
        }
    }

    for (int i = 0; i < n_matrices; ++i) {
        if (done[i])
            continue;
        if (float_mmvf_eligible(w[i], n_tokens)) {
            int idx[kMatmulMultiMax];
            int count = 0;
            for (int j = i; j < n_matrices; ++j)
                if (!done[j] && w[j].type == w[i].type && w[j].n_in == w[i].n_in &&
                    float_mmvf_eligible(w[j], n_tokens)) {
                    idx[count++] = j;
                }
            if (count >= 2) {
                for (int k = 0; k < count; ++k) {
                    check_float_call(w[idx[k]], x, ws);
                    done[idx[k]] = true;
                }
                float_matmul_multi(w, y, idx, count, x, n_tokens, stream);
                continue;
            }
        }
        if (float_gemm_eligible(w[i], n_tokens)) {
            int idx[kMatmulMultiMax];
            int count = 0;
            for (int j = i; j < n_matrices; ++j)
                if (!done[j] && w[j].type == w[i].type && w[j].n_in == w[i].n_in &&
                    float_gemm_eligible(w[j], n_tokens)) {
                    idx[count++] = j;
                }
            if (count >= 2) {
                const size_t need = gemm_workspace_bytes(w[i].type, w[i].n_in, n_tokens);
                if (ws.data == nullptr || ws.bytes < need)
                    fatal("matmul_multi: rounding x for {} rows x {} columns needs {} workspace bytes, got {}",
                          n_tokens, w[i].n_in, need, ws.bytes);
                for (int k = 0; k < count; ++k) {
                    check_float_call(w[idx[k]], x, ws);
                    done[idx[k]] = true;
                }
                gemm_round_x(w[i].type, x, w[i].n_in, n_tokens, ws.data, stream);
                const uint64_t elem = w[i].type == QuantType::F32 ? 4 : 2;
                for (int k = 0; k < count; ++k) {
                    const WeightView& wm = w[idx[k]];
                    GemmArgs ga{};
                    ga.type = wm.type;
                    ga.w = wm.data;
                    ga.x = x;
                    ga.y = y[idx[k]];
                    ga.n_in = wm.n_in;
                    ga.n_out = wm.n_out;
                    ga.n_tokens = n_tokens;
                    ga.stride_row_w = int64_t(wm.row_bytes / elem);
                    ga.tensor_cores = true;
                    ga.ws = ws.data;
                    ga.ws_bytes = ws.bytes;
                    ga.x_rounded = ws.data;
                    gemm(ga, stream);
                }
                continue;
            }
        }
        done[i] = true;
        matmul(w[i], x, y[i], n_tokens, ws, stream);
    }
}

size_t matmul_ids_workspace_bytes(QuantType type, int64_t n_in, int64_t n_matrices, int64_t max_used, int64_t n_tokens,
                                  int n_routes, bool x_per_route) {
    if (is_float(type))
        return 0; // the routed float kernel has no workspace
    size_t bytes = 0;
    const auto path_bytes = [&](Path path, int64_t n, int r, bool per_route) {
        Carver c(nullptr);
        carve_routed(c, path, n_in, n_matrices, max_used, n, r, per_route);
        bytes = std::max(bytes, c.used());
    };
    const int64_t mmvq_max = mmvq_max_tokens_routed(type);
    path_bytes(Path::mmvq, std::min(n_tokens, mmvq_max), n_routes, x_per_route);
    if (n_tokens > mmvq_max && gpu_has_mmq(type)) {
        // x_per_route flattens to (n_tokens * n_routes, 1) once n_tokens exceeds the mmvq cutoff.
        const int64_t n_non_mmvq = x_per_route ? n_tokens * n_routes : n_tokens;
        const int r_non_mmvq = x_per_route ? 1 : n_routes;
        path_bytes(Path::few, std::min(n_non_mmvq, kFewMaxTokens), r_non_mmvq, false);
        path_bytes(Path::mmq, n_non_mmvq, r_non_mmvq, false);
    }
    return bytes;
}

namespace {

// Float expert banks take the routed mmvf family: one block per (row group, token x route column), weights widened
// to fp32 and the activations of that token summed in fp32. This is the bank path for BF16 experts (the MTP block of
// 16 bit quants); it needs no workspace.
void matmul_ids_float(const BankView& bank, const float* x, const int32_t* ids, int64_t n_tokens, int n_routes,
                      float* y, cudaStream_t stream) {
    if (n_tokens <= 0 || n_routes <= 0)
        return;
    const uint64_t elem = bank.type == QuantType::F32 ? 4 : 2;
    if (bank.n_in % 2 != 0)
        fatal("matmul_ids: n_in {} of a float bank is odd", bank.n_in);
    if (uintptr_t(x) % 16 != 0)
        fatal("matmul_ids: activations must be 16-byte aligned");
    if (bank.row_bytes % elem != 0 || bank.matrix_bytes % elem != 0 || bank.row_bytes < uint64_t(bank.n_in) * elem)
        fatal("matmul_ids: float bank rows must be whole elements");
    MmvfArgs a{};
    a.type = bank.type;
    a.x = bank.data;
    a.x_offsets = bank.offsets;
    a.y = x;
    a.ids = ids;
    a.dst = y;
    a.ncols_x = bank.n_in;
    a.nrows_x = bank.n_out;
    a.ncols_dst = int(n_tokens);
    a.stride_row_x = int64_t(bank.row_bytes / elem);
    a.stride_channel_x = int64_t(bank.matrix_bytes / elem);
    a.stride_channel_dst = bank.n_out;
    a.ids_stride = n_routes;
    mul_mat_vec_f(a, stream);
}

void matmul_ids_impl(const BankView& bank, int64_t max_used, const float* x, Q8_1Activations* shared,
                     const int32_t* ids, int64_t n_tokens, int n_routes, float* y, Workspace ws, bool x_per_route,
                     cudaStream_t stream) {
    if (is_float(bank.type)) {
        (void)shared;
        if (x_per_route) {
            n_tokens *= n_routes;
            n_routes = 1;
        }
        matmul_ids_float(bank, x, ids, n_tokens, n_routes, y, stream);
        return;
    }
    const QuantInfo& q = checked_info(bank.type, bank.n_in, "matmul_ids");
    if (n_tokens <= 0 || n_routes <= 0)
        return;
    check_call(x, ws, bank.n_out, "matmul_ids");
    Path path = routed_path(bank, n_tokens);
    if (x_per_route && path != Path::mmvq) {
        // Re-pick path after flattening so few-row MMQ limits apply to n_tokens * n_routes.
        n_tokens *= n_routes;
        n_routes = 1;
        x_per_route = false;
        path = routed_path(bank, n_tokens);
    }
    Carver c(ws.data);
    const RoutedParts parts =
        carve_routed(c, path, bank.n_in, bank.n_matrices, max_used, n_tokens, n_routes, x_per_route);
    const int64_t n_used = used_matrices(bank.n_matrices, max_used, n_tokens * n_routes);
    check_workspace(c, ws, "matmul_ids");
    const int64_t stride_row = blocks(q, bank.row_bytes, "matmul_ids");
    const int64_t stride_matrix = blocks(q, bank.matrix_bytes, "matmul_ids");

    switch (path) {
    case Path::mmvq: {
        // The routed mmvq layout is the dense one's (one row per token), so a caller that already quantized x for
        // its dense consumers shares it here. When x_per_route is set each (token, route) has its own activation row
        // and cannot share a dense copy. The route layouts below depend on the ids and are never shared.
        const int64_t q_rows = x_per_route ? n_tokens * n_routes : n_tokens;
        void* qy = parts.y;
        bool filled = false;
        if (shared != nullptr && !x_per_route) {
            if (void* s = shared->slot(bank.n_in, n_tokens, int(Path::mmvq) + 1, -1, filled); s != nullptr)
                qy = s;
        }
        if (!filled)
            quantize_row_q8_1(x, qy, bank.n_in, bank.n_in, padded(bank.n_in), q_rows, stream);
        const int blocks_y = int(padded(bank.n_in) / QK8_1);
        MmvqArgs a{};
        a.type = bank.type;
        a.x = bank.data;
        a.x_offsets = bank.offsets;
        a.y = qy;
        a.ids = ids;
        a.dst = y;
        a.ncols_x = int(bank.n_in);
        a.nrows_x = int(bank.n_out);
        a.ncols_dst = int(n_tokens);
        a.stride_row_x = int(stride_row);
        a.stride_col_y = x_per_route ? n_routes * blocks_y : blocks_y;
        a.stride_col_dst = int(n_routes * bank.n_out);
        a.nchannels_dst = n_routes;
        a.stride_channel_x = int(stride_matrix);
        a.stride_channel_dst = int(bank.n_out);
        a.ids_stride = n_routes;
        a.stride_channel_y = x_per_route ? blocks_y : 0;
        a.out_scale = {.per_expert = bank.scales, .expert_ids = bank.scale_ids};
        mul_mat_vec_q(a, stream);
        return;
    }
    case Path::few: {
        const int npairs_max = mmq_few_npairs_max(n_used, n_tokens, n_routes);
        quantize_mmq_few_id_q8_1(x, ids, parts.y, parts.pairs, ds_layout(bank.type), bank.n_in, bank.n_in,
                                 int(bank.n_matrices), n_routes, int(n_tokens), npairs_max, stream);
        MmqFewArgs a{};
        a.type = bank.type;
        a.x = static_cast<const char*>(bank.data);
        a.y = static_cast<const int4*>(parts.y);
        a.pairs = parts.pairs;
        a.dst = y;
        a.n_in = int(bank.n_in);
        a.nrows_x = int(bank.n_out);
        a.ncols_dst = n_routes;
        a.stride_row_x = int64_t(bank.row_bytes);
        a.stride_col_dst = int(bank.n_out);
        a.stride_channel_x = int64_t(bank.matrix_bytes);
        a.stride_channel_dst = int(n_routes * bank.n_out);
        a.npairs_max = npairs_max;
        a.out_scale = {.per_expert = bank.scales, .expert_ids = bank.scale_ids};
        mul_mat_q_few(a, stream);
        return;
    }
    case Path::mmq:
        break;
    }

    // Each used matrix sees n_tokens * n_routes / n_used columns on average.
    const int64_t n_rows = n_tokens * n_routes;
    const bool fallback = mmq_needs_fallback(bank.n_out);
    const int J = mmq_tile_width(bank.type, (n_rows + n_used - 1) / n_used, fallback);
    route_sort(ids, parts.ids_src1_inv, parts.ids_dst, parts.tile_spec, parts.sort, int(bank.n_matrices), int(n_used),
               int(n_rows), J, stream);
    quantize_scatter_mmq_q8_1(x, parts.ids_src1_inv, parts.y, ds_layout(bank.type), bank.n_in, bank.n_in,
                              padded(bank.n_in), n_tokens, n_rows, n_routes, stream);
    MmqArgs a{};
    a.type = bank.type;
    a.x = static_cast<const char*>(bank.data);
    a.x_offsets = bank.offsets;
    a.y = static_cast<const int*>(parts.y);
    a.ids_dst = parts.ids_dst;
    a.tile_spec = parts.tile_spec;
    a.dst = y;
    a.tmp_fixup = parts.fixup;
    a.ncols_x = bank.n_in;
    a.nrows_x = bank.n_out;
    a.ncols_dst = n_rows;
    a.stride_row_x = stride_row;
    a.ncols_y = n_rows;
    a.stride_col_dst = bank.n_out;
    a.stride_channel_x = stride_matrix;
    a.ntj = (n_rows + J - 1) / J + n_used;
    a.J = J;
    a.out_scale = {.per_expert = bank.scales, .expert_ids = bank.scale_ids};
    mul_mat_q(a, stream);
}

} // namespace

void matmul_ids(const BankView& bank, int64_t max_used, const float* x, const int32_t* ids, int64_t n_tokens,
                int n_routes, float* y, Workspace ws, cudaStream_t stream, bool x_per_route) {
    matmul_ids_impl(bank, max_used, x, nullptr, ids, n_tokens, n_routes, y, ws, x_per_route, stream);
}

void matmul_ids(const BankView& bank, int64_t max_used, Q8_1Activations& qx, const int32_t* ids, int64_t n_tokens,
                int n_routes, float* y, Workspace ws, cudaStream_t stream) {
    matmul_ids_impl(bank, max_used, qx.x(), &qx, ids, n_tokens, n_routes, y, ws, false, stream);
}

} // namespace am::kernels
