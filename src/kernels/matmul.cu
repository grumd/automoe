// kernels::matmul and kernels::matmul_ids: picks mmvq, few-row MMQ or MMQ for quantized weights and mmvf, mmf or the
// tiled GEMM for float weights, like ggml_cuda_mul_mat and ggml_cuda_mul_mat_id at llama.cpp c59af87cb
// (ggml-cuda.cu), and carves the workspace for them.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/float/gemm.cuh"
#include "kernels/float/mmf.cuh"
#include "kernels/float/mmvf.cuh"
#include "kernels/gdn.h"
#include "kernels/kernels.h"
#include "kernels/qsa.h"
#include "kernels/quant/mmq.cuh"
#include "kernels/quant/mmq_few.cuh"
#include "kernels/quant/mmvq.cuh"
#include "kernels/quant/quantize.cuh"

#include <algorithm>
#include <limits>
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

// Routed matmuls (get_mmvq_mmid_max_batch): the default for these types on every architecture from Turing on.
constexpr int64_t kMmvqMaxTokensRouted = MMVQ_MAX_BATCH_SIZE;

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
        AM_GPU_QUANT_TYPES(AM_CASE_)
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
    if (n_in % MMQ_ITER_K != 0)
        fatal("{}: n_in {} is not a multiple of {}", what, n_in, MMQ_ITER_K);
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
        AM_GPU_QUANT_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        fatal("matmul: no GPU kernel for this quant type");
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
// default shared memory.
Path dense_path(const WeightView& w, int64_t n_tokens) {
    const int few_min = few_min_tokens_dense(w.type);
    if (few_min > 0 && n_tokens >= few_min && few_row_device() &&
        mmq_few_fits(w.type, w.n_in, w.n_out, n_tokens, false, w.data, w.row_bytes, w.row_bytes * uint64_t(w.n_out)))
        return Path::few;
    return n_tokens <= mmvq_max_tokens_dense(w.type) ? Path::mmvq : Path::mmq;
}

Path routed_path(const BankView& b, int64_t n_tokens) {
    if (n_tokens <= kMmvqMaxTokensRouted)
        return Path::mmvq;
    if (few_row_device() && size_t(2 * b.n_matrices + 1) * sizeof(int) <= gpu::current_device_info().smem_per_block &&
        mmq_few_fits(b.type, b.n_in, b.n_out, n_tokens, true, b.data, b.row_bytes, b.matrix_bytes))
        return Path::few;
    return Path::mmq;
}

// The contracts of kernels.h that the kernels rely on.
void check_call(const float* x, const Workspace& ws, int64_t n_out, const char* what) {
    if (uintptr_t(x) % 16 != 0)
        fatal("{}: activations must be 16-byte aligned", what);
    if (uintptr_t(ws.data) % 256 != 0)
        fatal("{}: the workspace must be 256-byte aligned", what);
    // mmvq's last row group of up to 4 rows moves back into the matrix instead of reading past it.
    if (n_out < 4)
        fatal("{}: n_out {} is below 4", what, n_out);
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
                         int n_routes) {
    RoutedParts p{};
    const int64_t n_used = used_matrices(n_matrices, max_used, n_tokens * n_routes);
    switch (path) {
    case Path::mmvq:
        p.y = c.take<void>(mmvq_y_bytes(n_in, n_tokens));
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
    const int64_t n_rows = n_tokens * n_routes;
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
    return type == QuantType::F32 || type == QuantType::BF16;
}

enum class FloatPath { mmvf, mmf, gemm };

// BF16 on tensor cores (mmf and the GEMM's mma kernel); F32, and BF16 before Ampere, stay on the SIMT cores.
bool bf16_tensor_cores(int cc) {
    return highest_compiled_arch(cc) >= CC_AMPERE;
}

// The crossover to the GEMM (kernels_matmul_bench "float matmul crossover"): it was slower than the
// small-batch kernels at every token count they take, except for BF16 on tensor cores past mmf's 16 tokens, where it
// beat the multi-row mmvf whenever that launched more blocks than one wave of the SMs. So: the GEMM past mmvf's 32
// tokens, and for BF16 on tensor cores past 16 tokens unless mmvf's blocks fit in one wave.
constexpr int64_t kFloatTcSmallMaxTokens = MMF_MAX_COLS;
constexpr int64_t kFloatSmallMaxTokens = MMVF_MAX_BATCH_SIZE;

FloatPath float_path(const WeightView& w, int64_t n_tokens) {
    const int cc = device_cc();
    const bool tensor_cores = w.type == QuantType::BF16 && bf16_tensor_cores(cc);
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

void check_float_call(const WeightView& w, const float* x, const Workspace& ws) {
    if (w.n_in % 64 != 0)
        fatal("matmul: n_in {} of a float matrix is not a multiple of 64", w.n_in);
    const uint64_t elem = w.type == QuantType::F32 ? 4 : 2;
    if (uintptr_t(w.data) % 16 != 0 || w.row_bytes % 16 != 0 || w.row_bytes % elem != 0 ||
        w.row_bytes < uint64_t(w.n_in) * elem)
        fatal("matmul: float weights must be 16-byte aligned with whole rows of at least n_in values");
    if (uintptr_t(x) % 16 != 0)
        fatal("matmul: activations must be 16-byte aligned");
    if (uintptr_t(ws.data) % 256 != 0)
        fatal("matmul: the workspace must be 256-byte aligned");
}

void float_matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, cudaStream_t stream,
                  int64_t config_tokens = 0) {
    const int64_t stride_row = int64_t(w.row_bytes / (w.type == QuantType::F32 ? 4 : 2));
    const FloatPath path = float_path(w, n_tokens);
    switch (path) {
    case FloatPath::mmvf:
        mul_mat_vec_f({w.type, w.data, x, y, w.n_in, w.n_out, int(n_tokens), stride_row, w.n_in, w.n_out}, stream);
        return;
    case FloatPath::mmf:
        mul_mat_f({w.data, x, y, w.n_in, w.n_out, int(n_tokens), stride_row, w.n_in, w.n_out}, stream);
        return;
    case FloatPath::gemm:
        gemm({w.type, w.data, x, y, w.n_in, w.n_out, n_tokens, stride_row,
              w.type == QuantType::BF16 && bf16_tensor_cores(device_cc()), config_tokens},
             stream);
        return;
    }
}

} // namespace

Status init() {
    const int cc = device_cc();
    if (highest_compiled_arch(cc) < CC_TURING)
        return make_error("kernels: no device code for SM {}.{} in this build (the matmuls need SM 7.5+ and a "
                          "matching CMAKE_CUDA_ARCHITECTURES)",
                          cc / 100, cc % 100 / 10);
    mmq_init();
    if (few_row_device())
        mmq_few_init();
    AM_CHECK(gdn_init());
    AM_CHECK(qsa_init());
    static std::once_flag logged;
    std::call_once(logged, [] {
        log_info("kernels: float matmuls take the tiled GEMM above {} tokens, and BF16 on tensor cores above {} unless "
                 "mmvf fits in one wave of the {} SMs (the crossover measured on the reference GPU)",
                 kFloatSmallMaxTokens, kFloatTcSmallMaxTokens, gpu::current_device_info().sm_count);
        log_info("kernels: QSA attention takes the tensor-core kernel from {} tokens per step on Ampere and newer "
                 "(twice the decode/verify step ceiling of 8; the measured kernel crossover is below it); fewer "
                 "tokens keep the SIMT kernel",
                 kQsaAttendTcMinTokens);
    });
    return {};
}

bool gpu_supports(QuantType type) {
    switch (type) {
#define AM_CASE_(name) case QuantType::name:
        AM_GPU_QUANT_TYPES(AM_CASE_)
#undef AM_CASE_
    case QuantType::F32:
    case QuantType::BF16:
        return true;
    default:
        return false;
    }
}

bool gpu_supports_ids(QuantType type) {
    return gpu_supports(type) && !is_float(type);
}

// Every path that a call with up to n_tokens tokens may take, each at its largest token count.
size_t matmul_workspace_bytes(QuantType type, int64_t n_in, int64_t n_tokens) {
    if (is_float(type))
        return 0;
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
    if (n_tokens > mmvq_max_tokens_dense(type))
        path_bytes(Path::mmq, n_tokens);
    return bytes;
}

void matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, Workspace ws, cudaStream_t stream,
            int64_t sched_tokens) {
    if (is_float(w.type)) {
        check_float_call(w, x, ws);
        if (n_tokens > 0)
            float_matmul(w, x, y, n_tokens, stream, sched_tokens > 0 ? sched_tokens : n_tokens);
        return;
    }
    const QuantInfo& q = checked_info(w.type, w.n_in, "matmul");
    if (n_tokens <= 0)
        return;
    check_call(x, ws, w.n_out, "matmul");
    const Path path = dense_path(w, n_tokens);
    Carver c(ws.data);
    const DenseParts parts = carve_dense(c, path, w.n_in, n_tokens);
    check_workspace(c, ws, "matmul");
    const int64_t stride_row = blocks(q, w.row_bytes, "matmul");

    switch (path) {
    case Path::mmvq: {
        quantize_row_q8_1(x, parts.y, w.n_in, w.n_in, padded(w.n_in), n_tokens, stream);
        MmvqArgs a{};
        a.type = w.type;
        a.x = w.data;
        a.y = parts.y;
        a.dst = y;
        a.ncols_x = int(w.n_in);
        a.nrows_x = int(w.n_out);
        a.ncols_dst = int(n_tokens);
        a.stride_row_x = int(stride_row);
        a.stride_col_y = int(padded(w.n_in) / QK8_1);
        a.stride_col_dst = int(w.n_out);
        a.nchannels_dst = 1;
        mul_mat_vec_q(a, stream);
        return;
    }
    case Path::few: {
        quantize_mmq_few_q8_1(x, parts.y, ds_layout(w.type), w.n_in, w.n_in, n_tokens, stream);
        MmqFewArgs a{};
        a.type = w.type;
        a.x = static_cast<const char*>(w.data);
        a.y = static_cast<const int4*>(parts.y);
        a.dst = y;
        a.n_in = int(w.n_in);
        a.nrows_x = int(w.n_out);
        a.ncols_dst = int(n_tokens);
        a.stride_row_x = int64_t(w.row_bytes);
        a.stride_col_dst = int(w.n_out);
        mul_mat_q_few(a, stream);
        return;
    }
    case Path::mmq:
        break;
    }

    const bool fallback = mmq_needs_fallback(w.n_out);
    const int J = mmq_tile_width(w.type, n_tokens, fallback);
    quantize_mmq_q8_1(x, parts.y, ds_layout(w.type), w.n_in, w.n_in, padded(w.n_in), n_tokens, stream);
    MmqArgs a{};
    a.type = w.type;
    a.x = static_cast<const char*>(w.data);
    a.y = static_cast<const int*>(parts.y);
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
    mul_mat_q(a, stream);
}

size_t matmul_ids_workspace_bytes(QuantType /*type*/, int64_t n_in, int64_t n_matrices, int64_t max_used,
                                  int64_t n_tokens, int n_routes) {
    size_t bytes = 0;
    const auto path_bytes = [&](Path path, int64_t n) {
        Carver c(nullptr);
        carve_routed(c, path, n_in, n_matrices, max_used, n, n_routes);
        bytes = std::max(bytes, c.used());
    };
    const int64_t mmvq_max = kMmvqMaxTokensRouted;
    path_bytes(Path::mmvq, std::min(n_tokens, mmvq_max));
    if (n_tokens > mmvq_max) {
        path_bytes(Path::few, std::min(n_tokens, kFewMaxTokens));
        path_bytes(Path::mmq, n_tokens);
    }
    return bytes;
}

void matmul_ids(const BankView& bank, int64_t max_used, const float* x, const int32_t* ids, int64_t n_tokens,
                int n_routes, float* y, Workspace ws, cudaStream_t stream) {
    const QuantInfo& q = checked_info(bank.type, bank.n_in, "matmul_ids");
    if (n_tokens <= 0 || n_routes <= 0)
        return;
    check_call(x, ws, bank.n_out, "matmul_ids");
    const Path path = routed_path(bank, n_tokens);
    Carver c(ws.data);
    const RoutedParts parts = carve_routed(c, path, bank.n_in, bank.n_matrices, max_used, n_tokens, n_routes);
    const int64_t n_used = used_matrices(bank.n_matrices, max_used, n_tokens * n_routes);
    check_workspace(c, ws, "matmul_ids");
    const int64_t stride_row = blocks(q, bank.row_bytes, "matmul_ids");
    const int64_t stride_matrix = blocks(q, bank.matrix_bytes, "matmul_ids");

    switch (path) {
    case Path::mmvq: {
        quantize_row_q8_1(x, parts.y, bank.n_in, bank.n_in, padded(bank.n_in), n_tokens, stream);
        MmvqArgs a{};
        a.type = bank.type;
        a.x = bank.data;
        a.y = parts.y;
        a.ids = ids;
        a.dst = y;
        a.ncols_x = int(bank.n_in);
        a.nrows_x = int(bank.n_out);
        a.ncols_dst = int(n_tokens);
        a.stride_row_x = int(stride_row);
        a.stride_col_y = int(padded(bank.n_in) / QK8_1);
        a.stride_col_dst = int(n_routes * bank.n_out);
        a.nchannels_dst = n_routes;
        a.stride_channel_x = int(stride_matrix);
        a.stride_channel_dst = int(bank.n_out);
        a.ids_stride = n_routes;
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
    mul_mat_q(a, stream);
}

namespace {

// True when a launch of `n_tokens` rows would run stream-k with grid == tile count, so every tile's K reduction is
// done by one block in the same order as the regular tiling (the fixup is never needed).
bool mmq_tiles_regular(int J, int64_t n_out, int64_t n_in, int64_t n_tokens, bool fallback) {
    const MmqConfig config = mmq_config(J, fallback);
    if (config.J == 0)
        return false;
    if (!config.stream_k)
        return true;
    const int64_t nti = (n_out + config.I - 1) / config.I;
    const int64_t ntj = (n_tokens + J - 1) / J;
    const int64_t ntiles = ntj * nti;
    const int64_t nsm = std::max(1, gpu::current_device_info().sm_count);
    const int64_t nwaves = (ntiles + nsm - 1) / nsm;
    if (ntiles > std::numeric_limits<int>::max() || ntiles <= 0)
        return false;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm * nwaves);
    const int64_t k_chunks = (n_in + MMQ_ITER_K - 1) / MMQ_ITER_K;
    const int64_t nwork = ntiles * k_chunks;
    const int64_t nblocks = tiles_efficiency_percent >= 90 ? ntiles : std::min(nsm, nwork);
    return nblocks == ntiles;
}

} // namespace

bool matmul_split_exact(QuantType type, int64_t n_out, int64_t n_in, int64_t n_full, int64_t n_half) {
    if (n_half <= 0 || n_full != 2 * n_half || n_half % 128 != 0)
        return false;
    if (is_float(type)) {
        // Both halves pass the small-batch paths and use the full range's tile config (sched_tokens).
        return n_half > kFloatSmallMaxTokens;
    }
    const bool fallback = mmq_needs_fallback(n_out);
    const int J_full = mmq_tile_width(type, n_full, fallback);
    const int J_half = mmq_tile_width(type, n_half, fallback);
    if (J_full != J_half)
        return false;
    return mmq_tiles_regular(J_full, n_out, n_in, n_full, fallback) &&
           mmq_tiles_regular(J_half, n_out, n_in, n_half, fallback);
}

bool matmul_ids_split_exact(QuantType type, int64_t n_out, int64_t n_in, int64_t n_full, int64_t n_half,
                            int n_routes, int64_t n_matrices) {
    if (is_float(type) || n_routes <= 0 || n_matrices <= 0 || n_half <= 0 || n_full != 2 * n_half ||
        n_half % 128 != 0)
        return false;
    const auto regular = [&](int64_t n_tokens) {
        const int64_t n_rows = n_tokens * n_routes;
        const int64_t n_used = used_matrices(n_matrices, n_matrices, n_rows);
        const bool fallback = mmq_needs_fallback(n_out);
        const int J = mmq_tile_width(type, (n_rows + n_used - 1) / n_used, fallback);
        const MmqConfig config = mmq_config(J, fallback);
        if (config.J == 0)
            return false;
        const int64_t nti = (n_out + config.I - 1) / config.I;
        const int64_t ntj = (n_rows + J - 1) / J + n_used;
        const int64_t ntiles = ntj * nti;
        const int64_t nsm = std::max(1, gpu::current_device_info().sm_count);
        const int64_t nwaves = (ntiles + nsm - 1) / nsm;
        if (ntiles <= 0 || ntiles > std::numeric_limits<int>::max())
            return false;
        const int64_t eff = 100 * ntiles / (nsm * nwaves);
        const int64_t k_chunks = (n_in + MMQ_ITER_K - 1) / MMQ_ITER_K;
        const int64_t nblocks = eff >= 90 ? ntiles : std::min(nsm, ntiles * k_chunks);
        return nblocks == ntiles;
    };
    return regular(n_full) && regular(n_half);
}

} // namespace am::kernels
