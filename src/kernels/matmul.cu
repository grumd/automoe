// kernels::matmul and kernels::matmul_ids: picks mmvq, few-row MMQ or MMQ like ggml_cuda_mul_mat and
// ggml_cuda_mul_mat_id at llama.cpp c59af87cb (ggml-cuda.cu) and carves the workspace for them.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/kernels.h"
#include "kernels/quant/mmq.cuh"
#include "kernels/quant/mmq_few.cuh"
#include "kernels/quant/mmvq.cuh"
#include "kernels/quant/quantize.cuh"

#include <algorithm>

namespace am::kernels {

namespace {

// The most tokens for which mmvq beats MMQ, where it differs from MMVQ_MAX_BATCH_SIZE (ggml_cuda_should_use_mmvq
// for dense matmuls, by exact compute capability; get_mmvq_mmid_max_batch for routed ones, by architecture).
struct MmvqLimit {
    int cc_min; // compute capability range [cc_min, cc_max]
    int cc_max;
    QuantType type;
    int max_tokens;
};

constexpr MmvqLimit mmvq_dense_limits[] = {
    {CC_VOLTA, CC_VOLTA, QuantType::Q4_K, 5},         {CC_VOLTA, CC_VOLTA, QuantType::Q5_K, 6},
    {CC_VOLTA, CC_VOLTA, QuantType::Q6_K, 7},         {CC_ORIN, CC_ORIN, QuantType::Q4_K, 1},
    {CC_ORIN, CC_ORIN, QuantType::Q5_K, 1},           {CC_ORIN, CC_ORIN, QuantType::Q6_K, 1},
    {CC_BLACKWELL, CC_BLACKWELL, QuantType::Q4_K, 5}, {CC_BLACKWELL, CC_BLACKWELL, QuantType::Q5_K, 6},
    {CC_BLACKWELL, CC_BLACKWELL, QuantType::Q6_K, 7},
};

// Pascal and Volta-class Jetsons (SM 6.1 to 7.2 except 7.0); the rest use the default for these types.
constexpr MmvqLimit mmvq_routed_limits[] = {
    {CC_DP4A, CC_TURING - 1, QuantType::Q8_0, 4},
    {CC_DP4A, CC_TURING - 1, QuantType::Q4_K, 5},
    {CC_DP4A, CC_TURING - 1, QuantType::Q5_K, 5},
    {CC_DP4A, CC_TURING - 1, QuantType::Q6_K, 4},
};

template <size_t n>
int mmvq_max_tokens(const MmvqLimit (&limits)[n], QuantType type, int cc) {
    for (const MmvqLimit& l : limits)
        if (l.type == type && cc >= l.cc_min && cc <= l.cc_max)
            return l.max_tokens;
    return MMVQ_MAX_BATCH_SIZE;
}

int device_cc() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    return info.cc_major * 100 + info.cc_minor * 10;
}

int mmvq_max_tokens_dense(QuantType type) {
    return mmvq_max_tokens(mmvq_dense_limits, type, device_cc());
}

int mmvq_max_tokens_routed(QuantType type) {
    const int arch = highest_compiled_arch(device_cc());
    return arch == CC_VOLTA ? MMVQ_MAX_BATCH_SIZE : mmvq_max_tokens(mmvq_routed_limits, type, arch);
}

const QuantInfo& checked_info(QuantType type, int64_t n_in, const char* what) {
    const QuantInfo* q = quant_info(type);
    if (!gpu_supports(type) || q == nullptr)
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

// Where ggml_cuda_mul_mat picks the few-row MMQ over mmvq (ggml_cuda_mmq_few_min_ncols for NVIDIA Ampere to
// Blackwell); routed matmuls pick it from one token past mmvq. mmq_few_fits() checks the rest.
struct FewLimit {
    QuantType type;
    int min_tokens;
};
constexpr FewLimit few_dense_limits[] = {
    {QuantType::Q8_0, 5},
    {QuantType::Q4_K, 4},
    {QuantType::Q5_K, 3},
    {QuantType::Q6_K, 4},
};

int few_min_tokens_dense(QuantType type) {
    for (const FewLimit& l : few_dense_limits)
        if (l.type == type)
            return l.min_tokens;
    return 0;
}

constexpr int64_t kFewMaxTokens = MMQ_FEW_MAX_NCG * MMQ_FEW_NCOLS;

bool aligned16(const void* p) {
    return uintptr_t(p) % 16 == 0;
}

Path dense_path(const WeightView& w, const float* x, int64_t n_tokens) {
    const int few_min = few_min_tokens_dense(w.type);
    if (few_min > 0 && n_tokens >= few_min && aligned16(x) &&
        mmq_few_fits(w.type, w.n_in, w.n_out, n_tokens, false, w.data, w.row_bytes, w.row_bytes * uint64_t(w.n_out)))
        return Path::few;
    return n_tokens <= mmvq_max_tokens_dense(w.type) ? Path::mmvq : Path::mmq;
}

Path routed_path(const BankView& b, const float* x, int64_t n_tokens) {
    if (n_tokens <= mmvq_max_tokens_routed(b.type))
        return Path::mmvq;
    // The pair sort keeps two ints per matrix in (non-opt-in) shared memory.
    if (aligned16(x) && b.n_matrices * 8 + 4 <= 48 * 1024 &&
        mmq_few_fits(b.type, b.n_in, b.n_out, n_tokens, true, b.data, b.row_bytes, b.matrix_bytes))
        return Path::few;
    return Path::mmq;
}

// The workspace pieces of each path.
struct DenseParts {
    void* y;
    float* fixup;
};

DenseParts carve_dense(Carver& c, Path path, QuantType type, int64_t n_in, int64_t n_tokens) {
    switch (path) {
    case Path::mmvq:
        return {c.take<void>(mmvq_y_bytes(n_in, n_tokens)), nullptr};
    case Path::few:
        return {c.take<void>(mmq_few_y_bytes(n_in, n_tokens)), nullptr};
    case Path::mmq:
        break;
    }
    void* y = c.take<void>(mmq_y_bytes(type, n_in, n_tokens));
    return {y, c.take<float>(mmq_fixup_bytes(type))};
}

// Routed MMQ adds the route sort of mm_ids_helper. Sizes cover every tile width (ids_dst is padded by J - 1,
// tile_spec has one tile per J columns plus one per matrix).
struct RoutedParts {
    void* y;
    float* fixup;
    int32_t* ids_src1_inv;
    int32_t* ids_dst;
    MmidTileSpec* tile_spec;
    int* pairs;
};

RoutedParts carve_routed(Carver& c, Path path, QuantType type, int64_t n_in, int64_t n_matrices, int64_t n_tokens,
                         int n_routes) {
    RoutedParts p{};
    switch (path) {
    case Path::mmvq:
        p.y = c.take<void>(mmvq_y_bytes(n_in, n_tokens));
        return p;
    case Path::few: {
        const int npairs_max = mmq_few_npairs_max(n_matrices, n_tokens, n_routes);
        p.y = c.take<void>(mmq_few_id_y_bytes(n_in, npairs_max));
        p.pairs = c.take<int>(size_t(npairs_max) * MMQ_FEW_PAIR_INTS * sizeof(int));
        return p;
    }
    case Path::mmq:
        break;
    }
    const int64_t n_rows = n_tokens * n_routes;
    p.y = c.take<void>(mmq_y_bytes(type, n_in, n_rows));
    p.fixup = c.take<float>(mmq_fixup_bytes(type));
    p.ids_src1_inv = c.take<int32_t>(size_t(n_rows) * sizeof(int32_t));
    p.ids_dst = c.take<int32_t>(size_t(n_rows + 127) * sizeof(int32_t));
    p.tile_spec = c.take<MmidTileSpec>(size_t((n_rows + 7) / 8 + n_matrices) * sizeof(MmidTileSpec));
    return p;
}

void check_workspace(const Carver& c, const Workspace& ws, const char* what) {
    if (c.used() > ws.bytes)
        fatal("{}: workspace of {} bytes, needs {}", what, ws.bytes, c.used());
}

} // namespace

Status init() {
    const int cc = device_cc();
    if (cc < CC_DP4A)
        return make_error("kernels: SM {}.{} is too old, the matmuls need SM 6.1", cc / 100, cc % 100 / 10);
    if (highest_compiled_arch(cc) < CC_DP4A)
        return make_error("kernels: this build has no device code for SM {}.{}", cc / 100, cc % 100 / 10);
    // ggml uses cuBLAS below this; MMQ's smallest tiles need it.
    if (gpu::current_device_info().smem_per_block_optin < 48 * 1024)
        return make_error("kernels: the matmuls need 48 KiB of shared memory per block");
    mmq_init();
    mmq_few_init();
    mm_ids_helper_init();
    return {};
}

bool gpu_supports(QuantType type) {
    switch (type) {
#define AM_CASE_(name) case QuantType::name:
        AM_GPU_QUANT_TYPES(AM_CASE_)
#undef AM_CASE_
        return true;
    default:
        return false;
    }
}

bool cpu_supports(QuantType /*type*/) {
    return false;
}

// Every path that a call with up to n_tokens tokens may take, each at its largest token count.
size_t matmul_workspace_bytes(QuantType type, int64_t n_in, int64_t n_tokens) {
    size_t bytes = 0;
    const auto path_bytes = [&](Path path, int64_t n) {
        Carver c(nullptr);
        carve_dense(c, path, type, n_in, n);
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

void matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, Workspace ws, cudaStream_t stream) {
    const QuantInfo& q = checked_info(w.type, w.n_in, "matmul");
    if (n_tokens <= 0)
        return;
    const Path path = dense_path(w, x, n_tokens);
    Carver c(ws.data);
    const DenseParts parts = carve_dense(c, path, w.type, w.n_in, n_tokens);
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

size_t matmul_ids_workspace_bytes(QuantType type, int64_t n_in, int64_t n_matrices, int64_t n_tokens, int n_routes) {
    size_t bytes = 0;
    const auto path_bytes = [&](Path path, int64_t n) {
        Carver c(nullptr);
        carve_routed(c, path, type, n_in, n_matrices, n, n_routes);
        bytes = std::max(bytes, c.used());
    };
    const int64_t mmvq_max = mmvq_max_tokens_routed(type);
    path_bytes(Path::mmvq, std::min(n_tokens, mmvq_max));
    if (n_tokens > mmvq_max) {
        path_bytes(Path::few, std::min(n_tokens, kFewMaxTokens));
        path_bytes(Path::mmq, n_tokens);
    }
    return bytes;
}

void matmul_ids(const BankView& bank, const float* x, const int32_t* ids, int64_t n_tokens, int n_routes, float* y,
                Workspace ws, cudaStream_t stream) {
    const QuantInfo& q = checked_info(bank.type, bank.n_in, "matmul_ids");
    if (n_tokens <= 0 || n_routes <= 0)
        return;
    const Path path = routed_path(bank, x, n_tokens);
    Carver c(ws.data);
    const RoutedParts parts = carve_routed(c, path, bank.type, bank.n_in, bank.n_matrices, n_tokens, n_routes);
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
        const int npairs_max = mmq_few_npairs_max(bank.n_matrices, n_tokens, n_routes);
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

    // Each matrix sees n_tokens * n_routes / n_matrices columns on average.
    const int64_t n_rows = n_tokens * n_routes;
    const bool fallback = mmq_needs_fallback(bank.n_out);
    const int J = mmq_tile_width(bank.type, (n_rows + bank.n_matrices - 1) / bank.n_matrices, fallback);
    launch_mm_ids_helper(ids, parts.ids_src1_inv, parts.ids_dst, parts.tile_spec, int(bank.n_matrices), int(n_tokens),
                         n_routes, J, stream);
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
    a.ntj = (n_rows + J - 1) / J + bank.n_matrices;
    a.J = J;
    mul_mat_q(a, stream);
}

} // namespace am::kernels
