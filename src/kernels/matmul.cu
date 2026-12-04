// kernels::matmul and kernels::matmul_ids: picks mmvq or MMQ like ggml_cuda_mul_mat and ggml_cuda_mul_mat_id at
// llama.cpp c59af87cb (ggml-cuda.cu) and carves the workspace for them.

#include "gpu/device.h"
#include "kernels/kernels.h"
#include "kernels/quant/mmq.cuh"
#include "kernels/quant/mmvq.cuh"
#include "kernels/quant/quantize.cuh"

#include "base/log.h"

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
    {CC_DP4A, CC_TURING - 1, QuantType::Q8_0, 4}, {CC_DP4A, CC_TURING - 1, QuantType::Q4_K, 5},
    {CC_DP4A, CC_TURING - 1, QuantType::Q5_K, 5}, {CC_DP4A, CC_TURING - 1, QuantType::Q6_K, 4},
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

// The workspace of a dense matmul: the quantized activations and, for MMQ, the stream-k fixup buffer.
struct DenseParts {
    void* y;
    float* fixup;
};

DenseParts carve_dense(Carver& c, QuantType type, int64_t n_in, int64_t n_tokens) {
    if (n_tokens <= mmvq_max_tokens_dense(type))
        return {c.take<void>(mmvq_y_bytes(n_in, n_tokens)), nullptr};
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
};

RoutedParts carve_routed(Carver& c, QuantType type, int64_t n_in, int64_t n_matrices, int64_t n_tokens,
                         int n_routes) {
    if (n_tokens <= mmvq_max_tokens_routed(type))
        return {c.take<void>(mmvq_y_bytes(n_in, n_tokens)), nullptr, nullptr, nullptr, nullptr};
    const int64_t n_rows = n_tokens * n_routes;
    RoutedParts p{};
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

size_t matmul_workspace_bytes(QuantType type, int64_t n_in, int64_t n_tokens) {
    Carver c(nullptr);
    carve_dense(c, type, n_in, n_tokens);
    return c.used();
}

void matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, Workspace ws, cudaStream_t stream) {
    const QuantInfo& q = checked_info(w.type, w.n_in, "matmul");
    if (n_tokens <= 0)
        return;
    Carver c(ws.data);
    const DenseParts parts = carve_dense(c, w.type, w.n_in, n_tokens);
    check_workspace(c, ws, "matmul");
    const int64_t stride_row = blocks(q, w.row_bytes, "matmul");

    if (parts.fixup == nullptr) {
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
    Carver c(nullptr);
    carve_routed(c, type, n_in, n_matrices, n_tokens, n_routes);
    return c.used();
}

void matmul_ids(const BankView& bank, const float* x, const int32_t* ids, int64_t n_tokens, int n_routes, float* y,
                Workspace ws, cudaStream_t stream) {
    const QuantInfo& q = checked_info(bank.type, bank.n_in, "matmul_ids");
    if (n_tokens <= 0 || n_routes <= 0)
        return;
    Carver c(ws.data);
    const RoutedParts parts = carve_routed(c, bank.type, bank.n_in, bank.n_matrices, n_tokens, n_routes);
    check_workspace(c, ws, "matmul_ids");
    const int64_t stride_row = blocks(q, bank.row_bytes, "matmul_ids");
    const int64_t stride_matrix = blocks(q, bank.matrix_bytes, "matmul_ids");

    if (parts.fixup == nullptr) {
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

    // Each matrix sees n_tokens * n_routes / n_matrices columns on average.
    const int64_t n_rows = n_tokens * n_routes;
    const bool fallback = mmq_needs_fallback(bank.n_out);
    const int J = mmq_tile_width(bank.type, (n_rows + bank.n_matrices - 1) / bank.n_matrices, fallback);
    launch_mm_ids_helper(ids, parts.ids_src1_inv, parts.ids_dst, parts.tile_spec, int(bank.n_matrices),
                         int(n_tokens), n_routes, J, stream);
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
