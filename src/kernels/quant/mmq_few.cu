// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// files ggml/src/ggml-cuda/mmq-few.cu and cp-async.cuh. MIT license, Copyright (c) 2023-2026 The ggml authors.
// Trimmed to NVIDIA Ampere+ (int8 MMA and cp.async), 8-bit activations and the quant types of quant_types.h. Changes:
// no RDNA WMMA path, no 4-bit activations, no DGX Spark L2 prefetch (GB10 takes mmvq and MMQ instead), no PDL.
//
// A block has 16 weight rows per warp tile (32 with 32-row tiles), its warps split K in units of 256 values and copy
// raw weight rows into their own cp.async ring. Routed: one column group per matrix and block; for short rows the
// warps split the rows instead of K.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/pdl.cuh"
#include "kernels/quant/mmq_few.cuh"
#include "kernels/quant/quant_traits.cuh"
#include "kernels/quant/quant_types.h"

#include <cstdint>

namespace am::kernels {

namespace {

// ---------------------------------------------------------------------------------------------------------------------
// cp.async (cp-async.cuh), only in the device code that uses it (Ampere+).

#ifdef CP_ASYNC_AVAILABLE
static __device__ __forceinline__ unsigned int cvta_generic_to_shared(void* generic_ptr) {
    return unsigned(__cvta_generic_to_shared(generic_ptr));
}

// Copies 16 bytes from global to shared memory, bypassing L1. Both pointers must be 16 byte aligned.
static __device__ __forceinline__ void cp_async_cg_16(const unsigned int dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(dst), "l"(src));
}

static __device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;");
}

static __device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;");
}

// Waits until at most n of this thread's copy groups are pending; no synchronization beyond that.
template <int n>
static __device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" : : "n"(n));
}
#endif // CP_ASYNC_AVAILABLE

// ---------------------------------------------------------------------------------------------------------------------
// Configuration

template <QuantType type>
constexpr __host__ __device__ int mmq_few_unit_size() {
    return QK_K / QuantTraits<type>::qk * int(sizeof(typename QuantTraits<type>::block));
}

// Units of 256 values per ring stage: 1 for some types (Q6_K), 3 column groups (fewer free registers) and 32-row
// tiles (2 blocks per SM), else 2.
template <QuantType type>
constexpr __host__ __device__ int mmq_few_nunits_stage(const int ncg, const int nmt) {
    return QuantTraits<type>::few_one_unit || ncg > 2 || nmt > 1 ? 1 : 2;
}

// The weight data of a ring stage that doesn't fill whole 16 byte chunks is copied from the preceding 16 byte boundary.
template <QuantType type>
constexpr __host__ __device__ bool mmq_few_unaligned(const int nunits_stage) {
    return (nunits_stage * mmq_few_unit_size<type>()) % 16 != 0;
}

// For unaligned data the max. over the 8 possible start offsets.
template <QuantType type>
constexpr __host__ __device__ int mmq_few_nchunks(const int nunits_stage) {
    const int nbytes = nunits_stage * mmq_few_unit_size<type>();
    return mmq_few_unaligned<type>(nunits_stage) ? (14 + nbytes + 15) / 16 : nbytes / 16;
}

// Unaligned rows are padded to an odd number of 16 byte chunks against bank conflicts.
template <QuantType type>
constexpr __host__ __device__ int mmq_few_sram_stride(const int nunits_stage) {
    const int nchunks = mmq_few_nchunks<type>(nunits_stage);
    return mmq_few_unaligned<type>(nunits_stage) && nchunks % 2 == 0 ? 16 * (nchunks + 1) : 16 * nchunks;
}

template <QuantType type>
constexpr __host__ __device__ int mmq_few_nbytes_shared(const int ncg, const int nmt) {
    return MMQ_FEW_NWARPS * QuantTraits<type>::few_nstages * nmt * MMQ_FEW_NROWS *
           mmq_few_sram_stride<type>(mmq_few_nunits_stage<type>(ncg, nmt));
}

// Routed with fewer than 2 units of 256 values per warp: the warps split the rows, each warp has its own 16 rows.
constexpr __host__ __device__ bool mmq_few_ksplit(const bool has_ids, const int nunits) {
    return !has_ids || nunits >= 2 * MMQ_FEW_NWARPS;
}

int mmq_few_ncg(const int64_t ncols) {
    return int((ncols + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS);
}

// With 2 column groups, 32-row tiles halve the activation loads per weight byte. With 3 they spill registers.
template <QuantType type>
int mmq_few_nmt(const int ncg, const int64_t nrows_x) {
    const int nsm = gpu::current_device_info().sm_count;
    return QuantTraits<type>::few_tall && ncg == 2 && nrows_x >= int64_t(nsm) * 2 * MMQ_FEW_NROWS ? 2 : 1;
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernel

template <QuantType type, int ncg, int nmt, bool has_ids>
__launch_bounds__(MMQ_FEW_NWARPS* WARP_SIZE, 1) __global__
    void mul_mat_q_few(const char* x, const int4* y_ptr, float* dst, const int nunits, const int nrows_x,
                       const int ncols_dst, const int64_t stride_row_x, const int stride_col_dst,
                       const int64_t stride_channel_x, const int stride_channel_dst, const int* pairs,
                       const float out_scale, const float* __restrict__ scales, const int32_t* __restrict__ scale_ids) {
#if defined(CP_ASYNC_AVAILABLE)
    using T = QuantTraits<type>;
    constexpr int nwarps = MMQ_FEW_NWARPS;
    constexpr int warp_size = WARP_SIZE;
    static_assert(!has_ids || (ncg == 1 && nmt == 1), "unsupported routed config");

    constexpr int y_int4 = MMQ_FEW_Q8_1_INT4;
    constexpr int unit_size = mmq_few_unit_size<type>();
    constexpr int nrows = nmt * MMQ_FEW_NROWS;
    constexpr int nunits_stage = mmq_few_nunits_stage<type>(ncg, nmt);
    constexpr int nstages = T::few_nstages;
    constexpr bool unaligned = mmq_few_unaligned<type>(nunits_stage);
    constexpr int nchunks = mmq_few_nchunks<type>(nunits_stage);
    constexpr int sram_stride = mmq_few_sram_stride<type>(nunits_stage);
    constexpr int nbytes_stage = nrows * sram_stride;
    constexpr int ncopies = nrows * nchunks;

    extern __shared__ char data_mmq_few[];
    char* ring = data_mmq_few + threadIdx.y * nstages * nbytes_stage;

    const bool ksplit = mmq_few_ksplit(has_ids, nunits);
    const int row0_blk = blockIdx.x * (ksplit ? nrows : nwarps * nrows);
    const int row0 = ksplit ? row0_blk : row0_blk + threadIdx.y * nrows;
    const int iu_begin = ksplit ? nunits_stage * threadIdx.y : 0;
    const int iu_step = ksplit ? nunits_stage * nwarps : nunits_stage;

    const int channel_dst = blockIdx.y;

    int ncols = ncols_dst;
    [[maybe_unused]] const int* pair = nullptr;
    pdl_wait();
    if constexpr (has_ids) {
        pair = pairs + channel_dst * MMQ_FEW_PAIR_INTS;
        ncols = pair[1];
        if (ncols == 0) {
            return;
        }
        x += int64_t(pair[0]) * stride_channel_x;
    }
    const int4* __restrict__ y = y_ptr + int64_t(channel_dst) * nunits * ncg * y_int4;

    // No bounds check for the units: the caller makes nunits a multiple of nunits_stage.
    auto load_stage = [&](const int stage, const int iu0) {
        const unsigned int dst_stage = cvta_generic_to_shared(ring + stage * nbytes_stage);
#pragma unroll
        for (int c0 = 0; c0 < ncopies; c0 += warp_size) {
            const int c = c0 + threadIdx.x;
            const int i = c / nchunks;
            const int ic = c % nchunks;
            if (ncopies % warp_size == 0 || c < ncopies) {
                const int row = min(row0 + i, nrows_x - 1);
                const char* src = x + int64_t(row) * stride_row_x + int64_t(iu0) * unit_size;
                if constexpr (unaligned) {
                    const int off = int((uintptr_t)src % 16);
                    if (16 * ic < off + nunits_stage * unit_size) {
                        cp_async_cg_16(dst_stage + i * sram_stride + 16 * ic, src - off + 16 * ic);
                    }
                } else {
                    cp_async_cg_16(dst_stage + i * sram_stride + 16 * ic, src + 16 * ic);
                }
            }
        }
    };

    // offsets of the rows of this lane from their 16 byte boundary
    int off_row[2 * nmt] = {0};
    if constexpr (unaligned) {
#pragma unroll
        for (int r = 0; r < 2 * nmt; ++r) {
            const int row = min(row0 + int(threadIdx.x) / 4 + 8 * r, nrows_x - 1);
            off_row[r] = int((uintptr_t)(x + int64_t(row) * stride_row_x) % 16);
        }
    }

#pragma unroll
    for (int stage = 0; stage < nstages - 1; ++stage) {
        const int iu0 = iu_begin + stage * iu_step;
        if (iu0 < nunits) {
            load_stage(stage, iu0);
        }
        cp_async_commit_group();
    }

    auto load_y = [&](mmq_few_y_frag(&yf)[ncg], const int iu) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            mmq_few_load_y(yf[c], y + (int64_t(iu) * ncg + c) * y_int4);
        }
    };

    // The next activation fragments are loaded right after the MMAs that use the current ones, an earlier load is
    // slower.
    mmq_few_y_frag yf[nunits_stage][ncg];
    if (iu_begin < nunits) {
#pragma unroll
        for (int k = 0; k < nunits_stage; ++k) {
            load_y(yf[k], iu_begin + k);
        }
    }

    float sum[nmt][ncg][4] = {{{0.0f}}};

    for (int iter = 0, iu0 = iu_begin; iu0 < nunits; ++iter, iu0 += iu_step) {
        const int iu_load = iu0 + (nstages - 1) * iu_step;
        if (iu_load < nunits) {
            load_stage((iter + nstages - 1) % nstages, iu_load);
        }
        cp_async_commit_group();

        const bool has_next = iu0 + iu_step < nunits;

        cp_async_wait_group<nstages - 1>();
        ggml_cuda_syncwarp();

        const char* xs = ring + (iter % nstages) * nbytes_stage;
        const int off_stage = unaligned ? (iu0 * unit_size) % 16 : 0;
#pragma unroll
        for (int k = 0; k < nunits_stage; ++k) {
#pragma unroll
            for (int m = 0; m < nmt; ++m) {
                const char* const xr[2] = {
                    xs + (MMQ_FEW_NROWS * m + threadIdx.x / 4 + 0) * sram_stride +
                        (off_row[2 * m + 0] + off_stage) % 16 + k * unit_size,
                    xs + (MMQ_FEW_NROWS * m + threadIdx.x / 4 + 8) * sram_stride +
                        (off_row[2 * m + 1] + off_stage) % 16 + k * unit_size,
                };
                T::template vec_dot_few<ncg>(xr, yf[k], sum[m]);
            }
            if (has_next) {
                load_y(yf[k], iu0 + iu_step + k);
            }
        }

        ggml_cuda_syncwarp(); // the stage is overwritten in the next iteration
    }
    cp_async_wait_all();

    // reduce the sums over the warps as one flat array
    if (ksplit) {
        constexpr int nsum = nmt * ncg * 4;
        float* sum_flat = &sum[0][0][0];

        float* buf_sum = (float*)data_mmq_few;
        __syncthreads();
        if (threadIdx.y > 0) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                buf_sum[((threadIdx.y - 1) * nsum + i) * warp_size + threadIdx.x] = sum_flat[i];
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int w = 0; w < nwarps - 1; ++w) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                sum_flat[i] += buf_sum[(w * nsum + i) * warp_size + threadIdx.x];
            }
        }
    }

#pragma unroll
    for (int m = 0; m < nmt; ++m) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int i = row0 + MMQ_FEW_NROWS * m + mma::tile<16, 8, int>::get_i(l);
                const int j = c * MMQ_FEW_NCOLS + mma::tile<16, 8, int>::get_j(l);
                if (i < nrows_x && j < ncols) {
                    if constexpr (has_ids) {
                        const int e = pair[2 + j]; // t * n_routes + j
                        const float sc = scales ? scales[scale_ids ? scale_ids[e] : pair[0]] : 1.0f;
                        dst[int64_t(e / ncols_dst) * stride_channel_dst + int64_t(e % ncols_dst) * stride_col_dst + i] =
                            sum[m][c][l] * sc;
                    } else {
                        dst[int64_t(j) * stride_col_dst + i] = sum[m][c][l] * out_scale;
                    }
                }
            }
        }
    }
#else
    (void)x, (void)y_ptr, (void)dst, (void)nunits, (void)nrows_x, (void)ncols_dst, (void)stride_row_x;
    (void)stride_col_dst, (void)stride_channel_x, (void)stride_channel_dst, (void)pairs, (void)out_scale, (void)scales,
        (void)scale_ids;
    NO_DEVICE_CODE;
#endif // defined(CP_ASYNC_AVAILABLE)
}

// ---------------------------------------------------------------------------------------------------------------------
// Host

template <QuantType type, int ncg, int nmt, bool has_ids>
void launch_mul_mat_q_few(const MmqFewArgs& a, cudaStream_t stream) {
    const int nunits = a.n_in / QK_K;
    if (nunits % mmq_few_nunits_stage<type>(ncg, nmt) != 0)
        fatal("mul_mat_q_few: {} values per row are not whole ring stages", a.n_in);

    const int nbytes_shared = mmq_few_nbytes_shared<type>(ncg, nmt);
    const int nrows_blk = (mmq_few_ksplit(has_ids, nunits) ? 1 : MMQ_FEW_NWARPS) * nmt * MMQ_FEW_NROWS;
    const dim3 block_nums(unsigned((a.nrows_x + nrows_blk - 1) / nrows_blk), has_ids ? unsigned(a.npairs_max) : 1u, 1);
    const dim3 block_dims(WARP_SIZE, MMQ_FEW_NWARPS, 1);
    launch_pdl(mul_mat_q_few<type, ncg, nmt, has_ids>, block_nums, block_dims, size_t(nbytes_shared), stream, a.x, a.y,
               a.dst, nunits, a.nrows_x, a.ncols_dst, a.stride_row_x, a.stride_col_dst, a.stride_channel_x,
               a.stride_channel_dst, a.pairs, a.out_scale, a.scales, a.scale_ids);
}

// The routed quantizer keeps the natural value order, the NVFP4 decoder needs nvfp4_order (as upstream): MMQ instead.
template <QuantType type>
constexpr bool few_routed = type != QuantType::NVFP4;

template <QuantType type>
void mul_mat_q_few_type(const MmqFewArgs& a, cudaStream_t stream) {
    if (a.pairs != nullptr) {
        if constexpr (few_routed<type>)
            launch_mul_mat_q_few<type, 1, 1, true>(a, stream);
        else
            fatal("mul_mat_q_few: no routed kernel for this quant type");
        return;
    }
    switch (mmq_few_ncg(a.ncols_dst)) {
    case 1:
        launch_mul_mat_q_few<type, 1, 1, false>(a, stream);
        return;
    case 2:
        if constexpr (QuantTraits<type>::few_tall) {
            if (mmq_few_nmt<type>(2, a.nrows_x) == 2) {
                launch_mul_mat_q_few<type, 2, 2, false>(a, stream);
                return;
            }
        }
        launch_mul_mat_q_few<type, 2, 1, false>(a, stream);
        return;
    case 3:
        launch_mul_mat_q_few<type, 3, 1, false>(a, stream);
        return;
    default:
        fatal("mul_mat_q_few: {} columns, at most {}", a.ncols_dst, MMQ_FEW_MAX_NCG * MMQ_FEW_NCOLS);
    }
}

template <QuantType type, int ncg, int nmt, bool has_ids>
void set_shared_memory_limit() {
    cudaFuncSetAttribute(mul_mat_q_few<type, ncg, nmt, has_ids>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         mmq_few_nbytes_shared<type>(ncg, nmt));
}

template <QuantType type>
void mmq_few_init_type() {
    set_shared_memory_limit<type, 1, 1, false>();
    set_shared_memory_limit<type, 2, 1, false>();
    if constexpr (QuantTraits<type>::few_tall)
        set_shared_memory_limit<type, 2, 2, false>();
    set_shared_memory_limit<type, 3, 1, false>();
    if constexpr (few_routed<type>)
        set_shared_memory_limit<type, 1, 1, true>();
}

// The configuration values of `type` that the host needs at run time.
struct FewInfo {
    int unit_size;
    int block_bytes;
    bool tall;
    bool routed;
    int nunits_stage[MMQ_FEW_MAX_NCG + 1][3]; // [ncg][nmt]
};

template <QuantType type>
FewInfo few_info_of() {
    FewInfo f{mmq_few_unit_size<type>(),
              int(sizeof(typename QuantTraits<type>::block)),
              QuantTraits<type>::few_tall,
              few_routed<type>,
              {}};
    for (int ncg = 1; ncg <= MMQ_FEW_MAX_NCG; ++ncg)
        for (int nmt = 1; nmt <= 2; ++nmt)
            f.nunits_stage[ncg][nmt] = mmq_few_nunits_stage<type>(ncg, nmt);
    return f;
}

FewInfo few_info(QuantType type) {
    switch (type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        return few_info_of<QuantType::name>();
        AM_GPU_FEW_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        fatal("mul_mat_q_few: no kernel for this quant type");
    }
}

bool mmq_few_supports(QuantType type) {
    switch (type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        return true;
        AM_GPU_FEW_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        return false;
    }
}

} // namespace

bool mmq_few_fits(QuantType type, int64_t n_in, int64_t n_out, int64_t ncols, bool routed, const void* x,
                  uint64_t row_bytes, uint64_t matrix_bytes) {
    if (!mmq_few_supports(type))
        return false;
    if (n_in % QK_K != 0 || ncols < 1 || ncols > MMQ_FEW_MAX_NCG * MMQ_FEW_NCOLS)
        return false;
    // With fewer than 8 units of 256 values per row the warps idle; routed splits the rows instead.
    if (!routed && n_in < 8 * QK_K)
        return false;
    const FewInfo f = few_info(type);
    if (routed && !f.routed)
        return false;
    const int ncg = routed ? 1 : mmq_few_ncg(ncols);
    const int nmt =
        routed || !f.tall || ncg != 2 || n_out < int64_t(gpu::current_device_info().sm_count) * 2 * 16 ? 1 : 2;
    const int nunits_stage = f.nunits_stage[ncg][nmt];
    if (n_in % (nunits_stage * QK_K) != 0)
        return false;
    // Unaligned stages need the alignment of the decoder loads.
    const bool unaligned = (nunits_stage * f.unit_size) % 16 != 0;
    const uint64_t alignment = unaligned ? (f.block_bytes % 4 == 0 ? 4 : 2) : 16;
    return uintptr_t(x) % alignment == 0 && row_bytes % alignment == 0 && matrix_bytes % alignment == 0;
}

size_t mmq_few_y_bytes(int64_t n_in, int64_t ncols) {
    return size_t(n_in / QK_K) * size_t(mmq_few_ncg(ncols)) * MMQ_FEW_Q8_1_INT4 * sizeof(int4);
}

int mmq_few_npairs_max(int64_t n_matrices, int64_t n_tokens, int n_routes) {
    // A matrix with c > 0 entries (at most one per token) has ceil(c / MMQ_FEW_NCOLS) pairs.
    const int64_t nentries = n_tokens * n_routes;
    const int64_t nused = std::min(n_matrices, nentries);
    return int(std::min(nused + (nentries - nused) / MMQ_FEW_NCOLS,
                        n_matrices * ((n_tokens + MMQ_FEW_NCOLS - 1) / MMQ_FEW_NCOLS)));
}

size_t mmq_few_id_y_bytes(int64_t n_in, int npairs_max) {
    return size_t(npairs_max) * size_t(n_in / QK_K) * MMQ_FEW_Q8_1_INT4 * sizeof(int4);
}

void mul_mat_q_few(const MmqFewArgs& args, cudaStream_t stream) {
    switch (args.type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        mul_mat_q_few_type<QuantType::name>(args, stream);                                                             \
        break;
        AM_GPU_FEW_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        fatal("mul_mat_q_few: no kernel for this quant type");
    }
    gpu::check_last_error("mul_mat_q_few");
}

void mmq_few_init() {
#define AM_CASE_(name) mmq_few_init_type<QuantType::name>();
    AM_GPU_FEW_TYPES(AM_CASE_)
#undef AM_CASE_
    gpu::check_last_error("mmq_few_init");
}

} // namespace am::kernels
