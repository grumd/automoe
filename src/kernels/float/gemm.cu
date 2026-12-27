// Tiled GEMMs for float weights (automoe's own; ggml calls cuBLAS here).
//
// Both kernels compute a BM x BN tile of y (rows o of the weights x tokens t) per block. The block's warps form
// KSPLIT groups that take turns over the K tiles and add up their partial tiles in a fixed order at the end, so a
// small output still spreads over enough warps and the result stays deterministic. Each group double-buffers its K
// tiles: the next tile is loaded into registers while the current one is multiplied from shared memory. Blocks are
// numbered in groups of token tiles sized from the device's L2 cache so that the activation tiles of a group stay in
// L2 while the weight tiles stream past.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/float/gemm.cuh"
#include "kernels/float/packed.cuh"
#include "kernels/quant/mma.cuh"

#include <algorithm>
#include <cstdint>

namespace am::kernels {

namespace {

// The dynamic shared memory every block may use without opting in (the same on every CUDA architecture), so the
// kernels need no launch attributes.
constexpr int kSmemNoOptIn = 48 * 1024;

// The block's tile of the grid: o_tile, t_tile. Blocks in a group share weight tiles in L2 across the group's token
// tiles; tile_group is sized from the device's L2 cache so the group's activation slice stays resident in L2.
__device__ __forceinline__ int2 tile_of_block(int n_o_tiles, int n_t_tiles, int tile_group) {
    const int per_group = tile_group * n_o_tiles;
    const int group = int(blockIdx.x) / per_group;
    const int first_t = group * tile_group;
    const int group_t = min(n_t_tiles - first_t, tile_group);
    const int local = int(blockIdx.x) % per_group;
    return make_int2(local / group_t, first_t + local % group_t);
}

int choose_tile_group(int bn, int64_t n_in, size_t elem_bytes, int n_t_tiles, size_t l2_cache_bytes) {
    if (n_t_tiles <= 1)
        return 1;
    // Keep one group's activation tiles within 3/4 of L2 so weight tiles reuse L2 across token tiles without
    // evicting the activation slice. Fall back to 4 MiB if the driver does not report L2 size.
    const size_t l2 = l2_cache_bytes > 0 ? l2_cache_bytes : (size_t(4) << 20);
    const size_t budget = (l2 * 3) / 4;
    const size_t slice = size_t(bn) * size_t(n_in) * elem_bytes;
    const int64_t fit = slice > 0 ? int64_t(budget / slice) : 8;
    return int(std::clamp<int64_t>(fit, 1, std::min<int64_t>(n_t_tiles, 32)));
}

// Adds the partial tiles of groups 1..KSPLIT-1 into group 0's, in order. acc has n floats per thread; red holds
// n floats per thread of a group. Returns false for the threads of groups other than 0.
template <int KSPLIT, int GT, int n>
__device__ __forceinline__ bool reduce_groups(float (&acc)[n], float* red, int group, int gtid) {
#pragma unroll 1
    for (int g = 1; g < KSPLIT; ++g) {
        __syncthreads();
        if (group == g) {
#pragma unroll
            for (int l = 0; l < n; ++l)
                red[l * GT + gtid] = acc[l];
        }
        __syncthreads();
        if (group == 0) {
#pragma unroll
            for (int l = 0; l < n; ++l)
                acc[l] += red[l * GT + gtid];
        }
    }
    return group == 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// BF16 and F16 on tensor cores: mma m16n8k16 with fp32 accumulation. x is rounded to the weight's type (round to
// nearest even) once into the caller's workspace, as ggml's cuBLAS path converts all of x first, and both operands
// then stream through cp.async into multi-stage swizzled shared tiles (no bank conflicts at 64-byte rows, half the
// activation bytes per tile).
//
// Blocks are grouped so that a group of token tiles reuses its weight tiles from L2 while the activation tiles of
// the group stay small enough for L2 across the group's output tiles.

constexpr int TC_BK = 32;

#ifdef CP_ASYNC_AVAILABLE
static __device__ __forceinline__ void cp_async_16_zfill(void* dst, const void* src, bool valid) {
    const unsigned d = unsigned(__cvta_generic_to_shared(dst));
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;" : : "r"(d), "l"(src), "r"(src_bytes));
}

static __device__ __forceinline__ void cp_async_commit_group() { asm volatile("cp.async.commit_group;"); }

template <int N>
static __device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" : : "n"(N));
}
#endif // CP_ASYNC_AVAILABLE

template <int BM, int BN, int WARPS_M, int WARPS_N, int KSPLIT, int STAGES, int MIN_BLOCKS = 1>
struct TcConfig {
    static constexpr int bm = BM, bn = BN, warps_m = WARPS_M, warps_n = WARPS_N, ksplit = KSPLIT;
    static constexpr int stages = STAGES;
    static constexpr int min_blocks = MIN_BLOCKS;
    static constexpr int group_threads = 32 * WARPS_M * WARPS_N;
    static constexpr int threads = group_threads * KSPLIT;
    static constexpr int stage = (BM + BN) * TC_BK; // T elements per buffer
    static constexpr int smem = KSPLIT * STAGES * stage * 2;
    static_assert(STAGES >= 2, "the tensor-core kernel needs a double-buffered shared tile");
    static_assert(BM * BN * 4 <= smem || KSPLIT == 1);
    static_assert(smem <= kSmemNoOptIn);
    static_assert(BM % (16 * WARPS_M) == 0 && BN % (8 * WARPS_N) == 0);
};

template <int BM, int BN, int GT>
__host__ __device__ constexpr bool tc_pack_fits() {
    constexpr int A_PER = BM * TC_BK / 8 / GT;
    constexpr int B_PER = BN * TC_BK / 8 / GT;
    return A_PER > 0 && B_PER > 0 && A_PER * GT * 8 == BM * TC_BK && B_PER * GT * 8 == BN * TC_BK;
}

template <typename T>
__global__ void round_x_kernel(const float* __restrict__ x, T* __restrict__ out, int64_t n_elems) {
    // n_elems is a multiple of 4 (n_in is a multiple of 16 and rows are contiguous).
    const int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i >= n_elems)
        return;
    const float4 v = *reinterpret_cast<const float4*>(x + i);
    const typename Packed2<T>::type lo = Packed2<T>::of(v.x, v.y);
    const typename Packed2<T>::type hi = Packed2<T>::of(v.z, v.w);
    *reinterpret_cast<uint2*>(out + i) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
}

template <class C, typename T>
__launch_bounds__(C::threads, C::min_blocks) __global__
    void gemm_tc(const T* __restrict__ w, const T* __restrict__ x, float* __restrict__ y, const int n_in,
                 const int n_out, const int n_tokens, const int64_t stride_w, const int n_o_tiles,
                 const int n_t_tiles, const int tile_group) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= CC_AMPERE
    using namespace mma;
    using T2 = typename Packed2<T>::type;
    constexpr int BM = C::bm, BN = C::bn, GT = C::group_threads, KSPLIT = C::ksplit, STAGES = C::stages;
    constexpr int WTM = BM / C::warps_m, WTN = BN / C::warps_n;
    constexpr int FM = WTM / 16, FN = WTN / 8;
    constexpr int A_PER = BM * TC_BK / 8 / GT; // 16-byte chunks of w (8 T) per thread
    constexpr int B_PER = BN * TC_BK / 8 / GT; // 16-byte chunks of x (8 T) per thread
    constexpr int STRIDE2 = TC_BK / 2;         // T2 elements per shared-memory row (64 bytes)
    constexpr int B_OFF2 = BM * STRIDE2;       // T2 offset of the activation tile in a stage
    static_assert(tc_pack_fits<BM, BN, GT>());

    extern __shared__ __align__(16) char smem_raw[];
    const int tid = int(threadIdx.y) * WARP_SIZE +
                    int(threadIdx.x); // blocks are (32, warps): the mma tiles index lanes by threadIdx.x
    const int group = tid / GT;
    const int gtid = tid % GT;
    const int warp = gtid / 32;
    const int wm = warp / C::warps_n, wn = warp % C::warps_n;
    T* const sbase = reinterpret_cast<T*>(smem_raw) + group * STAGES * C::stage;

    const int2 blk = tile_of_block(n_o_tiles, n_t_tiles, tile_group);
    const int o0 = blk.x * BM, t0 = blk.y * BN;

    // Both tiles are copied 16 bytes at a time into swizzled shared memory; out-of-range rows/columns are
    // zero-filled so the tail of a row length that is no multiple of TC_BK (4304 = 269 * 16) is zero past n_in.
    const auto issue_tile = [&](int buf, int kt) {
        const int k0 = kt * TC_BK;
        T2* stage2 = reinterpret_cast<T2*>(sbase + buf * C::stage);
        T2* as2 = stage2;
        T2* bs2 = stage2 + B_OFF2;
#pragma unroll
        for (int i = 0; i < A_PER; ++i) {
            const int c = gtid + i * GT;
            const int r = c / (TC_BK / 8), kc = c % (TC_BK / 8) * 8;
            const bool valid = o0 + r < n_out && k0 + kc + 8 <= n_in;
            const int off = int(swizzle<STRIDE2, T2>(uint32_t(r * STRIDE2 + kc / 2), uint32_t(r)));
            cp_async_16_zfill(as2 + off, valid ? w + int64_t(o0 + r) * stride_w + k0 + kc : w, valid);
        }
#pragma unroll
        for (int i = 0; i < B_PER; ++i) {
            const int c = gtid + i * GT;
            const int r = c / (TC_BK / 8), kc = c % (TC_BK / 8) * 8;
            const bool valid = t0 + r < n_tokens && k0 + kc + 8 <= n_in;
            const int off = int(swizzle<STRIDE2, T2>(uint32_t(r * STRIDE2 + kc / 2), uint32_t(r)));
            cp_async_16_zfill(bs2 + off, valid ? x + int64_t(t0 + r) * n_in + k0 + kc : x, valid);
        }
    };

    tile<16, 8, float> acc[FM][FN];
    const auto compute = [&](int buf) {
        const T2* as2 = reinterpret_cast<const T2*>(sbase + buf * C::stage);
        const T2* bs2 = as2 + B_OFF2;
#pragma unroll
        for (int kk = 0; kk < TC_BK; kk += 16) {
            const int kk2 = kk / 2;
            tile<16, 8, T2> a[FM];
            tile<8, 8, T2> b[FN];
#pragma unroll
            for (int i = 0; i < FM; ++i)
                load_ldmatrix_swizzled<STRIDE2>(a[i], as2, (wm * WTM + i * 16) * STRIDE2 + kk2);
#pragma unroll
            for (int j = 0; j < FN; ++j)
                load_ldmatrix_swizzled<STRIDE2>(b[j], bs2, (wn * WTN + j * 8) * STRIDE2 + kk2);
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int j = 0; j < FN; ++j)
                    mma::mma(acc[i][j], a[i], b[j]);
        }
    };

    // Every thread runs the same number of iterations, so __syncthreads stays uniform when the groups' K tile
    // counts differ by one.
    const int n_kt = (n_in + TC_BK - 1) / TC_BK;
    const int n_it = (n_kt + KSPLIT - 1) / KSPLIT;

    // Fill STAGES-1 stages with one cp.async group each.
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        const int kt = s * KSPLIT + group;
        if (s < n_it && kt < n_kt)
            issue_tile(s, kt);
        cp_async_commit_group();
    }
    cp_async_wait_group<STAGES - 2>();
    __syncthreads();

    for (int it = 0; it < n_it; ++it) {
        const int kt = it * KSPLIT + group;
        const int buf = it % STAGES;
        const int kt_next = (it + STAGES - 1) * KSPLIT + group;
        const int buf_next = (it + STAGES - 1) % STAGES;
        if (kt_next < n_kt)
            issue_tile(buf_next, kt_next);
        cp_async_commit_group();
        if (kt < n_kt)
            compute(buf);
        // Complete the next iteration's stage and publish this stage's copies before the barrier.
        cp_async_wait_group<STAGES - 2>();
        __syncthreads();
    }

    if constexpr (KSPLIT > 1) {
        float (&flat)[FM * FN * 4] = reinterpret_cast<float (&)[FM * FN * 4]>(acc);
        if (!reduce_groups<KSPLIT, GT>(flat, reinterpret_cast<float*>(smem_raw), group, gtid))
            return;
    }

#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j)
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int o = o0 + wm * WTM + i * 16 + tile<16, 8, float>::get_i(l);
                const int t = t0 + wn * WTN + j * 8 + tile<16, 8, float>::get_j(l);
                if (o < n_out && t < n_tokens)
                    y[int64_t(t) * n_out + o] = acc[i][j].x[l];
            }
#else
    (void)w, (void)x, (void)y, (void)n_in, (void)n_out, (void)n_tokens, (void)stride_w, (void)n_o_tiles,
        (void)n_t_tiles, (void)tile_group;
    (void)C::warps_m, (void)C::warps_n, (void)C::ksplit, (void)C::stages; // used only by the Ampere+ body
    NO_DEVICE_CODE;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// fp32 on the SIMT cores: each thread computes TM x TN outputs from tiles in shared memory, stored k-major.

constexpr int SIMT_BK = 16;

template <int BM, int BN, int TM, int TN, int KSPLIT>
struct SimtConfig {
    static constexpr int bm = BM, bn = BN, tm = TM, tn = TN, ksplit = KSPLIT;
    static constexpr int group_threads = (BM / TM) * (BN / TN);
    static constexpr int threads = group_threads * KSPLIT;
    static constexpr int lda = BM + 4, ldb = BN + 4;    // floats per k row
    static constexpr int stage = SIMT_BK * (lda + ldb); // floats per buffer
    static constexpr int smem = KSPLIT * 2 * stage * 4;
    static_assert(BM * BN * 4 <= smem || KSPLIT == 1);
    static_assert(smem <= kSmemNoOptIn);
};

__device__ __forceinline__ float4 load4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}

__device__ __forceinline__ float4 load4(const nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&u.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162*>(&u.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float4 load4(const __half* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

template <class C, typename T>
__launch_bounds__(C::threads) __global__
    void gemm_simt(const T* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, const int n_in,
                   const int n_out, const int n_tokens, const int64_t stride_w, const int n_o_tiles,
                   const int n_t_tiles, const int tile_group) {
    constexpr int BM = C::bm, BN = C::bn, TM = C::tm, TN = C::tn, GT = C::group_threads, KSPLIT = C::ksplit;
    constexpr int A_PER = BM * SIMT_BK / 4 / GT; // 4-value chunks per thread
    constexpr int B_PER = BN * SIMT_BK / 4 / GT;
    static_assert(A_PER * GT * 4 == BM * SIMT_BK && B_PER * GT * 4 == BN * SIMT_BK);
    static_assert(TM % 4 == 0 && TN % 4 == 0);

    extern __shared__ __align__(16) char smem_raw[];
    const int tid = int(threadIdx.y) * WARP_SIZE + int(threadIdx.x); // blocks are (32, warps), as for the TC kernel
    const int group = tid / GT;
    const int gtid = tid % GT;
    const int tm = gtid / (BN / TN), tn = gtid % (BN / TN);
    float* const sbase = reinterpret_cast<float*>(smem_raw) + group * 2 * C::stage;

    const int2 blk = tile_of_block(n_o_tiles, n_t_tiles, tile_group);
    const int o0 = blk.x * BM, t0 = blk.y * BN;

    float4 areg[A_PER], breg[B_PER];
    const auto load = [&](int kt) {
        const int k0 = kt * SIMT_BK;
#pragma unroll
        for (int i = 0; i < A_PER; ++i) {
            const int c = gtid + i * GT;
            const int r = c / (SIMT_BK / 4), kc = c % (SIMT_BK / 4) * 4;
            areg[i] = o0 + r < n_out ? load4(w + (o0 + r) * stride_w + k0 + kc) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int i = 0; i < B_PER; ++i) {
            const int c = gtid + i * GT;
            const int r = c / (SIMT_BK / 4), kc = c % (SIMT_BK / 4) * 4;
            breg[i] =
                t0 + r < n_tokens ? load4(x + int64_t(t0 + r) * n_in + k0 + kc) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    const auto store = [&](int buf) {
        float* as = sbase + buf * C::stage;
        float* bs = as + SIMT_BK * C::lda;
#pragma unroll
        for (int i = 0; i < A_PER; ++i) {
            const int c = gtid + i * GT;
            const int r = c / (SIMT_BK / 4), kc = c % (SIMT_BK / 4) * 4;
            as[(kc + 0) * C::lda + r] = areg[i].x;
            as[(kc + 1) * C::lda + r] = areg[i].y;
            as[(kc + 2) * C::lda + r] = areg[i].z;
            as[(kc + 3) * C::lda + r] = areg[i].w;
        }
#pragma unroll
        for (int i = 0; i < B_PER; ++i) {
            const int c = gtid + i * GT;
            const int r = c / (SIMT_BK / 4), kc = c % (SIMT_BK / 4) * 4;
            bs[(kc + 0) * C::ldb + r] = breg[i].x;
            bs[(kc + 1) * C::ldb + r] = breg[i].y;
            bs[(kc + 2) * C::ldb + r] = breg[i].z;
            bs[(kc + 3) * C::ldb + r] = breg[i].w;
        }
    };

    // Thread (tm, tn) owns rows tm * 4 + {0..3} of each 4 * (BM / TM) strip, and likewise for tokens, so that a warp's
    // shared memory reads are float4s at consecutive addresses.
    float acc[TM * TN] = {0.0f};
    const auto compute = [&](int buf) {
        const float* as = sbase + buf * C::stage;
        const float* bs = as + SIMT_BK * C::lda;
#pragma unroll
        for (int k = 0; k < SIMT_BK; ++k) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM / 4; ++i)
                *reinterpret_cast<float4*>(a + 4 * i) =
                    *reinterpret_cast<const float4*>(as + k * C::lda + i * (BM / TM) * 4 + tm * 4);
#pragma unroll
            for (int j = 0; j < TN / 4; ++j)
                *reinterpret_cast<float4*>(b + 4 * j) =
                    *reinterpret_cast<const float4*>(bs + k * C::ldb + j * (BN / TN) * 4 + tn * 4);
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i * TN + j] = fmaf(a[i], b[j], acc[i * TN + j]);
        }
    };

    const int n_kt = n_in / SIMT_BK;
    const int n_it = (n_kt + KSPLIT - 1) / KSPLIT;
    if (group < n_kt) {
        load(group);
        store(0);
    }
    __syncthreads();
    for (int it = 0; it < n_it; ++it) {
        const int kt = it * KSPLIT + group;
        const bool next = kt + KSPLIT < n_kt;
        if (next)
            load(kt + KSPLIT);
        if (kt < n_kt)
            compute(it & 1);
        if (next)
            store((it + 1) & 1);
        __syncthreads();
    }

    if constexpr (KSPLIT > 1) {
        if (!reduce_groups<KSPLIT, GT>(acc, reinterpret_cast<float*>(smem_raw), group, gtid))
            return;
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int o = o0 + (i / 4) * (BM / TM) * 4 + tm * 4 + i % 4;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int t = t0 + (j / 4) * (BN / TN) * 4 + tn * 4 + j % 4;
            if (o < n_out && t < n_tokens)
                y[int64_t(t) * n_out + o] = acc[i * TN + j];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Configurations, largest tile first. A call takes the largest tile that fills at least kMinSmFillPercent of the
// SMs, else the last (smallest, K split over more warps). Dropping a tile tier halves arithmetic intensity and adds
// K-split reduction overhead, which loses when the larger tile already fills most of a wave.

constexpr int kMinSmFillPercent = 75;

using TcLarge = TcConfig<128, 128, 2, 4, 1, 2, 2>;
using TcMedium = TcConfig<64, 64, 2, 2, 2, 2>;
using TcSmall = TcConfig<32, 32, 1, 1, 4, 2>;
using SimtLarge = SimtConfig<64, 64, 8, 8, 1>;
using SimtSmall = SimtConfig<32, 32, 4, 4, 4>;

template <class C>
int64_t n_blocks(const GemmArgs& a) {
    return ((a.n_out + C::bm - 1) / C::bm) * ((a.n_tokens + C::bn - 1) / C::bn);
}

template <class C, class Kernel, typename T, typename X>
void launch(Kernel kernel, const T* w, const X* x, const GemmArgs& a, const gpu::DeviceInfo& info,
            cudaStream_t stream) {
    const int n_o_tiles = int((a.n_out + C::bm - 1) / C::bm);
    const int n_t_tiles = int((a.n_tokens + C::bn - 1) / C::bn);
    const int tile_group = choose_tile_group(C::bn, a.n_in, sizeof(X), n_t_tiles, info.l2_cache_bytes);
    kernel<<<unsigned(n_o_tiles * n_t_tiles), dim3(WARP_SIZE, C::threads / WARP_SIZE), C::smem, stream>>>(
        w, x, a.y, int(a.n_in), int(a.n_out), int(a.n_tokens), a.stride_row_w, n_o_tiles, n_t_tiles, tile_group);
}

template <class... Cs>
struct Configs {};

// Calls f.template operator()<C>() for the first config filling at least kMinSmFillPercent of the SMs (and, for
// non-K-split large tiles, using more than half of each tile dimension to avoid padding waste), or the last.
template <class C, class... Rest, class F>
void pick(Configs<C, Rest...>, const GemmArgs& a, int sm_count, F&& f) {
    if constexpr (sizeof...(Rest) == 0) {
        f.template operator()<C>();
    } else {
        const bool tile_fits = C::ksplit > 1 || (a.n_out > C::bm / 2 && a.n_tokens > C::bn / 2);
        if (tile_fits && n_blocks<C>(a) * 100 >= int64_t(sm_count) * kMinSmFillPercent)
            f.template operator()<C>();
        else
            pick(Configs<Rest...>{}, a, sm_count, f);
    }
}

template <class T>
void launch_tc(const T* w, const GemmArgs& a, const gpu::DeviceInfo& info, cudaStream_t stream) {
    const T* xr = nullptr;
    if (a.x_rounded != nullptr) {
        xr = static_cast<const T*>(a.x_rounded);
    } else {
        const size_t need = gemm_workspace_bytes(a.type, a.n_in, a.n_tokens);
        if (a.ws == nullptr || a.ws_bytes < need)
            fatal("gemm: rounding x for {} rows x {} columns needs {} workspace bytes, got {}", a.n_tokens, a.n_in,
                  need, a.ws_bytes);
        gemm_round_x(a.type, a.x, a.n_in, a.n_tokens, a.ws, stream);
        xr = static_cast<const T*>(a.ws);
    }
    pick(Configs<TcLarge, TcMedium, TcSmall>{}, a, info.sm_count,
         [&]<class C>() { launch<C>(gemm_tc<C, T>, w, xr, a, info, stream); });
}

} // namespace

size_t gemm_workspace_bytes(QuantType type, int64_t n_in, int64_t n_tokens) {
    if ((type != QuantType::BF16 && type != QuantType::F16) || n_in <= 0 || n_tokens <= 0)
        return 0;
    const uint64_t bytes = uint64_t(n_in) * uint64_t(n_tokens) * 2;
    return size_t((bytes + 255) / 256 * 256);
}

void gemm_round_x(QuantType type, const float* x, int64_t n_in, int64_t n_tokens, void* out, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    const int64_t n = n_in * n_tokens;
    const unsigned threads = 256;
    const unsigned blocks = unsigned((n / 4 + threads - 1) / threads);
    if (type == QuantType::BF16)
        round_x_kernel<nv_bfloat16><<<blocks, threads, 0, stream>>>(x, static_cast<nv_bfloat16*>(out), n);
    else if (type == QuantType::F16)
        round_x_kernel<__half><<<blocks, threads, 0, stream>>>(x, static_cast<__half*>(out), n);
    else
        fatal("gemm_round_x: unsupported type");
    gpu::check_last_error("gemm_round_x");
}

void gemm(const GemmArgs& a, cudaStream_t stream) {
    if (a.n_tokens <= 0)
        return;
    const gpu::DeviceInfo& info = gpu::current_device_info();
    switch (a.type) {
    case QuantType::BF16: {
        const auto* w = static_cast<const nv_bfloat16*>(a.w);
        if (a.tensor_cores) {
            launch_tc(w, a, info, stream);
        } else {
            pick(Configs<SimtLarge, SimtSmall>{}, a, info.sm_count,
                 [&]<class C>() { launch<C>(gemm_simt<C, nv_bfloat16>, w, a.x, a, info, stream); });
        }
        break;
    }
    case QuantType::F16: {
        const auto* w = static_cast<const __half*>(a.w);
        if (a.tensor_cores) {
            launch_tc(w, a, info, stream);
        } else {
            pick(Configs<SimtLarge, SimtSmall>{}, a, info.sm_count,
                 [&]<class C>() { launch<C>(gemm_simt<C, __half>, w, a.x, a, info, stream); });
        }
        break;
    }
    case QuantType::F32: {
        const auto* w = static_cast<const float*>(a.w);
        pick(Configs<SimtLarge, SimtSmall>{}, a, info.sm_count,
             [&]<class C>() { launch<C>(gemm_simt<C, float>, w, a.x, a, info, stream); });
        break;
    }
    default:
        fatal("gemm: unsupported type");
    }
    gpu::check_last_error("gemm");
}

} // namespace am::kernels
