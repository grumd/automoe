// Tiled GEMMs for float weights (automoe's own; ggml calls cuBLAS here).
//
// Both kernels compute a BM x BN tile of y (rows o of the weights x tokens t) per block. The block's warps form
// KSPLIT groups that take turns over the K tiles and add up their partial tiles in a fixed order at the end, so a
// small output still spreads over enough warps and the result stays deterministic. Each group double-buffers its K
// tiles: the next tile is loaded into registers while the current one is multiplied from shared memory. Blocks are
// numbered in groups of kTileGroup token tiles so that the activation tiles of a group stay in L2 while the weight
// tiles stream past.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/float/gemm.cuh"
#include "kernels/quant/mma.cuh"

namespace am::kernels {

namespace {

constexpr int kTileGroup = 8;

// The block's tile of the grid: o_tile, t_tile.
__device__ __forceinline__ int2 tile_of_block(int n_o_tiles, int n_t_tiles) {
    const int per_group = kTileGroup * n_o_tiles;
    const int group = int(blockIdx.x) / per_group;
    const int first_t = group * kTileGroup;
    const int group_t = min(n_t_tiles - first_t, kTileGroup);
    const int local = int(blockIdx.x) % per_group;
    return make_int2(local / group_t, first_t + local % group_t);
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
// BF16 on tensor cores: mma m16n8k16 with fp32 accumulation. x is rounded to bf16 (round to nearest even) when a tile
// is stored to shared memory, as ggml's cuBLAS path converts all of x first.

constexpr int TC_BK = 32;
constexpr int TC_SK = TC_BK + 8; // bf16 per shared memory row: 80 bytes, so ldmatrix rows hit distinct banks

template <int BM, int BN, int WARPS_M, int WARPS_N, int KSPLIT>
struct TcConfig {
    static constexpr int bm = BM, bn = BN, warps_m = WARPS_M, warps_n = WARPS_N, ksplit = KSPLIT;
    static constexpr int group_threads = 32 * WARPS_M * WARPS_N;
    static constexpr int threads = group_threads * KSPLIT;
    static constexpr int stage = (BM + BN) * TC_SK; // bf16 per buffer
    static constexpr int smem = KSPLIT * 2 * stage * 2;
    static_assert(BM * BN * 4 <= smem || KSPLIT == 1);
};

template <class C>
__launch_bounds__(C::threads) __global__
    void gemm_bf16_tc(const nv_bfloat16* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                      const int n_in, const int n_out, const int n_tokens, const int64_t stride_w, const int n_o_tiles,
                      const int n_t_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= CC_AMPERE
    using namespace mma;
    constexpr int BM = C::bm, BN = C::bn, GT = C::group_threads, KSPLIT = C::ksplit;
    constexpr int WTM = BM / C::warps_m, WTN = BN / C::warps_n;
    constexpr int FM = WTM / 16, FN = WTN / 8;
    constexpr int A_PER = BM * TC_BK / 8 / GT; // 16-byte chunks of w (8 bf16) per thread
    constexpr int B_PER = BN * TC_BK / 4 / GT; // 16-byte chunks of x (4 floats) per thread
    static_assert(A_PER * GT * 8 == BM * TC_BK && B_PER * GT * 4 == BN * TC_BK);

    extern __shared__ __align__(16) char smem_raw[];
    const int tid = int(threadIdx.y) * WARP_SIZE +
                    int(threadIdx.x); // blocks are (32, warps): the mma tiles index lanes by threadIdx.x
    const int group = tid / GT;
    const int gtid = tid % GT;
    const int warp = gtid / 32;
    const int wm = warp / C::warps_n, wn = warp % C::warps_n;
    nv_bfloat16* const sbase = reinterpret_cast<nv_bfloat16*>(smem_raw) + group * 2 * C::stage;

    const int2 blk = tile_of_block(n_o_tiles, n_t_tiles);
    const int o0 = blk.x * BM, t0 = blk.y * BN;

    uint4 areg[A_PER];
    float4 breg[B_PER];
    const auto load = [&](int kt) {
        const int k0 = kt * TC_BK;
#pragma unroll
        for (int i = 0; i < A_PER; ++i) {
            const int c = gtid + i * GT;
            const int r = c / (TC_BK / 8), kc = c % (TC_BK / 8) * 8;
            areg[i] = o0 + r < n_out ? *reinterpret_cast<const uint4*>(w + (o0 + r) * stride_w + k0 + kc)
                                     : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < B_PER; ++i) {
            const int c = gtid + i * GT;
            const int r = c / (TC_BK / 4), kc = c % (TC_BK / 4) * 4;
            breg[i] = t0 + r < n_tokens ? *reinterpret_cast<const float4*>(x + int64_t(t0 + r) * n_in + k0 + kc)
                                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    const auto store = [&](int buf) {
        nv_bfloat16* as = sbase + buf * C::stage;
        nv_bfloat16* bs = as + BM * TC_SK;
#pragma unroll
        for (int i = 0; i < A_PER; ++i) {
            const int c = gtid + i * GT;
            const int r = c / (TC_BK / 8), kc = c % (TC_BK / 8) * 8;
            *reinterpret_cast<uint4*>(as + r * TC_SK + kc) = areg[i];
        }
#pragma unroll
        for (int i = 0; i < B_PER; ++i) {
            const int c = gtid + i * GT;
            const int r = c / (TC_BK / 4), kc = c % (TC_BK / 4) * 4;
            const nv_bfloat162 lo = __floats2bfloat162_rn(breg[i].x, breg[i].y);
            const nv_bfloat162 hi = __floats2bfloat162_rn(breg[i].z, breg[i].w);
            *reinterpret_cast<uint2*>(bs + r * TC_SK + kc) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
    };

    tile<16, 8, float> acc[FM][FN];
    const auto compute = [&](int buf) {
        const nv_bfloat16* as = sbase + buf * C::stage;
        const nv_bfloat16* bs = as + BM * TC_SK;
#pragma unroll
        for (int kk = 0; kk < TC_BK; kk += 16) {
            tile<16, 8, nv_bfloat162> a[FM];
            tile<8, 8, nv_bfloat162> b[FN];
#pragma unroll
            for (int i = 0; i < FM; ++i)
                load_ldmatrix(a[i], reinterpret_cast<const nv_bfloat162*>(as + (wm * WTM + i * 16) * TC_SK + kk),
                              TC_SK / 2);
#pragma unroll
            for (int j = 0; j < FN; ++j)
                load_ldmatrix(b[j], reinterpret_cast<const nv_bfloat162*>(bs + (wn * WTN + j * 8) * TC_SK + kk),
                              TC_SK / 2);
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int j = 0; j < FN; ++j)
                    mma::mma(acc[i][j], a[i], b[j]);
        }
    };

    // Every thread runs the same number of iterations, so __syncthreads stays uniform when the groups' K tile
    // counts differ by one.
    const int n_kt = n_in / TC_BK;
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
        (void)n_t_tiles;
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

template <class C, typename T>
__launch_bounds__(C::threads) __global__
    void gemm_simt(const T* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, const int n_in,
                   const int n_out, const int n_tokens, const int64_t stride_w, const int n_o_tiles,
                   const int n_t_tiles) {
    constexpr int BM = C::bm, BN = C::bn, TM = C::tm, TN = C::tn, GT = C::group_threads, KSPLIT = C::ksplit;
    constexpr int A_PER = BM * SIMT_BK / 4 / GT; // 4-value chunks per thread
    constexpr int B_PER = BN * SIMT_BK / 4 / GT;
    static_assert(A_PER * GT * 4 == BM * SIMT_BK && B_PER * GT * 4 == BN * SIMT_BK);
    static_assert(TM % 4 == 0 && TN % 4 == 0);

    extern __shared__ __align__(16) char smem_raw[];
    const int tid = int(threadIdx.y) * WARP_SIZE +
                    int(threadIdx.x); // blocks are (32, warps): the mma tiles index lanes by threadIdx.x
    const int group = tid / GT;
    const int gtid = tid % GT;
    const int tm = gtid / (BN / TN), tn = gtid % (BN / TN);
    float* const sbase = reinterpret_cast<float*>(smem_raw) + group * 2 * C::stage;

    const int2 blk = tile_of_block(n_o_tiles, n_t_tiles);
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
// Configurations, largest tile first. A call takes the largest tile that still gives every SM a block, else the last
// (smallest, K split over more warps).

using TcLarge = TcConfig<128, 128, 2, 4, 1>;
using TcMedium = TcConfig<64, 64, 2, 2, 2>;
using TcSmall = TcConfig<32, 32, 1, 1, 4>;
using SimtLarge = SimtConfig<64, 64, 8, 8, 1>;
using SimtSmall = SimtConfig<32, 32, 4, 4, 4>;

template <class C>
int64_t n_blocks(const GemmArgs& a) {
    return ((a.n_out + C::bm - 1) / C::bm) * ((a.n_tokens + C::bn - 1) / C::bn);
}

template <class C, class Kernel, typename T>
void launch(Kernel kernel, const T* w, const GemmArgs& a, cudaStream_t stream) {
    const int n_o_tiles = int((a.n_out + C::bm - 1) / C::bm);
    const int n_t_tiles = int((a.n_tokens + C::bn - 1) / C::bn);
    kernel<<<unsigned(n_o_tiles * n_t_tiles), dim3(WARP_SIZE, C::threads / WARP_SIZE), C::smem, stream>>>(
        w, a.x, a.y, int(a.n_in), int(a.n_out), int(a.n_tokens), a.stride_row_w, n_o_tiles, n_t_tiles);
}

template <class... Cs>
struct Configs {};

// Calls f.template operator()<C>() for the first config with at least sm_count blocks, or the last.
template <class C, class... Rest, class F>
void pick(Configs<C, Rest...>, const GemmArgs& a, int sm_count, F&& f) {
    if constexpr (sizeof...(Rest) == 0) {
        f.template operator()<C>();
    } else {
        if (n_blocks<C>(a) >= sm_count)
            f.template operator()<C>();
        else
            pick(Configs<Rest...>{}, a, sm_count, f);
    }
}

// Opts a kernel into the shared memory its config needs past the default.
template <class C, class Kernel>
Status allow_smem(Kernel kernel, const gpu::DeviceInfo& info) {
    if (size_t(C::smem) <= info.smem_per_block)
        return {};
    if (size_t(C::smem) > info.smem_per_block_optin)
        return make_error("gemm: needs {} bytes of shared memory per block, the device has {}", C::smem,
                          info.smem_per_block_optin);
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, C::smem);
    return {};
}

} // namespace

Status gemm_init() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    if (highest_compiled_arch(info.cc_major * 100 + info.cc_minor * 10) >= CC_AMPERE) {
        AM_CHECK(allow_smem<TcLarge>(gemm_bf16_tc<TcLarge>, info));
        AM_CHECK(allow_smem<TcMedium>(gemm_bf16_tc<TcMedium>, info));
        AM_CHECK(allow_smem<TcSmall>(gemm_bf16_tc<TcSmall>, info));
    }
    AM_CHECK(allow_smem<SimtLarge>(gemm_simt<SimtLarge, nv_bfloat16>, info));
    AM_CHECK(allow_smem<SimtSmall>(gemm_simt<SimtSmall, nv_bfloat16>, info));
    AM_CHECK(allow_smem<SimtLarge>(gemm_simt<SimtLarge, float>, info));
    AM_CHECK(allow_smem<SimtSmall>(gemm_simt<SimtSmall, float>, info));
    gpu::check_last_error("gemm_init");
    return {};
}

void gemm(const GemmArgs& a, cudaStream_t stream) {
    if (a.n_tokens <= 0)
        return;
    const gpu::DeviceInfo& info = gpu::current_device_info();
    const int cc = info.cc_major * 100 + info.cc_minor * 10;
    switch (a.type) {
    case QuantType::BF16: {
        const auto* w = static_cast<const nv_bfloat16*>(a.w);
        if (highest_compiled_arch(cc) >= CC_AMPERE) {
            pick(Configs<TcLarge, TcMedium, TcSmall>{}, a, info.sm_count,
                 [&]<class C>() { launch<C>(gemm_bf16_tc<C>, w, a, stream); });
        } else {
            pick(Configs<SimtLarge, SimtSmall>{}, a, info.sm_count,
                 [&]<class C>() { launch<C>(gemm_simt<C, nv_bfloat16>, w, a, stream); });
        }
        break;
    }
    case QuantType::F32: {
        const auto* w = static_cast<const float*>(a.w);
        pick(Configs<SimtLarge, SimtSmall>{}, a, info.sm_count,
             [&]<class C>() { launch<C>(gemm_simt<C, float>, w, a, stream); });
        break;
    }
    default:
        fatal("gemm: unsupported type");
    }
    gpu::check_last_error("gemm");
}

} // namespace am::kernels
