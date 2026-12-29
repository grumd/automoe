// Absorbed MLA per-head projections (mla_absorb_q / mla_expand_v):
// - Decode / small-batch path (n_tokens < 16 or no workspace / non-TC): splits n_out across grid.y (8 output rows per
//   CTA, 1 warp per row), stages xr in shared memory, and uses fast whole-block Q8_0 and vectorized F32/F16/BF16 dot
//   loops plus GatherPairCodec for all remaining AM_GPU_GATHER_TYPES.
// - Prefill Ampere+ tensor-core path (n_tokens >= 16 with workspace, n_in % 16 == 0): dequantizes the per-head weight
//   bank once to contiguous F16 (single F16 for F16/BF16 weights; hi+lo F16 split for Q8_0/F32/gather weights) in ws,
//   runs a batched m16n8k16 fp32-accumulate GEMM reading strided fp32 activations split into hi+lo F16 swizzled shared
//   tiles, and copies q_pe when requested.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/mla.h"
#include "kernels/quant/mma.cuh"
#include "kernels/quant/quant_traits.cuh"

#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace am::kernels {

namespace {

constexpr int kProjectBlockSize = 256;
constexpr int kProjectRowsPerBlock = kProjectBlockSize / WARP_SIZE; // 8 warps = 8 output rows per CTA
constexpr int64_t kProjectTcMinTokens = 16;

constexpr int kTcBM = 64;
constexpr int kTcBN = 64;
constexpr int kTcBK = 32;
constexpr int kTcWarpsM = 2;
constexpr int kTcWarpsN = 2;
constexpr int kTcWarps = kTcWarpsM * kTcWarpsN; // 4 warps = 128 threads
constexpr int kTcThreads = kTcWarps * WARP_SIZE;
constexpr int kTcStageElems = (kTcBM + 2 * kTcBN) * kTcBK;
constexpr int kTcStageElemsSplit = (2 * kTcBM + 2 * kTcBN) * kTcBK;
constexpr size_t kTcSmemBytes = size_t(2) * size_t(kTcStageElems) * sizeof(__half);           // 24 KiB
constexpr size_t kTcSmemBytesSplit = size_t(2) * size_t(kTcStageElemsSplit) * sizeof(__half); // 32 KiB

__host__ __device__ __forceinline__ bool is_aligned(const void* p, uint64_t align) {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1)) == 0;
}

__device__ __forceinline__ void split_f32_to_f16(float v, __half& hi, __half& lo) {
    hi = __float2half_rn(v);
    lo = __float2half_rn(v - __half2float(hi));
}

__device__ __forceinline__ void split_f32x2_to_f16x2(float2 v, __half2& hi, __half2& lo) {
    hi = __float22half2_rn(v);
    const float2 hf = __half22float2(hi);
    lo = __float22half2_rn(make_float2(v.x - hf.x, v.y - hf.y));
}

size_t mla_project_bank_bytes(int64_t n_heads, int64_t n_in, int64_t n_out) {
    if (n_heads <= 0 || n_in <= 0 || n_out <= 0)
        return 0;
    const size_t bytes = size_t(n_heads) * size_t(n_out) * size_t(n_in) * sizeof(uint16_t);
    return (bytes + 15) & ~size_t(15);
}

bool mla_project_tc_supported() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    return highest_compiled_arch(info.cc_major * 100 + info.cc_minor * 10) >= CC_AMPERE;
}

bool mla_weight_supported(QuantType type) {
    if (type == QuantType::F32 || type == QuantType::F16 || type == QuantType::BF16)
        return true;
    switch (type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        return true;
        AM_GPU_GATHER_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        return false;
    }
}

uint64_t mla_weight_alignment(QuantType type) {
    // Block structs with half2 members need 4-byte alignment; the remaining half/uint16 blocks need 2.
    if (type == QuantType::F32 || type == QuantType::Q2_K || type == QuantType::Q4_K || type == QuantType::Q5_K ||
        type == QuantType::Q4_1 || type == QuantType::Q5_1)
        return 4;
    return 2;
}

void check_mla_weight_bank(const BankView& bank, const char* what) {
    if (bank.data == nullptr)
        fatal("{}: weight data is null", what);
    if (bank.n_in <= 0 || bank.n_out <= 0 || bank.n_matrices <= 0)
        fatal("{}: invalid bank geometry n_in={} n_out={} n_matrices={}", what, bank.n_in, bank.n_out, bank.n_matrices);
    if (!mla_weight_supported(bank.type))
        fatal("{}: unsupported weight type {}", what, int(bank.type));
    const QuantInfo* q = quant_info(bank.type);
    if (q == nullptr)
        fatal("{}: unknown weight type {}", what, int(bank.type));
    if (bank.n_in % 2 != 0)
        fatal("{}: n_in {} must be even", what, bank.n_in);
    if (bank.n_in % q->block_elems != 0)
        fatal("{}: n_in {} is not a whole number of {} blocks", what, bank.n_in, q->name);
    const uint64_t min_row = uint64_t(bank.n_in / q->block_elems) * q->block_bytes;
    if (bank.row_bytes < min_row || bank.row_bytes % q->block_bytes != 0)
        fatal("{}: row_bytes {} must be whole {}-byte blocks covering {} values ({} bytes)", what, bank.row_bytes,
              q->block_bytes, bank.n_in, min_row);
    if (bank.matrix_bytes < uint64_t(bank.n_out) * bank.row_bytes || bank.matrix_bytes % q->block_bytes != 0)
        fatal("{}: matrix_bytes {} must be whole {}-byte blocks covering n_out * row_bytes ({})", what,
              bank.matrix_bytes, q->block_bytes, uint64_t(bank.n_out) * bank.row_bytes);
    const uint64_t align = mla_weight_alignment(bank.type);
    if (!is_aligned(bank.data, align) || bank.row_bytes % align != 0 || bank.matrix_bytes % align != 0)
        fatal("{}: weights, row_bytes {} and matrix_bytes {} must be {}-byte aligned", what, bank.row_bytes,
              bank.matrix_bytes, align);
}

// ---------------------------------------------------------------------------------------------------------------------
// Codecs for decode dot products and F16 bank dequantization

struct F32Codec {
    static constexpr bool kSplitW = true;

    static __device__ __forceinline__ float dot(const char* row, const float* sx, int64_t n_in, int lane) {
        const float* p = reinterpret_cast<const float*>(row);
        float acc = 0.0f;
        if (is_aligned(p, 16) && (n_in & 3) == 0) {
            const float4* p4 = reinterpret_cast<const float4*>(p);
            const float4* x4 = reinterpret_cast<const float4*>(sx);
            const int64_t n4 = n_in / 4;
            for (int64_t k = lane; k < n4; k += WARP_SIZE) {
                const float4 w = p4[k];
                const float4 x = x4[k];
                acc = fmaf(w.x, x.x, acc);
                acc = fmaf(w.y, x.y, acc);
                acc = fmaf(w.z, x.z, acc);
                acc = fmaf(w.w, x.w, acc);
            }
        } else {
            for (int64_t k = lane; k < n_in; k += WARP_SIZE)
                acc = fmaf(p[k], sx[k], acc);
        }
        return acc;
    }

    static __device__ __forceinline__ void dequant_f16_split(const char* row, __half* dst_hi, __half* dst_lo,
                                                             int64_t n_in, int lane) {
        const float* p = reinterpret_cast<const float*>(row);
        if (is_aligned(p, 16) && (n_in & 3) == 0) {
            const float4* p4 = reinterpret_cast<const float4*>(p);
            uint2* dh4 = reinterpret_cast<uint2*>(dst_hi);
            uint2* dl4 = reinterpret_cast<uint2*>(dst_lo);
            const int64_t n4 = n_in / 4;
            for (int64_t k = lane; k < n4; k += WARP_SIZE) {
                const float4 v = p4[k];
                __half2 h0, l0, h1, l1;
                split_f32x2_to_f16x2(make_float2(v.x, v.y), h0, l0);
                split_f32x2_to_f16x2(make_float2(v.z, v.w), h1, l1);
                dh4[k] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
                dl4[k] = make_uint2(*reinterpret_cast<const uint32_t*>(&l0), *reinterpret_cast<const uint32_t*>(&l1));
            }
        } else {
            for (int64_t k = lane; k < n_in; k += WARP_SIZE)
                split_f32_to_f16(p[k], dst_hi[k], dst_lo[k]);
        }
    }
};

struct F16Codec {
    static constexpr bool kSplitW = false;

    static __device__ __forceinline__ float dot(const char* row, const float* sx, int64_t n_in, int lane) {
        float acc = 0.0f;
        if (is_aligned(row, 4)) {
            const __half2* p2 = reinterpret_cast<const __half2*>(row);
            const float2* x2 = reinterpret_cast<const float2*>(sx);
            const int64_t n2 = n_in / 2;
            for (int64_t k = lane; k < n2; k += WARP_SIZE) {
                const float2 w = __half22float2(p2[k]);
                const float2 x = x2[k];
                acc = fmaf(w.x, x.x, acc);
                acc = fmaf(w.y, x.y, acc);
            }
        } else {
            const __half* p = reinterpret_cast<const __half*>(row);
            for (int64_t k = lane; k < n_in; k += WARP_SIZE)
                acc = fmaf(__half2float(p[k]), sx[k], acc);
        }
        return acc;
    }

    static __device__ __forceinline__ void dequant_f16(const char* row, __half* dst, int64_t n_in, int lane) {
        if (is_aligned(row, 16) && (n_in & 7) == 0) {
            const uint4* p8 = reinterpret_cast<const uint4*>(row);
            uint4* d8 = reinterpret_cast<uint4*>(dst);
            const int64_t n8 = n_in / 8;
            for (int64_t k = lane; k < n8; k += WARP_SIZE)
                d8[k] = p8[k];
        } else {
            const __half* p = reinterpret_cast<const __half*>(row);
            for (int64_t k = lane; k < n_in; k += WARP_SIZE)
                dst[k] = p[k];
        }
    }
};

struct BF16Codec {
    static constexpr bool kSplitW = false;

    static __device__ __forceinline__ float dot(const char* row, const float* sx, int64_t n_in, int lane) {
        float acc = 0.0f;
        if (is_aligned(row, 4)) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(row);
            const float2* x2 = reinterpret_cast<const float2*>(sx);
            const int64_t n2 = n_in / 2;
            for (int64_t k = lane; k < n2; k += WARP_SIZE) {
                const float2 w = __bfloat1622float2(p2[k]);
                const float2 x = x2[k];
                acc = fmaf(w.x, x.x, acc);
                acc = fmaf(w.y, x.y, acc);
            }
        } else {
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(row);
            for (int64_t k = lane; k < n_in; k += WARP_SIZE)
                acc = fmaf(__bfloat162float(p[k]), sx[k], acc);
        }
        return acc;
    }

    static __device__ __forceinline__ void dequant_f16(const char* row, __half* dst, int64_t n_in, int lane) {
        if (is_aligned(row, 4)) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(row);
            __half2* d2 = reinterpret_cast<__half2*>(dst);
            const int64_t n2 = n_in / 2;
            for (int64_t k = lane; k < n2; k += WARP_SIZE)
                d2[k] = __float22half2_rn(__bfloat1622float2(p2[k]));
        } else {
            const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(row);
            for (int64_t k = lane; k < n_in; k += WARP_SIZE)
                dst[k] = __float2half_rn(__bfloat162float(p[k]));
        }
    }
};

struct Q8_0Codec {
    static constexpr bool kSplitW = true;

    static __device__ __forceinline__ float dot(const char* row, const float* sx, int64_t n_in, int lane) {
        const block_q8_0* blocks = reinterpret_cast<const block_q8_0*>(row);
        const int64_t n_blocks = n_in / QK8_0;
        float acc = 0.0f;
#pragma unroll 4
        for (int64_t ib = 0; ib < n_blocks; ++ib) {
            const float d = __half2float(blocks[ib].d);
            const float w = d * float(blocks[ib].qs[lane]);
            acc = fmaf(w, sx[ib * QK8_0 + lane], acc);
        }
        return acc;
    }

    static __device__ __forceinline__ void dequant_f16_split(const char* row, __half* dst_hi, __half* dst_lo,
                                                             int64_t n_in, int lane) {
        const block_q8_0* blocks = reinterpret_cast<const block_q8_0*>(row);
        const int64_t n_blocks = n_in / QK8_0;
#pragma unroll 4
        for (int64_t ib = 0; ib < n_blocks; ++ib) {
            const float d = __half2float(blocks[ib].d);
            const int64_t idx = ib * QK8_0 + lane;
            split_f32_to_f16(d * float(blocks[ib].qs[lane]), dst_hi[idx], dst_lo[idx]);
        }
    }
};

template <QuantType type>
struct GatherCodec {
    static constexpr bool kSplitW = true;
    using Tr = QuantTraits<type>;

    static __device__ __forceinline__ void decode_pair(const void* row, int64_t k, float2& v, int64_t& d0,
                                                       int64_t& d1) {
        constexpr int qk = Tr::qk;
        constexpr int qr = Tr::qr;
        constexpr int y_off = qr == 1 ? 1 : qk / 2;
        const int64_t i00 = 2 * k;
        const int64_t ib = i00 / qk;
        const int iqs = int((i00 % qk) / qr);
        const int64_t ybs = i00 - i00 % qk;
        Tr::dequantize(row, ib, iqs, v);
        d0 = ybs + iqs;
        d1 = ybs + iqs + y_off;
    }

    static __device__ __forceinline__ float dot(const char* row, const float* sx, int64_t n_in, int lane) {
        const int64_t n_pairs = n_in / 2;
        float acc = 0.0f;
        for (int64_t k = lane; k < n_pairs; k += WARP_SIZE) {
            float2 w;
            int64_t d0 = 0;
            int64_t d1 = 0;
            decode_pair(row, k, w, d0, d1);
            acc = fmaf(w.x, sx[d0], acc);
            acc = fmaf(w.y, sx[d1], acc);
        }
        return acc;
    }

    static __device__ __forceinline__ void dequant_f16_split(const char* row, __half* dst_hi, __half* dst_lo,
                                                             int64_t n_in, int lane) {
        const int64_t n_pairs = n_in / 2;
        for (int64_t k = lane; k < n_pairs; k += WARP_SIZE) {
            float2 w;
            int64_t d0 = 0;
            int64_t d1 = 0;
            decode_pair(row, k, w, d0, d1);
            split_f32_to_f16(w.x, dst_hi[d0], dst_lo[d0]);
            split_f32_to_f16(w.y, dst_hi[d1], dst_lo[d1]);
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// 1. Decode / small-batch projection kernel: grid.x = n_tokens * n_heads, grid.y = ceil(n_out / 8).

template <class Codec, bool kGate, bool kCopyPe>
__global__ void k_mla_project(const char* __restrict__ data, const int64_t* __restrict__ offsets, uint64_t row_bytes,
                              uint64_t matrix_bytes, const float* __restrict__ x, const float* __restrict__ gate,
                              const float* __restrict__ q_pe, float* __restrict__ y, int64_t n_heads, int64_t n_in,
                              int64_t n_out, int64_t out_stride, int64_t qk_rope_dim, bool stage_smem,
                              float out_scale) {
    const int64_t row_index = int64_t(blockIdx.x); // token * n_heads + head
    const int64_t h = row_index % n_heads;
    const char* mat = data + (offsets != nullptr ? offsets[h] : h * int64_t(matrix_bytes));
    const float* xr = x + row_index * n_in;
    float* yr = y + row_index * out_stride;

    extern __shared__ __align__(16) float sx[];
    const float* x_src = xr;
    if (stage_smem) {
        for (int64_t i = int64_t(threadIdx.x); i < n_in; i += int64_t(blockDim.x))
            sx[i] = xr[i];
        __syncthreads();
        x_src = sx;
    }

    const int warp = int(threadIdx.x) / WARP_SIZE;
    const int lane = int(threadIdx.x) & (WARP_SIZE - 1);
    const int64_t o_stride = int64_t(gridDim.y) * kProjectRowsPerBlock;
    for (int64_t o = int64_t(blockIdx.y) * kProjectRowsPerBlock + warp; o < n_out; o += o_stride) {
        const char* row = mat + o * int64_t(row_bytes);
        const float sum = warp_reduce_sum(Codec::dot(row, x_src, n_in, lane));
        if (lane == 0) {
            float v = sum * out_scale;
            if constexpr (kGate)
                v *= 1.0f / (1.0f + expf(-gate[row_index * n_out + o]));
            yr[o] = v;
        }
    }

    if constexpr (kCopyPe) {
        if (blockIdx.y == 0 && qk_rope_dim > 0) {
            const float* pe = q_pe + row_index * qk_rope_dim;
            float* dst = yr + n_out;
            for (int64_t d = int64_t(threadIdx.x); d < qk_rope_dim; d += int64_t(blockDim.x))
                dst[d] = pe[d];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Prefill Ampere+ tensor-core path: bank dequant -> batched m16n8k16 GEMM -> optional q_pe copy.

template <class Codec>
__global__ void k_mla_dequant_bank_f16(const char* __restrict__ data, const int64_t* __restrict__ offsets,
                                       uint64_t row_bytes, uint64_t matrix_bytes, __half* __restrict__ w_f16,
                                       int64_t n_heads, int64_t n_in, int64_t n_out) {
    const int warp = int(threadIdx.x) / WARP_SIZE;
    const int lane = int(threadIdx.x) & (WARP_SIZE - 1);
    const int64_t row_id = int64_t(blockIdx.x) * kProjectRowsPerBlock + warp;
    if (row_id >= n_heads * n_out)
        return;
    const int64_t h = row_id / n_out;
    const int64_t o = row_id - h * n_out;
    const char* mat = data + (offsets != nullptr ? offsets[h] : h * int64_t(matrix_bytes));
    const char* src = mat + o * int64_t(row_bytes);
    __half* dst = w_f16 + row_id * n_in;
    Codec::dequant_f16(src, dst, n_in, lane);
}

template <class Codec>
__global__ void k_mla_dequant_bank_f16_split(const char* __restrict__ data, const int64_t* __restrict__ offsets,
                                             uint64_t row_bytes, uint64_t matrix_bytes, __half* __restrict__ w_hi,
                                             __half* __restrict__ w_lo, int64_t n_heads, int64_t n_in, int64_t n_out) {
    const int warp = int(threadIdx.x) / WARP_SIZE;
    const int lane = int(threadIdx.x) & (WARP_SIZE - 1);
    const int64_t row_id = int64_t(blockIdx.x) * kProjectRowsPerBlock + warp;
    if (row_id >= n_heads * n_out)
        return;
    const int64_t h = row_id / n_out;
    const int64_t o = row_id - h * n_out;
    const char* mat = data + (offsets != nullptr ? offsets[h] : h * int64_t(matrix_bytes));
    const char* src = mat + o * int64_t(row_bytes);
    Codec::dequant_f16_split(src, w_hi + row_id * n_in, w_lo + row_id * n_in, n_in, lane);
}

#ifdef CP_ASYNC_AVAILABLE
static __device__ __forceinline__ void mla_cp_async_16_zfill(void* dst, const void* src, bool valid) {
    const unsigned d = unsigned(__cvta_generic_to_shared(dst));
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;" : : "r"(d), "l"(src), "r"(src_bytes));
}

static __device__ __forceinline__ void mla_cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}

template <int N>
static __device__ __forceinline__ void mla_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" : : "n"(N));
}
#endif

template <bool kGate, bool kSplitW>
__launch_bounds__(kTcThreads, 2) __global__
    void k_mla_project_tc(const __half* __restrict__ w_hi, const __half* __restrict__ w_lo, const float* __restrict__ x,
                          const float* __restrict__ gate, float* __restrict__ y, int64_t n_tokens, int64_t n_heads,
                          int64_t n_in, int64_t n_out, int64_t out_stride, float out_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= CC_AMPERE
    using namespace mma;
    constexpr int WTM = kTcBM / kTcWarpsM;       // 32
    constexpr int WTN = kTcBN / kTcWarpsN;       // 32
    constexpr int FM = WTM / 16;                 // 2
    constexpr int FN = WTN / 8;                  // 4
    constexpr int STAGE_ELEMS = kSplitW ? kTcStageElemsSplit : kTcStageElems;
    constexpr int STRIDE2 = kTcBK / 2;                           // 16 half2 = 64 bytes/row
    constexpr int A_LO_OFF2 = kTcBM * STRIDE2;                   // half2 offset of A_lo tile when kSplitW
    constexpr int B_HI_OFF2 = (kSplitW ? 2 : 1) * kTcBM * STRIDE2; // half2 offset of B_hi tile within a stage
    constexpr int B_LO_OFF2 = B_HI_OFF2 + kTcBN * STRIDE2;       // half2 offset of B_lo tile within a stage
    constexpr int A_PER = (kTcBM * kTcBK / 8) / kTcThreads;      // 2 chunks of 8 halves per thread
    constexpr int B_PER = (kTcBN * kTcBK / 8) / kTcThreads;      // 2 chunks of 8 floats per thread
    static_assert(A_PER * kTcThreads * 8 == kTcBM * kTcBK);
    static_assert(B_PER * kTcThreads * 8 == kTcBN * kTcBK);

    extern __shared__ __align__(16) char smem_raw[];
    const int tid = int(threadIdx.y) * WARP_SIZE + int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int wm = warp / kTcWarpsN;
    const int wn = warp % kTcWarpsN;

    const int64_t o0 = int64_t(blockIdx.x) * kTcBM;
    const int64_t t0 = int64_t(blockIdx.y) * kTcBN;
    const int64_t h = int64_t(blockIdx.z);
    const __half* w_hi_head = w_hi + h * n_out * n_in;
    const __half* w_lo_head = kSplitW ? w_lo + h * n_out * n_in : nullptr;
    const bool x_aligned16 = is_aligned(x, 16);

    const auto issue_a = [&](int buf, int kt) {
        const int64_t k0 = int64_t(kt) * kTcBK;
        __half2* a_hi2 = reinterpret_cast<__half2*>(reinterpret_cast<__half*>(smem_raw) + buf * STAGE_ELEMS);
        __half2* a_lo2 = a_hi2 + A_LO_OFF2;
#pragma unroll
        for (int i = 0; i < A_PER; ++i) {
            const int c = tid + i * kTcThreads;
            const int r = c / (kTcBK / 8);
            const int kc = (c % (kTcBK / 8)) * 8;
            const bool valid = (o0 + r < n_out) && (k0 + kc + 8 <= n_in);
            const int off = int(swizzle<STRIDE2, __half2>(uint32_t(r * STRIDE2 + kc / 2), uint32_t(r)));
            mla_cp_async_16_zfill(a_hi2 + off, valid ? w_hi_head + (o0 + r) * n_in + k0 + kc : w_hi_head, valid);
            if constexpr (kSplitW)
                mla_cp_async_16_zfill(a_lo2 + off, valid ? w_lo_head + (o0 + r) * n_in + k0 + kc : w_lo_head, valid);
        }
    };

    const auto load_b_to_smem = [&](int buf, int kt) {
        const int64_t k0 = int64_t(kt) * kTcBK;
        __half2* stage2 = reinterpret_cast<__half2*>(reinterpret_cast<__half*>(smem_raw) + buf * STAGE_ELEMS);
        __half2* b_hi2 = stage2 + B_HI_OFF2;
        __half2* b_lo2 = stage2 + B_LO_OFF2;
#pragma unroll
        for (int i = 0; i < B_PER; ++i) {
            const int c = tid + i * kTcThreads;
            const int r = c / (kTcBK / 8);
            const int kc = (c % (kTcBK / 8)) * 8;
            const bool valid = (t0 + r < n_tokens) && (k0 + kc + 8 <= n_in);
            const int off = int(swizzle<STRIDE2, __half2>(uint32_t(r * STRIDE2 + kc / 2), uint32_t(r)));
            uint4 packed_hi = make_uint4(0u, 0u, 0u, 0u);
            uint4 packed_lo = make_uint4(0u, 0u, 0u, 0u);
            if (valid) {
                const float* xp = x + ((t0 + r) * n_heads + h) * n_in + k0 + kc;
                float4 v0, v1;
                if (x_aligned16) {
                    v0 = *reinterpret_cast<const float4*>(xp);
                    v1 = *reinterpret_cast<const float4*>(xp + 4);
                } else {
                    v0 = make_float4(xp[0], xp[1], xp[2], xp[3]);
                    v1 = make_float4(xp[4], xp[5], xp[6], xp[7]);
                }
                __half2 h0, l0, h1, l1, h2, l2, h3, l3;
                split_f32x2_to_f16x2(make_float2(v0.x, v0.y), h0, l0);
                split_f32x2_to_f16x2(make_float2(v0.z, v0.w), h1, l1);
                split_f32x2_to_f16x2(make_float2(v1.x, v1.y), h2, l2);
                split_f32x2_to_f16x2(make_float2(v1.z, v1.w), h3, l3);
                packed_hi =
                    make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                               *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
                packed_lo =
                    make_uint4(*reinterpret_cast<const uint32_t*>(&l0), *reinterpret_cast<const uint32_t*>(&l1),
                               *reinterpret_cast<const uint32_t*>(&l2), *reinterpret_cast<const uint32_t*>(&l3));
            }
            *reinterpret_cast<uint4*>(b_hi2 + off) = packed_hi;
            *reinterpret_cast<uint4*>(b_lo2 + off) = packed_lo;
        }
    };

    tile<16, 8, float> acc[FM][FN];
    const auto compute = [&](int buf) {
        const __half2* a_hi2 =
            reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(smem_raw) + buf * STAGE_ELEMS);
        const __half2* b_hi2 = a_hi2 + B_HI_OFF2;
        const __half2* b_lo2 = a_hi2 + B_LO_OFF2;
#pragma unroll
        for (int kk = 0; kk < kTcBK; kk += 16) {
            const int kk2 = kk / 2;
            tile<16, 8, __half2> a_hi[FM];
            tile<8, 8, __half2> b_hi[FN];
            tile<8, 8, __half2> b_lo[FN];
#pragma unroll
            for (int i = 0; i < FM; ++i)
                load_ldmatrix_swizzled<STRIDE2>(a_hi[i], a_hi2, (wm * WTM + i * 16) * STRIDE2 + kk2);
#pragma unroll
            for (int j = 0; j < FN; ++j) {
                load_ldmatrix_swizzled<STRIDE2>(b_hi[j], b_hi2, (wn * WTN + j * 8) * STRIDE2 + kk2);
                load_ldmatrix_swizzled<STRIDE2>(b_lo[j], b_lo2, (wn * WTN + j * 8) * STRIDE2 + kk2);
            }
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
                for (int j = 0; j < FN; ++j) {
                    mma::mma(acc[i][j], a_hi[i], b_hi[j]);
                    mma::mma(acc[i][j], a_hi[i], b_lo[j]);
                }
            if constexpr (kSplitW) {
                const __half2* a_lo2 = a_hi2 + A_LO_OFF2;
                tile<16, 8, __half2> a_lo[FM];
#pragma unroll
                for (int i = 0; i < FM; ++i)
                    load_ldmatrix_swizzled<STRIDE2>(a_lo[i], a_lo2, (wm * WTM + i * 16) * STRIDE2 + kk2);
#pragma unroll
                for (int i = 0; i < FM; ++i)
#pragma unroll
                    for (int j = 0; j < FN; ++j)
                        mma::mma(acc[i][j], a_lo[i], b_hi[j]);
            }
        }
    };

    const int n_kt = int((n_in + kTcBK - 1) / kTcBK);
    issue_a(0, 0);
    mla_cp_async_commit();
    load_b_to_smem(0, 0);
    mla_cp_async_wait<0>();
    __syncthreads();

    for (int kt = 0; kt < n_kt; ++kt) {
        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < n_kt) {
            issue_a(nxt, kt + 1);
            mla_cp_async_commit();
        }
        compute(cur);
        if (kt + 1 < n_kt) {
            load_b_to_smem(nxt, kt + 1);
            mla_cp_async_wait<0>();
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < FM; ++i) {
#pragma unroll
        for (int j = 0; j < FN; ++j) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int64_t o = o0 + wm * WTM + i * 16 + tile<16, 8, float>::get_i(l);
                const int64_t t = t0 + wn * WTN + j * 8 + tile<16, 8, float>::get_j(l);
                if (o < n_out && t < n_tokens) {
                    const int64_t row_index = t * n_heads + h;
                    float v = acc[i][j].x[l] * out_scale;
                    if constexpr (kGate)
                        v *= 1.0f / (1.0f + expf(-gate[row_index * n_out + o]));
                    y[row_index * out_stride + o] = v;
                }
            }
        }
    }
#else
    (void)w_hi, (void)w_lo, (void)x, (void)gate, (void)y, (void)n_tokens, (void)n_heads, (void)n_in, (void)n_out,
        (void)out_stride, (void)out_scale;
    NO_DEVICE_CODE;
#endif
}

__global__ void k_mla_copy_pe(const float* __restrict__ q_pe, float* __restrict__ y, int64_t n_rows, int64_t n_out,
                              int64_t out_stride, int64_t qk_rope_dim) {
    const int64_t total = n_rows * qk_rope_dim;
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + int64_t(threadIdx.x);
    if (idx >= total)
        return;
    const int64_t row = idx / qk_rope_dim;
    const int64_t d = idx - row * qk_rope_dim;
    y[row * out_stride + n_out + d] = q_pe[idx];
}

template <class F>
void dispatch_mla_codec(QuantType type, F&& fn) {
    switch (type) {
    case QuantType::F32:
        fn(F32Codec{});
        break;
    case QuantType::F16:
        fn(F16Codec{});
        break;
    case QuantType::BF16:
        fn(BF16Codec{});
        break;
    case QuantType::Q8_0:
        fn(Q8_0Codec{});
        break;
    default:
        switch (type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        fn(GatherCodec<QuantType::name>{});                                                                            \
        break;
            AM_GPU_GATHER_TYPES(AM_CASE_)
#undef AM_CASE_
        default:
            fatal("mla project: unsupported weight type {}", int(type));
        }
        break;
    }
}

template <bool kGate, bool kCopyPe>
void launch_mla_project(const BankView& bank, const float* x, const float* gate, const float* q_pe, float* y,
                        int64_t n_tokens, int64_t out_stride, int64_t qk_rope_dim, void* ws, size_t ws_bytes,
                        float out_scale, cudaStream_t stream) {
    const bool split_w = bank.type != QuantType::F16 && bank.type != QuantType::BF16;
    const size_t bank_bytes = mla_project_bank_bytes(bank.n_matrices, bank.n_in, bank.n_out);
    const size_t need_ws = split_w ? 2 * bank_bytes : bank_bytes;
    const int64_t n_o_tiles = (bank.n_out + kTcBM - 1) / kTcBM;
    const int64_t n_t_tiles = (n_tokens + kTcBN - 1) / kTcBN;
    const bool use_tc = n_tokens >= kProjectTcMinTokens && ws != nullptr && ws_bytes >= need_ws && is_aligned(ws, 16) &&
                        (bank.n_in % 16 == 0) && mla_project_tc_supported() && n_t_tiles <= 65535 &&
                        bank.n_matrices <= 65535;

    if (use_tc) {
        auto* w_hi = static_cast<__half*>(ws);
        auto* w_lo = split_w ? reinterpret_cast<__half*>(static_cast<char*>(ws) + bank_bytes) : nullptr;
        const int64_t total_rows = bank.n_matrices * bank.n_out;
        const unsigned dq_grid = unsigned((total_rows + kProjectRowsPerBlock - 1) / kProjectRowsPerBlock);
        dispatch_mla_codec(bank.type, [&](auto codec) {
            using Codec = decltype(codec);
            if constexpr (Codec::kSplitW) {
                k_mla_dequant_bank_f16_split<Codec><<<dq_grid, kProjectBlockSize, 0, stream>>>(
                    static_cast<const char*>(bank.data), bank.offsets, bank.row_bytes, bank.matrix_bytes, w_hi, w_lo,
                    bank.n_matrices, bank.n_in, bank.n_out);
            } else {
                k_mla_dequant_bank_f16<Codec><<<dq_grid, kProjectBlockSize, 0, stream>>>(
                    static_cast<const char*>(bank.data), bank.offsets, bank.row_bytes, bank.matrix_bytes, w_hi,
                    bank.n_matrices, bank.n_in, bank.n_out);
            }
        });

        const dim3 tc_grid(unsigned(n_o_tiles), unsigned(n_t_tiles), unsigned(bank.n_matrices));
        const dim3 tc_block(WARP_SIZE, kTcWarps);
        if (split_w) {
            k_mla_project_tc<kGate, /*kSplitW=*/true><<<tc_grid, tc_block, kTcSmemBytesSplit, stream>>>(
                w_hi, w_lo, x, gate, y, n_tokens, bank.n_matrices, bank.n_in, bank.n_out, out_stride, out_scale);
        } else {
            k_mla_project_tc<kGate, /*kSplitW=*/false><<<tc_grid, tc_block, kTcSmemBytes, stream>>>(
                w_hi, nullptr, x, gate, y, n_tokens, bank.n_matrices, bank.n_in, bank.n_out, out_stride, out_scale);
        }

        if constexpr (kCopyPe) {
            if (qk_rope_dim > 0) {
                const int64_t n_rows = n_tokens * bank.n_matrices;
                const int64_t total_pe = n_rows * qk_rope_dim;
                const unsigned pe_grid = unsigned((total_pe + kProjectBlockSize - 1) / kProjectBlockSize);
                k_mla_copy_pe<<<pe_grid, kProjectBlockSize, 0, stream>>>(q_pe, y, n_rows, bank.n_out, out_stride,
                                                                         qk_rope_dim);
            }
        }
        return;
    }

    const size_t x_smem = size_t(bank.n_in) * sizeof(float);
    const bool stage_smem = x_smem <= gpu::current_device_info().smem_per_block;
    const int64_t n_out_blocks = std::min<int64_t>((bank.n_out + kProjectRowsPerBlock - 1) / kProjectRowsPerBlock,
                                                   65535);
    const dim3 grid(unsigned(n_tokens * bank.n_matrices), unsigned(n_out_blocks), 1);
    dispatch_mla_codec(bank.type, [&](auto codec) {
        using Codec = decltype(codec);
        k_mla_project<Codec, kGate, kCopyPe><<<grid, kProjectBlockSize, stage_smem ? x_smem : 0, stream>>>(
            static_cast<const char*>(bank.data), bank.offsets, bank.row_bytes, bank.matrix_bytes, x, gate, q_pe, y,
            bank.n_matrices, bank.n_in, bank.n_out, out_stride, qk_rope_dim, stage_smem, out_scale);
    });
}

} // namespace

size_t mla_project_workspace_bytes(int64_t n_heads, int64_t n_in, int64_t n_out) {
    return 2 * mla_project_bank_bytes(n_heads, n_in, n_out);
}

void mla_absorb_q(const BankView& wk_b, const float* q_nope, const float* q_pe, float* q_cur, int64_t n_tokens,
                  int64_t qk_rope_dim, cudaStream_t stream, void* ws, size_t ws_bytes, float out_scale) {
    if (n_tokens <= 0)
        return;
    if (qk_rope_dim < 0)
        fatal("mla_absorb_q: qk_rope_dim {} must be non-negative", qk_rope_dim);
    if (q_nope == nullptr || q_cur == nullptr || (qk_rope_dim > 0 && q_pe == nullptr))
        fatal("mla_absorb_q: q_nope, q_cur and q_pe (when qk_rope_dim > 0) are required");
    check_mla_weight_bank(wk_b, "mla_absorb_q");
    if (n_tokens > int64_t(UINT32_MAX) / wk_b.n_matrices)
        fatal("mla_absorb_q: token * head count exceeds the grid limit");
    const int64_t out_stride = wk_b.n_out + qk_rope_dim;
    launch_mla_project</*kGate=*/false, /*kCopyPe=*/true>(wk_b, q_nope, nullptr, q_pe, q_cur, n_tokens, out_stride,
                                                          qk_rope_dim, ws, ws_bytes, out_scale, stream);
    gpu::check_last_error("mla_absorb_q");
}

void mla_expand_v(const BankView& wv_b, const float* attn_latent, const float* gate, float* attn, int64_t n_tokens,
                  cudaStream_t stream, void* ws, size_t ws_bytes, float out_scale) {
    if (n_tokens <= 0)
        return;
    if (attn_latent == nullptr || attn == nullptr)
        fatal("mla_expand_v: attn_latent and attn are required");
    check_mla_weight_bank(wv_b, "mla_expand_v");
    if (n_tokens > int64_t(UINT32_MAX) / wv_b.n_matrices)
        fatal("mla_expand_v: token * head count exceeds the grid limit");
    if (gate != nullptr)
        launch_mla_project</*kGate=*/true, /*kCopyPe=*/false>(wv_b, attn_latent, gate, nullptr, attn, n_tokens,
                                                              wv_b.n_out, 0, ws, ws_bytes, out_scale, stream);
    else
        launch_mla_project</*kGate=*/false, /*kCopyPe=*/false>(wv_b, attn_latent, nullptr, nullptr, attn, n_tokens,
                                                               wv_b.n_out, 0, ws, ws_bytes, out_scale, stream);
    gpu::check_last_error("mla_expand_v");
}

} // namespace am::kernels
