#pragma once

// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/mma.cuh. MIT license, Copyright (c) 2023-2026 The ggml authors.
// Trimmed to the int8 tiles of the Turing+ MMQ path, the bf16 tiles of the Ampere+ float matmuls, and the f16 tiles of
// the Ampere+ QSA prompt attention, vision attention and the generic paged attention (attention/attend_mma.cuh). The loaders index the lane by threadIdx.x, so their blocks
// are (32, warps).
//
// Primitives for the tensor core PTX instructions, used like nvcuda::wmma but with a well-defined memory layout
// (https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-multiply-accumulate-operation-using-mma-instruction).
// A is row-major M x K, B is column-major K x N, C is column-major M x N. All three are stored as a row-major tile of
// I rows and J columns, J counted in physical 32 bit elements. get_i and get_j give the indices of a thread's lth
// element; every tile has ne 32 bit elements per thread. Pointers for load_ldmatrix must point to shared memory and
// be 16 byte aligned.

#include "kernels/quant/common.cuh"

#include <type_traits>

namespace am::kernels::mma {

template <int I_, int J_, typename T>
struct tile {
    static constexpr int I = I_;
    static constexpr int J = J_;
    static constexpr int ne = I * J / 32;
    T x[ne] = {};

    static __device__ __forceinline__ int get_i(const int l) {
        if constexpr (std::is_same_v<T, __half2> && I == 16 && J == 8) {
            // An f16 tile pairs two adjacent columns, so it has its own fragment layout (ggml's half2 tile).
            return ((l % 2) * 8) + (threadIdx.x / 4);
        } else if constexpr (std::is_same_v<T, __half2> && I == 16 && J == 4) {
            return (l * 8) + (threadIdx.x / 4);
        } else if constexpr (I == 8 && (J == 4 || J == 8)) {
            return threadIdx.x / 4;
        } else if constexpr (I == 16 && J == 8) {
            return ((l / 2) * 8) + (threadIdx.x / 4);
        } else if constexpr (I == 16 && J == 16) {
            return (((l / 2) % 2) * 8) + (threadIdx.x / 4);
        } else {
            static_assert(I == -1, "unsupported tile shape");
            return -1;
        }
    }

    static __device__ __forceinline__ int get_j(const int l) {
        if constexpr (std::is_same_v<T, __half2> && I == 16 && J == 8) {
            return ((l / 2) * 4) + (threadIdx.x % 4);
        } else if constexpr (std::is_same_v<T, __half2> && I == 16 && J == 4) {
            return threadIdx.x % 4;
        } else if constexpr (I == 8 && J == 4) {
            return threadIdx.x % 4;
        } else if constexpr (I == 8 && J == 8) {
            return (l * 4) + (threadIdx.x % 4);
        } else if constexpr (I == 16 && J == 8) {
            return ((threadIdx.x % 4) * 2) + (l % 2);
        } else if constexpr (I == 16 && J == 16) {
            return ((l / 4) * 8) + ((threadIdx.x % 4) * 2) + (l % 2);
        } else {
            static_assert(I == -1, "unsupported tile shape");
            return -1;
        }
    }
};

template <int I, int J, typename T>
static __device__ __forceinline__ void load_generic(tile<I, J, T>& t, const T* __restrict__ xs0, const int stride) {
#pragma unroll
    for (int l = 0; l < t.ne; ++l)
        t.x[l] = xs0[t.get_i(l) * stride + t.get_j(l)];
}

template <typename T>
static __device__ __forceinline__ void load_ldmatrix(tile<8, 8, T>& t, const T* __restrict__ xs0, const int stride) {
    int* xi = (int*)t.x;
    const int* xs = (const int*)xs0 + (threadIdx.x % t.I) * stride + ((threadIdx.x / t.I) * (t.J / 2)) % t.J;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];" : "=r"(xi[0]), "=r"(xi[1]) : "l"(xs));
}

template <typename T>
static __device__ __forceinline__ void load_ldmatrix(tile<16, 4, T>& t, const T* __restrict__ xs0, const int stride) {
    int* xi = (int*)t.x;
    const int* xs = (const int*)xs0 + (threadIdx.x % t.I) * stride;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];" : "=r"(xi[0]), "=r"(xi[1]) : "l"(xs));
}

template <typename T>
static __device__ __forceinline__ void load_ldmatrix(tile<16, 8, T>& t, const T* __restrict__ xs0, const int stride) {
    int* xi = (int*)t.x;
    const int* xs = (const int*)xs0 + (threadIdx.x % t.I) * stride + (threadIdx.x / t.I) * (t.J / 2);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(xi[0]), "=r"(xi[1]), "=r"(xi[2]), "=r"(xi[3])
                 : "l"(xs));
}

static __device__ __forceinline__ void mma(tile<16, 8, int>& D, const tile<16, 4, int>& A, const tile<8, 4, int>& B) {
#if __CUDA_ARCH__ >= CC_AMPERE
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(D.x[0]), "+r"(D.x[1]), "+r"(D.x[2]), "+r"(D.x[3])
        : "r"(A.x[0]), "r"(A.x[1]), "r"(B.x[0]));
#else
    // Turing has no m16n8k16, use 2x m8n8k16.
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(D.x[0]), "+r"(D.x[1])
        : "r"(A.x[0]), "r"(B.x[0]));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(D.x[2]), "+r"(D.x[3])
        : "r"(A.x[1]), "r"(B.x[0]));
#endif
}

static __device__ __forceinline__ void mma(tile<16, 8, int>& D, const tile<16, 8, int>& A, const tile<8, 8, int>& B) {
#if __CUDA_ARCH__ >= CC_AMPERE
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, "
        "%3};"
        : "+r"(D.x[0]), "+r"(D.x[1]), "+r"(D.x[2]), "+r"(D.x[3])
        : "r"(A.x[0]), "r"(A.x[1]), "r"(A.x[2]), "r"(A.x[3]), "r"(B.x[0]), "r"(B.x[1]));
#else
    // Turing has no m16n8k32, use 4x m8n8k16.
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(D.x[0]), "+r"(D.x[1])
        : "r"(A.x[0]), "r"(B.x[0]));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(D.x[2]), "+r"(D.x[3])
        : "r"(A.x[1]), "r"(B.x[0]));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(D.x[0]), "+r"(D.x[1])
        : "r"(A.x[2]), "r"(B.x[1]));
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(D.x[2]), "+r"(D.x[3])
        : "r"(A.x[3]), "r"(B.x[1]));
#endif
}

// Loads a 16x16 f16 A tile from a row-major matrix stored as [rows][stride] half2, transposed: the result is
// M^T, i.e. A(m, k) = M(k, m). The four 8x8 sub-tiles come back in the A fragment order (m, m+8) x (k, k+8).
// Like the other loaders it takes threadIdx.x as the lane, so the block is (32, warps).
template <typename T>
static __device__ __forceinline__ void load_ldmatrix_trans(tile<16, 8, T>& t, const T* __restrict__ xs0,
                                                           const int stride) {
    int* xi = (int*)t.x;
    const int* xs = (const int*)xs0 + (threadIdx.x % t.I) * stride + (threadIdx.x / t.I) * (t.J / 2);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(xi[0]), "=r"(xi[2]), "=r"(xi[1]), "=r"(xi[3])
                 : "l"(xs));
}

// bf16 inputs with fp32 accumulation (Ampere+).
static __device__ __forceinline__ void mma(tile<16, 8, float>& D, const tile<16, 8, nv_bfloat162>& A,
                                           const tile<8, 8, nv_bfloat162>& B) {
#if __CUDA_ARCH__ >= CC_AMPERE
    const int* Axi = (const int*)A.x;
    const int* Bxi = (const int*)B.x;
    int* Dxi = (int*)D.x;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, "
        "%2, "
        "%3};"
        : "+r"(Dxi[0]), "+r"(Dxi[1]), "+r"(Dxi[2]), "+r"(Dxi[3])
        : "r"(Axi[0]), "r"(Axi[1]), "r"(Axi[2]), "r"(Axi[3]), "r"(Bxi[0]), "r"(Bxi[1]));
#else
    (void)D, (void)A, (void)B;
    NO_DEVICE_CODE;
#endif
}

// f16 inputs with fp32 accumulation, 16x16 C (Ampere+). D is column-major, so its first four elements are
// C columns 0-7 and the last four columns 8-15.
static __device__ __forceinline__ void mma(tile<16, 16, float>& D, const tile<16, 8, __half2>& A,
                                           const tile<16, 8, __half2>& B) {
#if __CUDA_ARCH__ >= CC_AMPERE
    const int* Axi = (const int*)A.x;
    const int* Bxi = (const int*)B.x;
    int* Dxi = (int*)D.x;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, "
        "%2, %3};"
        : "+r"(Dxi[0]), "+r"(Dxi[1]), "+r"(Dxi[2]), "+r"(Dxi[3])
        : "r"(Axi[0]), "r"(Axi[1]), "r"(Axi[2]), "r"(Axi[3]), "r"(Bxi[0]), "r"(Bxi[2]));
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, "
        "%2, %3};"
        : "+r"(Dxi[4]), "+r"(Dxi[5]), "+r"(Dxi[6]), "+r"(Dxi[7])
        : "r"(Axi[0]), "r"(Axi[1]), "r"(Axi[2]), "r"(Axi[3]), "r"(Bxi[1]), "r"(Bxi[3]));
#else
    (void)D, (void)A, (void)B;
    NO_DEVICE_CODE;
#endif
}

// f16 inputs with f16 accumulation, 16x16 C (Ampere+): the vision attention's half2 VKQ accumulator and the vision
// patch conv's f16-accumulate GEMM (one HMMA per 16-wide K step, two per 32-wide tile).
static __device__ __forceinline__ void mma(tile<16, 8, __half2>& D, const tile<16, 8, __half2>& A,
                                           const tile<16, 8, __half2>& B) {
#if __CUDA_ARCH__ >= CC_AMPERE
    const int* Axi = (const int*)A.x;
    const int* Bxi = (const int*)B.x;
    int* Dxi = (int*)D.x;
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(Dxi[0]), "+r"(Dxi[1])
        : "r"(Axi[0]), "r"(Axi[1]), "r"(Axi[2]), "r"(Axi[3]), "r"(Bxi[0]), "r"(Bxi[2]));
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(Dxi[2]), "+r"(Dxi[3])
        : "r"(Axi[0]), "r"(Axi[1]), "r"(Axi[2]), "r"(Axi[3]), "r"(Bxi[1]), "r"(Bxi[3]));
#else
    (void)D, (void)A, (void)B;
    NO_DEVICE_CODE;
#endif
}

// f16 inputs with fp32 accumulation (Turing+).
static __device__ __forceinline__ void mma(tile<16, 8, float>& D, const tile<16, 8, __half2>& A,
                                           const tile<8, 8, __half2>& B) {
#if __CUDA_ARCH__ >= CC_AMPERE
    const int* Axi = (const int*)A.x;
    const int* Bxi = (const int*)B.x;
    int* Dxi = (int*)D.x;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, "
        "%2, %3};"
        : "+r"(Dxi[0]), "+r"(Dxi[1]), "+r"(Dxi[2]), "+r"(Dxi[3])
        : "r"(Axi[0]), "r"(Axi[1]), "r"(Axi[2]), "r"(Axi[3]), "r"(Bxi[0]), "r"(Bxi[1]));
#elif __CUDA_ARCH__ >= CC_TURING
    const int* Axi = (const int*)A.x;
    const int* Bxi = (const int*)B.x;
    int* Dxi = (int*)D.x;
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(Dxi[0]), "+r"(Dxi[1]), "+r"(Dxi[2]), "+r"(Dxi[3])
        : "r"(Axi[0]), "r"(Axi[1]), "r"(Bxi[0]));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(Dxi[0]), "+r"(Dxi[1]), "+r"(Dxi[2]), "+r"(Dxi[3])
        : "r"(Axi[2]), "r"(Axi[3]), "r"(Bxi[1]));
#else
    (void)D, (void)A, (void)B;
    NO_DEVICE_CODE;
#endif
}

// Blackwell (sm_120a/sm_120f) block-scaled NVFP4 MMA: m16n8k64 with UE4M3 scales (4 sub-blocks of 16 per 64-element K tile).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= CC_BLACKWELL && __CUDA_ARCH__ < CC_RUBIN &&                             \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && CUDART_VERSION >= 12080
#define AM_BLACKWELL_FP4_MMA 1
#else
#define AM_BLACKWELL_FP4_MMA 0
#endif

static __device__ __forceinline__ void mma_nvfp4(tile<16, 8, float>& D, const tile<16, 8, int>& A,
                                                 const tile<8, 8, int>& B, uint32_t a_scale, uint32_t b_scale) {
#if AM_BLACKWELL_FP4_MMA
    const int* Axi = (const int*)A.x;
    const int* Bxi = (const int*)B.x;
    float* Dxi = (float*)D.x;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                 "%10, {0, 0}, %11, {0, 0};"
                 : "+f"(Dxi[0]), "+f"(Dxi[1]), "+f"(Dxi[2]), "+f"(Dxi[3])
                 : "r"(Axi[0]), "r"(Axi[1]), "r"(Axi[2]), "r"(Axi[3]), "r"(Bxi[0]), "r"(Bxi[1]), "r"(a_scale),
                   "r"(b_scale));
#else
    (void)D, (void)A, (void)B, (void)a_scale, (void)b_scale;
    NO_DEVICE_CODE;
#endif
}

// Blackwell (sm_120a/sm_120f) block-scaled MXFP4 MMA: m16n8k64 with UE8M0 scales (2 blocks of 32 per 64-element K tile).
static __device__ __forceinline__ void mma_mxfp4(tile<16, 8, float>& D, const tile<16, 8, int>& A,
                                                 const tile<8, 8, int>& B, uint32_t a_scale, uint32_t b_scale) {
#if AM_BLACKWELL_FP4_MMA
    const int* Axi = (const int*)A.x;
    const int* Bxi = (const int*)B.x;
    float* Dxi = (float*)D.x;
    asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
                 "%10, {0, 0}, %11, {0, 0};"
                 : "+f"(Dxi[0]), "+f"(Dxi[1]), "+f"(Dxi[2]), "+f"(Dxi[3])
                 : "r"(Axi[0]), "r"(Axi[1]), "r"(Axi[2]), "r"(Axi[3]), "r"(Bxi[0]), "r"(Bxi[1]), "r"(a_scale),
                   "r"(b_scale));
#else
    (void)D, (void)A, (void)B, (void)a_scale, (void)b_scale;
    NO_DEVICE_CODE;
#endif
}

// Packs an fp32 tile into half2 pairs, keeping the f16 C layout: KQ's fp32 accumulator becomes the VKQ B tile.
template <int I, int J>
static __device__ __forceinline__ tile<I, J / 2, __half2> get_half2(const tile<I, J, float>& t) {
    tile<I, J / 2, __half2> ret;
#pragma unroll
    for (int l0 = 0; l0 < t.ne; l0 += 2)
        ret.x[l0 / 2] = make_half2(t.x[l0 + 0], t.x[l0 + 1]);
    return ret;
}

// f16 inputs with f16 accumulation, 16x8 C stored as a 16x4 half2 tile (Ampere+): the paged attention's VKQ
// accumulator when a block has 8 Q columns.
static __device__ __forceinline__ void mma(tile<16, 4, __half2>& D, const tile<16, 8, __half2>& A,
                                           const tile<8, 8, __half2>& B) {
#if __CUDA_ARCH__ >= CC_AMPERE
    const int* Axi = (const int*)A.x;
    const int* Bxi = (const int*)B.x;
    int* Dxi = (int*)D.x;
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
        : "+r"(Dxi[0]), "+r"(Dxi[1])
        : "r"(Axi[0]), "r"(Axi[1]), "r"(Axi[2]), "r"(Axi[3]), "r"(Bxi[0]), "r"(Bxi[1]));
#else
    (void)D, (void)A, (void)B;
    NO_DEVICE_CODE;
#endif
}

// Transposes an 8x8 f16 matrix held as the two halves of a 16x4 half2 C tile into a B tile (movmatrix, SM 7.5+).
static __device__ __forceinline__ __half2 movmatrix(const __half2 x) {
    int ret = 0;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(ret) : "r"(*reinterpret_cast<const int*>(&x)));
    return *reinterpret_cast<__half2*>(&ret);
}

static __device__ __forceinline__ tile<8, 8, __half2> get_transposed(const tile<16, 4, __half2>& t) {
    tile<8, 8, __half2> ret;
    ret.x[0] = movmatrix(t.x[0]);
    ret.x[1] = movmatrix(t.x[1]);
    return ret;
}

// XOR swizzle of a 32-bit element offset in a shared-memory tile with rows of `stride` elements, so that ldmatrix
// rows hit distinct banks without padding: rows a multiple of 128 bytes rotate their 16-byte chunks by i % 8.
template <int stride, typename T>
static __device__ __forceinline__ uint32_t swizzle(const uint32_t offset, const uint32_t i) {
    static_assert(sizeof(T) <= 4, "unsupported type size");
    constexpr int stride_bytes = stride * sizeof(T);
    static_assert(stride_bytes % 16 == 0, "bad stride");
    constexpr uint32_t shift = sizeof(T) == 1 ? 4 : (sizeof(T) == 2 ? 3 : 2);
    if constexpr (stride_bytes % 32 != 0)
        return offset; // equivalent to padding with 16 bytes
    else if constexpr (stride_bytes % 64 != 0)
        return offset ^ (((i / 4) % 2) << shift);
    else if constexpr (stride_bytes % 128 != 0)
        return offset ^ (((i / 2) % 4) << shift);
    else
        return offset ^ ((i % 8) << shift);
}

// ldmatrix of an 8x8 or 16x8 tile at element `offset` of a tile with `stride`-element rows (swizzled if the stride
// asks for it; an unswizzled stride is padded instead).
template <int stride, int I, int J, typename T>
static __device__ __forceinline__ void load_ldmatrix_swizzled(tile<I, J, T>& t, const T* __restrict__ xs0,
                                                              const int offset) {
    static_assert(I == 8 || I == 16, "bad tile width");
    static_assert(J == 8, "bad tile height");
    const int i = threadIdx.x % t.I;
    const int j = ((threadIdx.x / t.I) * (t.J / 2)) % t.J;
    const int offset_ij = int(swizzle<stride, T>(uint32_t(offset + i * stride + j), uint32_t(i)));
    int* xi = (int*)t.x;
    if constexpr (I == 16) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(xi[0]), "=r"(xi[1]), "=r"(xi[2]), "=r"(xi[3])
                     : "l"(xs0 + offset_ij));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];" : "=r"(xi[0]), "=r"(xi[1]) : "l"(xs0 + offset_ij));
    }
}

// The transposed ldmatrix of the same tiles: V is stored [key][dim] and enters the VKQ mma as A (dim x key).
template <int stride, int I, typename T>
static __device__ __forceinline__ void load_ldmatrix_trans_swizzled(tile<I, 8, T>& t, const T* __restrict__ xs0,
                                                                    const int offset) {
    static_assert(I == 8 || I == 16, "bad tile width");
    const int i = threadIdx.x % 16;
    const int j = I == 16 ? (threadIdx.x / 16) * (t.J / 2) : 0;
    const int offset_ij = int(swizzle<stride, T>(uint32_t(offset + i * stride + j), uint32_t(i)));
    int* xi = (int*)t.x;
    if constexpr (I == 16) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.b16 {%0, %1, %2, %3}, [%4];"
                     : "=r"(xi[0]), "=r"(xi[2]), "=r"(xi[1]), "=r"(xi[3])
                     : "l"(xs0 + offset_ij));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.b16 {%0, %1}, [%2];"
                     : "=r"(xi[0]), "=r"(xi[1])
                     : "l"(xs0 + offset_ij));
    }
}

} // namespace am::kernels::mma
