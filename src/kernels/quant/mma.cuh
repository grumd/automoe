#pragma once

// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/mma.cuh. MIT license, Copyright (c) 2023-2026 The ggml authors.
// Trimmed to the int8 tiles of the Turing+ MMQ path, the bf16 tiles of the Ampere+ float matmuls, and the f16 tiles of
// the Ampere+ QSA prompt attention, vision attention and vision patch conv. The loaders index the lane by
// threadIdx.x, so their blocks are (32, warps).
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

// f16 inputs with f16 accumulation, 16x8 C (Ampere+): one HMMA of the patch conv's CUBLAS_COMPUTE_16F class, which
// rounds the running sum to f16 once per 16-wide K step.
static __device__ __forceinline__ void mma(tile<16, 8, __half2>& D, const tile<16, 8, __half2>& A,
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

// f16 inputs with f16 accumulation, 16x16 C (Ampere+): the attention kernel's half2 VKQ accumulator.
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

// f16 inputs with fp32 accumulation (Ampere+).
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
#else
    (void)D, (void)A, (void)B;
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

} // namespace am::kernels::mma
