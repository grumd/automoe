#pragma once

// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/mma.cuh. MIT license, Copyright (c) 2023-2026 The ggml authors.
// Trimmed to the int8 tensor core tiles of the Turing+ MMQ path.
//
// Primitives for the tensor core PTX instructions, used like nvcuda::wmma but with a well-defined memory layout
// (https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-multiply-accumulate-operation-using-mma-instruction).
// A is row-major M x K, B is column-major K x N, C is column-major M x N. All three are stored as a row-major tile of
// I rows and J columns, J counted in physical 32 bit elements. get_i and get_j give the indices of a thread's lth
// element; every tile has ne 32 bit elements per thread. Pointers for load_ldmatrix must point to shared memory and
// be 16 byte aligned.

#include "kernels/quant/common.cuh"

namespace am::kernels::mma {

template <int I_, int J_, typename T>
struct tile {
    static constexpr int I = I_;
    static constexpr int J = J_;
    static constexpr int ne = I * J / 32;
    T x[ne] = {0};

    static __device__ __forceinline__ int get_i(const int l) {
        if constexpr (I == 8 && (J == 4 || J == 8)) {
            return threadIdx.x / 4;
        } else if constexpr (I == 16 && J == 8) {
            return ((l / 2) * 8) + (threadIdx.x / 4);
        } else {
            static_assert(I == -1, "unsupported tile shape");
            return -1;
        }
    }

    static __device__ __forceinline__ int get_j(const int l) {
        if constexpr (I == 8 && J == 4) {
            return threadIdx.x % 4;
        } else if constexpr (I == 8 && J == 8) {
            return (l * 4) + (threadIdx.x % 4);
        } else if constexpr (I == 16 && J == 8) {
            return ((threadIdx.x % 4) * 2) + (l % 2);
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
static __device__ __forceinline__ void load_ldmatrix(tile<16, 4, T>& t, const T* __restrict__ xs0, const int stride) {
#ifdef TURING_MMA_AVAILABLE
    int* xi = (int*)t.x;
    const int* xs = (const int*)xs0 + (threadIdx.x % t.I) * stride;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0, %1}, [%2];" : "=r"(xi[0]), "=r"(xi[1]) : "l"(xs));
#else
    (void)t, (void)xs0, (void)stride;
    NO_DEVICE_CODE;
#endif
}

template <typename T>
static __device__ __forceinline__ void load_ldmatrix(tile<16, 8, T>& t, const T* __restrict__ xs0, const int stride) {
#ifdef TURING_MMA_AVAILABLE
    int* xi = (int*)t.x;
    const int* xs = (const int*)xs0 + (threadIdx.x % t.I) * stride + (threadIdx.x / t.I) * (t.J / 2);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(xi[0]), "=r"(xi[1]), "=r"(xi[2]), "=r"(xi[3])
                 : "l"(xs));
#else
    (void)t, (void)xs0, (void)stride;
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void mma(tile<16, 8, int>& D, const tile<16, 4, int>& A, const tile<8, 4, int>& B) {
#ifdef TURING_MMA_AVAILABLE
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
#else
    (void)D, (void)A, (void)B;
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void mma(tile<16, 8, int>& D, const tile<16, 8, int>& A, const tile<8, 8, int>& B) {
#ifdef TURING_MMA_AVAILABLE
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
#else
    (void)D, (void)A, (void)B;
    NO_DEVICE_CODE;
#endif
}

} // namespace am::kernels::mma
