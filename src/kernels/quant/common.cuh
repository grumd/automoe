#pragma once

// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// files ggml/src/ggml-cuda/common.cuh and ggml/src/ggml-common.h. MIT license, Copyright (c) 2023-2026 The ggml
// authors. Copied once and owned here: trimmed to NVIDIA SM 7.5+ and the quant types of quant_types.h.

#include "gguf/quant.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

#define CC_TURING 750 // int8 tensor cores (mma)
#define CC_AMPERE 800
#define CC_ORIN 870
#define CC_BLACKWELL 1200
#define CC_GB10 1210

#define CC_RUBIN 1300

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= CC_AMPERE
#define CP_ASYNC_AVAILABLE
#endif

#define STRINGIZE_IMPL(...) #__VA_ARGS__
#define STRINGIZE(...) STRINGIZE_IMPL(__VA_ARGS__)

// Rows of activations are quantized and padded to a multiple of this, so tile loads never read past a row.
#define MATRIX_ROW_PADDING 512

#define AM_PAD(x, n) (((x) + (n) - 1) / (n) * (n))

namespace am::kernels {

// The newest architecture in this build that a device of compute capability `cc` (major * 100 + minor * 10) runs.
// Host code must make the same per-architecture choices as the device code compiled for that architecture.
#ifdef __CUDA_ARCH_LIST__
constexpr int highest_compiled_arch_impl(int /*arch*/, int cur) {
    return cur == 0 ? -1 : cur;
}
template <class... Archs>
constexpr int highest_compiled_arch_impl(int arch, int cur, int first, Archs... rest) {
    return first <= arch && first > cur ? highest_compiled_arch_impl(arch, first, rest...)
                                        : highest_compiled_arch_impl(arch, cur, rest...);
}
constexpr int highest_compiled_arch(int arch) {
    return highest_compiled_arch_impl(arch, 0, __CUDA_ARCH_LIST__);
}
#else
constexpr int highest_compiled_arch(int arch) {
    return arch;
}
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Blocks (GGUF layout)

#define QK_K 256
#define K_SCALE_SIZE 12

#define QK8_0 32
#define QR8_0 1
#define QI8_0 (QK8_0 / (4 * QR8_0))
#define QK4_0 32
#define QR4_0 2
#define QI4_0 (QK4_0 / (4 * QR4_0))
#define QK8_1 32
#define QR8_1 1
#define QI8_1 (QK8_1 / (4 * QR8_1))
#define QR4_K 2
#define QI4_K (QK_K / (4 * QR4_K))
#define QR5_K 2
#define QI5_K (QK_K / (4 * QR5_K))
#define QR6_K 2
#define QI6_K (QK_K / (4 * QR6_K))
#define QK4_NL 32
#define QR4_NL 2
#define QR4_XS 2
#define QI4_XS (QK_K / (4 * QR4_XS))
#define QK5_0 32
#define QR5_0 2
#define QK5_1 32
#define QR5_1 2

struct block_q8_0 {
    half d;
    int8_t qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == sizeof(half) + QK8_0);

// Matmul only: 4-bit values biased by 8, low nibble first (ggml's block_q4_0).
struct block_q4_0 {
    half d;
    uint8_t qs[QK4_0 / 2];
};
static_assert(sizeof(block_q4_0) == sizeof(half) + QK4_0 / 2);

// Gathered only (token embeddings): 4-bit indices into kvalues_iq4nl.
struct block_iq4_nl {
    half d;
    uint8_t qs[QK4_NL / 2];
};
static_assert(sizeof(block_iq4_nl) == sizeof(half) + QK4_NL / 2);

// Matmul and routed banks: 4-bit indices into kvalues_iq4nl, one 6-bit scale (biased by 32) per 32 values. The low
// four scale bits of sub-block j are the nibble of scales_l[j / 2], the high two bits 2*j and 2*j + 1 of scales_h.
struct block_iq4_xs {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[QK_K / 64];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_iq4_xs) == sizeof(half) + sizeof(uint16_t) + QK_K / 64 + QK_K / 2);

// Gathered only (PLE table): 5-bit quants, the fifth bit in qh.
struct block_q5_0 {
    half d;
    uint8_t qh[4];
    uint8_t qs[QK5_0 / 2];
};
static_assert(sizeof(block_q5_0) == sizeof(half) + sizeof(uint32_t) + QK5_0 / 2);

struct block_q5_1 {
    half2 dm;
    uint8_t qh[4];
    uint8_t qs[QK5_1 / 2];
};
static_assert(sizeof(block_q5_1) == 2 * sizeof(half) + sizeof(uint32_t) + QK5_1 / 2);

static __device__ const int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                    1,    13,   25,  38,  53,  69,  89,  113};

// Activations: d and d * sum(qs).
struct block_q8_1 {
    half2 ds;
    int8_t qs[QK8_1];
};
static_assert(sizeof(block_q8_1) == 2 * sizeof(half) + QK8_1);

struct block_q4_K {
    half2 dm; // super-block scale for the quantized scales and mins
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 2 * sizeof(half) + K_SCALE_SIZE + QK_K / 2);

struct block_q5_K {
    half2 dm;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 2 * sizeof(half) + K_SCALE_SIZE + QK_K / 2 + QK_K / 8);

struct block_q6_K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    half d;
};
static_assert(sizeof(block_q6_K) == sizeof(half) + QK_K / 16 + 3 * QK_K / 4);

// ---------------------------------------------------------------------------------------------------------------------
// Warp helpers

static __device__ __forceinline__ void ggml_cuda_syncwarp() {
    __syncwarp();
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_xor(T value, int lane_mask, int width = WARP_SIZE) {
    return __shfl_xor_sync(0xffffffff, value, lane_mask, width);
}

static __device__ __forceinline__ uint32_t ggml_cuda_ballot(int predicate) {
    return __ballot_sync(0xffffffff, predicate);
}

static __device__ __forceinline__ int ggml_cuda_popc(uint32_t x) {
    return __popc(x);
}

[[noreturn]] static __device__ void no_device_code(const char* file_name, const int line, const char* function_name,
                                                   const int arch, const char* arch_list) {
    printf("%s:%d: ERROR: CUDA kernel %s has no device code compatible with CUDA arch %d. Compiled for: %s\n",
           file_name, line, function_name, arch, arch_list);
    __trap();
}

#ifdef __CUDA_ARCH__
#define NO_DEVICE_CODE no_device_code(__FILE__, __LINE__, __FUNCTION__, __CUDA_ARCH__, STRINGIZE(__CUDA_ARCH_LIST__))
#else
#define NO_DEVICE_CODE
#endif

// If only_lane0_is_used, only lane 0 is guaranteed to hold the result.
template <int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ int warp_reduce_sum(int x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= CC_AMPERE
    return __reduce_add_sync(0xffffffff, x);
#else
#pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1)
        x += ggml_cuda_shfl_xor(x, offset, width);
    return x;
#endif
}

template <int width = WARP_SIZE, bool only_lane0_is_used = false>
static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1)
        x += ggml_cuda_shfl_xor(x, offset, width);
    return x;
}

template <typename T, int width = WARP_SIZE>
static __device__ __forceinline__ T warp_prefix_inclusive_sum(T x) {
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const T t = __shfl_up_sync(0xffffffff, x, offset, width);
        if (lane_id >= offset)
            x += t;
    }
    return x;
}

template <int width = WARP_SIZE>
static __device__ __forceinline__ float warp_reduce_max(float x) {
#pragma unroll
    for (int offset = width / 2; offset > 0; offset >>= 1)
        x = fmaxf(x, ggml_cuda_shfl_xor(x, offset, width));
    return x;
}

static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b, int c) {
    return __dp4a(a, b, c);
}

// ---------------------------------------------------------------------------------------------------------------------
// Fast integer division by a run-time constant: see https://gmplib.org/~tege/divcnst-pldi94.pdf figure 4.1.
// <mp, L, divisor> in <x, y, z>, n/d = (mulhi(n, mp) + n) >> L.

static inline uint3 init_fastdiv_values(uint64_t d_64) {
    const uint32_t d = uint32_t(d_64);
    uint32_t L = 0;
    while (L < 32 && (uint32_t{1} << L) < d)
        L++;
    const uint32_t mp = uint32_t((uint64_t{1} << 32) * ((uint64_t{1} << L) - d) / d + 1);
    return make_uint3(mp, L, d);
}

static __device__ __forceinline__ uint32_t fastdiv(uint32_t n, const uint3 fastdiv_values) {
    const uint32_t hi = __umulhi(n, fastdiv_values.x);
    return (hi + n) >> fastdiv_values.y;
}

static __device__ __forceinline__ uint32_t fastmodulo(uint32_t n, const uint3 fastdiv_values) {
    return n - fastdiv(n, fastdiv_values) * fastdiv_values.z;
}

// <n / divisor, n % divisor>
static __device__ __forceinline__ uint2 fast_div_modulo(uint32_t n, const uint3 fastdiv_values) {
    const uint32_t div_val = fastdiv(n, fastdiv_values);
    return make_uint2(div_val, n - div_val * fastdiv_values.z);
}

} // namespace am::kernels
