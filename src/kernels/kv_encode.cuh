#pragma once

// The KV row encoder: one token's fp32 K and V [n_kv_heads, head_dim] into a cell of the paged cache, in the cache's
// KvType (gguf/quant.h). Shared by every writer of a KV cache (kv_write, qsa_append_kv), so a cache written by one
// is read the same by every reader.
// - F16: each value rounded to nearest (__float2half).
// - Q8_0: each 32-value group of a row is one warp: d = f16(min(amax / 127, 65504)), q = clamp(rint(v / d), +-127),
//   q = 0 when d == 0. A row is [int8 qs[head_dim] | half d[head_dim / 32] | pad to 16 bytes].
// A block encodes one token; blockDim.x is a multiple of the warp size. `*_mirror` is a second destination with the
// same layout (the KV RAM tier's VRAM block), nullptr for none.

#include "gguf/quant.h"

#include <cstdint>
#include <cuda_fp16.h>

namespace am::kernels::kv_encode {

__device__ __forceinline__ float warp_max_abs(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

// F16: kv_elems = n_kv_heads * head_dim values of K and of V, strided over the block.
__device__ __forceinline__ void token_f16(const float* __restrict__ k_src, const float* __restrict__ v_src,
                                          __half* k_dst, __half* v_dst, __half* k_mirror, __half* v_mirror,
                                          int64_t kv_elems) {
    for (int64_t i = int64_t(threadIdx.x); i < kv_elems; i += int64_t(blockDim.x)) {
        const __half kh = __float2half(k_src[i]);
        const __half vh = __float2half(v_src[i]);
        if (k_dst != nullptr) {
            k_dst[i] = kh;
            v_dst[i] = vh;
        }
        if (k_mirror != nullptr) {
            k_mirror[i] = kh;
            v_mirror[i] = vh;
        }
    }
}

// One warp's 32-value group: the lane's quant and the group's scale.
struct Q8Group {
    int8_t q;
    __half d;
};

__device__ __forceinline__ Q8Group q8_0_group(float v) {
    constexpr float kHalfMax = 65504.0f;
    const float amax = warp_max_abs(fabsf(v));
    const __half dh = __float2half(fminf(amax / 127.0f, kHalfMax));
    const float df = __half2float(dh);
    const float inv = df != 0.0f ? (1.0f / df) : 0.0f;
    return {int8_t(max(-127, min(127, __float2int_rn(v * inv)))), dh};
}

// Group gh of a Q8_0 row: lane's quant, and the scale from lane 0.
__device__ __forceinline__ void store_q8_0(uint8_t* row, int64_t head_dim, int64_t gh, int lane, Q8Group g) {
    reinterpret_cast<int8_t*>(row)[gh * kKvQ8GroupSize + lane] = g.q;
    if (lane == 0)
        reinterpret_cast<__half*>(row + head_dim)[gh] = g.d;
}

// Q8_0: tok_dst points at the token's first head row, rows row_bytes apart (kv_row_bytes(KvType::Q8_0, head_dim)).
__device__ __forceinline__ void token_q8_0(const float* __restrict__ k_src, const float* __restrict__ v_src,
                                           uint8_t* k_tok_dst, uint8_t* v_tok_dst, uint8_t* k_tok_mirror,
                                           uint8_t* v_tok_mirror, int64_t n_kv_heads, int64_t head_dim,
                                           int64_t row_bytes) {
    const int warp = int(threadIdx.x) / 32;
    const int lane = int(threadIdx.x) & 31;
    const int n_warps = int(blockDim.x) / 32;
    const int64_t groups_per_head = head_dim / kKvQ8GroupSize;
    const int64_t total_groups = n_kv_heads * groups_per_head;

    for (int64_t g = int64_t(warp); g < total_groups; g += int64_t(n_warps)) {
        const int64_t h = g / groups_per_head;
        const int64_t gh = g % groups_per_head;

        const Q8Group kq = q8_0_group(k_src[g * kKvQ8GroupSize + lane]);
        if (k_tok_dst != nullptr)
            store_q8_0(k_tok_dst + h * row_bytes, head_dim, gh, lane, kq);
        if (k_tok_mirror != nullptr)
            store_q8_0(k_tok_mirror + h * row_bytes, head_dim, gh, lane, kq);

        const Q8Group vq = q8_0_group(v_src[g * kKvQ8GroupSize + lane]);
        if (v_tok_dst != nullptr)
            store_q8_0(v_tok_dst + h * row_bytes, head_dim, gh, lane, vq);
        if (v_tok_mirror != nullptr)
            store_q8_0(v_tok_mirror + h * row_bytes, head_dim, gh, lane, vq);
    }
}

} // namespace am::kernels::kv_encode
