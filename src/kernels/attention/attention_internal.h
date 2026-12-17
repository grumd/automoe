#pragma once

// Between attention.cu (dispatch, kv_write, combine) and the kernel variants compiled in decode.cu and prefill.cu.

#include "gguf/quant.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>
#include <span>
#include <vector_types.h>

namespace am::kernels::attn {

// One kernel's launch parameters (passed by value).
struct Params {
    const float* q = nullptr;
    int64_t q_token_stride = 0; // floats
    const char* k = nullptr;
    const char* v = nullptr;
    int64_t page_stride_bytes = 0;
    int64_t cell_stride_bytes = 0; // n_kv_heads head rows
    int64_t head_stride_bytes = 0; // one head row
    const int32_t* page_table = nullptr;
    int64_t page_table_stride = 0;
    int page_tokens = 0;
    const int32_t* cells = nullptr;
    const int32_t* seq_ids = nullptr;
    float* out = nullptr;   // splits == 1: normalized [n_tokens, n_q_heads, D]
    float* part = nullptr;  // splits > 1: unnormalized [n_tokens * n_q_heads][splits][D]
    float2* meta = nullptr; // splits > 1: (max, rowsum) [n_tokens * n_q_heads][splits]
    int n_tokens = 0;
    int n_q_heads = 0;
    int gqa = 0;
    int window = 0;
    int splits = 1;
    float scale = 1.0f;
};

// A compiled (head dim, tokens per tile, Q heads per tile) kernel.
struct Variant {
    int D = 0, ncols1 = 0, ncols2 = 0;
    KvType type = KvType::F16;
    const void* fn = nullptr;
    int nthreads = 0;
    size_t smem = 0;
    int nbatch_fa = 0;
    void (*launch)(dim3 grid, const Params& p, cudaStream_t stream) = nullptr;
};

// Tiles of up to 16 Q columns (decode, verify, short steps) and of 32 or 64 (prefill).
std::span<const Variant> decode_variants();
std::span<const Variant> prefill_variants();

} // namespace am::kernels::attn
