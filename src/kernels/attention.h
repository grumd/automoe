#pragma once

// Generic paged attention: causal self-attention over one KvPool layer cache, with an optional sliding window, for
// every head dim 64/128/256/512 and every GQA ratio.
// - kv_write stores fp32 K/V into token cells, in the cache's KvType (the shared row encoder, kv_encode.cuh).
// - attend is a port of ggml's tensor-core flash attention (fattn-mma-f16): a block holds a tile of Q columns (tokens
//   x the Q heads of one KV head) and walks 64-cell KV tiles, each one page or a page's 64-aligned part, looked up
//   through the page table; online softmax with fp32 KQ and an f16 VKQ accumulator, as ggml. Small steps also split
//   the context over blocks and merge the partial results by their log-sum-exp (ggml's stream-K fix-up, as a
//   separate combine kernel).

#include "base/result.h"
#include "gguf/quant.h"
#include "kernels/kernels.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// One layer cache of a KvPool. Cell c of sequence s is in page page_table[s * page_table_stride + c / page_tokens]
// at row c % page_tokens; a row holds n_kv_heads rows of kv_row_bytes(type, head_dim) bytes. K and V share the
// page stride.
struct PagedKv {
    void* k = nullptr;
    void* v = nullptr;
    int64_t page_stride_bytes = 0;
    const int32_t* page_table = nullptr;
    int64_t page_table_stride = 0;
    int64_t page_tokens = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    KvType type = KvType::F16;
};

// Once per device at startup, with the device current, by a family that calls attend (from its loader, as arch_init):
// launch attributes and occupancy of the attention kernels. Not part of kernels::init, so models without dense
// attention never load these kernels.
Status attention_init();

// Writes fp32 K and V [n_tokens, n_kv_heads, head_dim] into each token's cell (seq_ids[t], cells[t]) in kv.type.
// seq_ids == nullptr puts every token in sequence 0; a token with cells[t] < 0 is skipped.
void kv_write(const float* k, const float* v, const int32_t* cells, const int32_t* seq_ids, const PagedKv& kv,
              int64_t n_tokens, cudaStream_t stream);

// Causal attention: token t (sequence seq_ids[t], nullptr = all 0) reads the cells c <= cells[t] of its sequence with
// window == 0 || cells[t] - c < window, every one of them already written. out[t, h] = softmax(scale * q[t, h] . K)
// V over those cells, with Q head h reading KV head h / (n_q_heads / kv.n_kv_heads).
// - q: fp32, 8-byte aligned, token t's heads at q + t * q_token_stride, each head_dim apart (q_token_stride even and
//   >= n_q_heads * head_dim).
// - out: contiguous fp32 [n_tokens, n_q_heads, head_dim]. A token with cells[t] < 0 gets zeros.
// - max_context sizes the context split (blocks per KV span) and so the workspace: results are correct for any cells,
//   and fastest when it bounds cells[t] + 1. The grid and the workspace depend only on n_tokens, n_q_heads, the head
//   dim, the GQA ratio and min(max_context, window), so a step can be captured in a CUDA graph and replayed with other
//   cells, sequences and page tables.
// - ws: attend_workspace_bytes(...) bytes, 256-byte aligned (none when it returns 0).
// - Tokens of one sequence may be anywhere in the step; a Q tile whose tokens span sequences walks each one's cells.
// - F16 or Q8_0 KV; head_dim 64, 128, 256 or 512; n_q_heads a multiple of n_kv_heads; page_tokens a multiple of 64;
//   Ampere+.
size_t attend_workspace_bytes(int64_t n_tokens, int n_q_heads, const PagedKv& kv, int64_t max_context, int window);
void attend(const float* q, int64_t q_token_stride, const PagedKv& kv, const int32_t* cells, const int32_t* seq_ids,
            float* out, int64_t n_tokens, int n_q_heads, int64_t max_context, int window, float scale, Workspace ws,
            cudaStream_t stream);

} // namespace am::kernels
