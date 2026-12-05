#pragma once

// Fused MoE router: softmax over experts, top-k selection (ties to lower id), and weight renormalization.

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// Minimum denominator when renormalizing top-k router weights (2^-14, smallest normal fp16, matching llama.cpp).
inline constexpr float kRouterNormClamp = 6.103515625e-5f;

// Softmax over n_expert logits per token, select top_k (ties to lower id), and divide by max(sum, kRouterNormClamp).
// - logits: [n_tokens, n_expert] with row stride logits_stride >= n_expert (0 means contiguous = n_expert).
//   Passing logits_stride = 257 reads the first 256 logits of a merged [T, 257] router+shared-gate output.
// - ids: [n_tokens, top_k] int32, contiguous.
// - weights: [n_tokens, top_k] fp32, contiguous.
// - Requires 1 <= top_k <= n_expert <= 512.
void router_topk(const float* logits, int32_t* ids, float* weights, int64_t n_tokens, int n_expert, int top_k,
                 int64_t logits_stride, cudaStream_t stream);

} // namespace am::kernels
