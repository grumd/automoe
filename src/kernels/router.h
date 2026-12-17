#pragma once

// Fused MoE router:
// - router_topk: softmax over experts, top-k selection (ties to lower id), weight renormalization and an optional
//   per-expert scale.
// - router_sigmoid_topk: sigmoid router with an optional load-balancing bias (applied in score space or logit
//   space), top-k selection by key, normalization of the selected sigmoid scores and a routed output scale
//   (Mistral 5 / NemoChonk).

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
// - expert_scale, when non-null, is [n_expert] fp32 on the device: after renormalization each weight is multiplied by
//   its expert's scale, weights[t, j] *= expert_scale[ids[t, j]] (a per-expert output scale folded into the routing
//   weight). nullptr leaves the weights as renormalized.
void router_topk(const float* logits, int32_t* ids, float* weights, int64_t n_tokens, int n_expert, int top_k,
                 int64_t logits_stride, cudaStream_t stream, const float* expert_scale = nullptr);

// Where the router load-balancing bias enters the top-k key for router_sigmoid_topk.
enum class RouterBiasSpace : uint8_t { Logit, Score };

// Sigmoid routing with normalized top-k scores and a routed output scale:
//   score[e] = sigmoid(logit[e])
//   key[e]   = bias ? (bias_space == Score ? score[e] + bias[e] : logit[e] + bias[e]) : score[e]
// Selects top_k experts by key descending (ties lower id). Output weights are score[selected] divided by their sum
// (no clamp) then multiplied by routed_scale. bias is [n_expert] fp32 on device and may be nullptr.
void router_sigmoid_topk(const float* logits, const float* bias, int32_t* ids, float* weights, int64_t n_tokens,
                         int n_expert, int top_k, int64_t logits_stride, RouterBiasSpace bias_space,
                         float routed_scale, cudaStream_t stream);

} // namespace am::kernels
