// kernels::router_topk: fused softmax, top-k selection, weight renormalization and the optional per-expert scale.
// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/topk-moe.cu (topk_moe_cuda). MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/pdl.cuh"
#include "kernels/quant/common.cuh"
#include "kernels/router.h"

#include <cfloat>
#include <cmath>

namespace am::kernels {

namespace {

constexpr int kRouterRowsPerBlock = 4;
constexpr int kMaxExperts = 512;

template <int experts_per_thread, bool bias_on_logits>
__launch_bounds__(kRouterRowsPerBlock* WARP_SIZE, 1) __global__
    void k_router_sigmoid_topk(const float* __restrict__ logits, const float* __restrict__ bias,
                               int32_t* __restrict__ ids, float* __restrict__ weights, int64_t n_tokens, int n_expert,
                               int top_k, int64_t logits_stride, float routed_scale) {
    pdl_trigger();
    const int64_t row = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= n_tokens)
        return;
    const int lane = int(threadIdx.x);
    logits += row * logits_stride;
    ids += row * top_k;
    weights += row * top_k;

    float key[experts_per_thread];
    float score[experts_per_thread];
    pdl_wait();
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int expert = lane + i * WARP_SIZE;
        if (expert < n_expert) {
            const float l = logits[expert];
            const float s = 1.0f / (1.0f + expf(-l));
            score[i] = s;
            const float b = bias != nullptr ? bias[expert] : 0.0f;
            float k = bias == nullptr ? s : (bias_on_logits ? l + b : s + b);
            if (__isnanf(k))
                k = INFINITY; // reference maps NaN keys to +inf so they sort first
            key[i] = k;
        } else {
            score[i] = 0.0f;
            key[i] = -INFINITY;
        }
    }

    float wt_sum = 0.0f;
    float output_weights[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i)
        output_weights[i] = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float max_key = key[0];
        float max_score = score[0];
        int max_expert = lane;
#pragma unroll
        for (int i = 1; i < experts_per_thread; ++i) {
            const int expert = lane + i * WARP_SIZE;
            if (expert < n_expert && key[i] > max_key) {
                max_key = key[i];
                max_score = score[i];
                max_expert = expert;
            }
        }
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            const float val = ggml_cuda_shfl_xor(max_key, mask, WARP_SIZE);
            const float sc = ggml_cuda_shfl_xor(max_score, mask, WARP_SIZE);
            const int expert = ggml_cuda_shfl_xor(max_expert, mask, WARP_SIZE);
            if (val > max_key || (val == max_key && expert < max_expert)) {
                max_key = val;
                max_score = sc;
                max_expert = expert;
            }
        }
        if ((max_expert & (WARP_SIZE - 1)) == lane) {
            const int slot = max_expert / WARP_SIZE;
            if (slot < experts_per_thread)
                key[slot] = -INFINITY;
            ids[k] = max_expert;
            wt_sum += max_score;
        }
        if ((k & (WARP_SIZE - 1)) == lane)
            output_weights[k / WARP_SIZE] = max_score;
    }

    wt_sum = warp_reduce_sum<WARP_SIZE>(wt_sum);
    const float inv_wt_sum = routed_scale / wt_sum;
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int idx = i * WARP_SIZE + lane;
        if (idx < top_k)
            weights[idx] = output_weights[i] * inv_wt_sum;
    }
}

template <int experts_per_thread, bool has_scale>
__launch_bounds__(kRouterRowsPerBlock* WARP_SIZE, 1) __global__
    void k_router_topk(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                       int64_t n_tokens, int n_expert, int top_k, int64_t logits_stride,
                       const float* __restrict__ expert_scale) {
    pdl_trigger();
    const int64_t row = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= n_tokens)
        return;

    const int lane = int(threadIdx.x);
    logits += row * logits_stride;
    ids += row * top_k;
    weights += row * top_k;

    float wt[experts_per_thread];
    float max_logit = -INFINITY;

    pdl_wait();
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int expert = lane + i * WARP_SIZE;
        const float v = expert < n_expert ? logits[expert] : -INFINITY;
        wt[i] = v;
        if (expert < n_expert)
            max_logit = fmaxf(max_logit, v);
    }

    max_logit = warp_reduce_max<WARP_SIZE>(max_logit);

    float prob_sum = 0.0f;
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int expert = lane + i * WARP_SIZE;
        if (expert < n_expert) {
            const float v = expf(wt[i] - max_logit);
            wt[i] = v;
            prob_sum += v;
        } else {
            wt[i] = -INFINITY;
        }
    }

    prob_sum = warp_reduce_sum<WARP_SIZE>(prob_sum);
    const float inv_prob_sum = 1.0f / prob_sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int expert = lane + i * WARP_SIZE;
        if (expert < n_expert) {
            float v = wt[i] * inv_prob_sum;
            // Sanitize NaN so iterative argmax never selects the same expert twice (as in ggml topk-moe.cu).
            if (__isnanf(v))
                v = -FLT_MAX;
            wt[i] = v;
        }
    }

    float wt_sum = 0.0f;
    float output_weights[experts_per_thread];
    [[maybe_unused]] int output_ids[experts_per_thread];
#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        output_weights[i] = 0.0f;
        if constexpr (has_scale)
            output_ids[i] = 0;
    }

    for (int k = 0; k < top_k; ++k) {
        float max_val = wt[0];
        int max_expert = lane;

#pragma unroll
        for (int i = 1; i < experts_per_thread; ++i) {
            const int expert = lane + i * WARP_SIZE;
            if (expert < n_expert && wt[i] > max_val) {
                max_val = wt[i];
                max_expert = expert;
            }
        }

#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            const float val = ggml_cuda_shfl_xor(max_val, mask, WARP_SIZE);
            const int expert = ggml_cuda_shfl_xor(max_expert, mask, WARP_SIZE);
            if (val > max_val || (val == max_val && expert < max_expert)) {
                max_val = val;
                max_expert = expert;
            }
        }

        if ((max_expert & (WARP_SIZE - 1)) == lane) {
            wt[max_expert / WARP_SIZE] = -INFINITY;
            ids[k] = max_expert;
            wt_sum += max_val;
        }
        if ((k & (WARP_SIZE - 1)) == lane) {
            output_weights[k / WARP_SIZE] = max_val;
            if constexpr (has_scale)
                output_ids[k / WARP_SIZE] = max_expert;
        }
    }

    wt_sum = warp_reduce_sum<WARP_SIZE>(wt_sum);
    wt_sum = fmaxf(wt_sum, kRouterNormClamp);
    const float inv_wt_sum = 1.0f / wt_sum;

#pragma unroll
    for (int i = 0; i < experts_per_thread; ++i) {
        const int idx = i * WARP_SIZE + lane;
        if (idx < top_k) {
            if constexpr (has_scale)
                weights[idx] = output_weights[i] * inv_wt_sum * expert_scale[output_ids[i]];
            else
                weights[idx] = output_weights[i] * inv_wt_sum;
        }
    }
}

template <bool has_scale>
void launch_router(int ept, dim3 grid, dim3 block, cudaStream_t stream, const float* logits, int32_t* ids,
                   float* weights, int64_t n_tokens, int n_expert, int top_k, int64_t stride,
                   const float* expert_scale) {
    if (ept <= 1)
        launch_pdl(k_router_topk<1, has_scale>, grid, block, 0, stream, logits, ids, weights, n_tokens, n_expert, top_k,
                   stride, expert_scale);
    else if (ept <= 2)
        launch_pdl(k_router_topk<2, has_scale>, grid, block, 0, stream, logits, ids, weights, n_tokens, n_expert, top_k,
                   stride, expert_scale);
    else if (ept <= 4)
        launch_pdl(k_router_topk<4, has_scale>, grid, block, 0, stream, logits, ids, weights, n_tokens, n_expert, top_k,
                   stride, expert_scale);
    else if (ept <= 8)
        launch_pdl(k_router_topk<8, has_scale>, grid, block, 0, stream, logits, ids, weights, n_tokens, n_expert, top_k,
                   stride, expert_scale);
    else
        launch_pdl(k_router_topk<16, has_scale>, grid, block, 0, stream, logits, ids, weights, n_tokens, n_expert,
                   top_k, stride, expert_scale);
}

} // namespace

void router_topk(const float* logits, int32_t* ids, float* weights, int64_t n_tokens, int n_expert, int top_k,
                 int64_t logits_stride, cudaStream_t stream, const float* expert_scale) {
    if (n_tokens <= 0)
        return;
    if (n_expert <= 0 || n_expert > kMaxExperts)
        fatal("router_topk: n_expert {} out of range [1, {}]", n_expert, kMaxExperts);
    if (top_k <= 0 || top_k > n_expert)
        fatal("router_topk: top_k {} out of range [1, {}]", top_k, n_expert);
    const int64_t stride = logits_stride == 0 ? n_expert : logits_stride;
    if (stride < n_expert)
        fatal("router_topk: logits_stride {} < n_expert {}", stride, n_expert);

    const dim3 grid(unsigned((n_tokens + kRouterRowsPerBlock - 1) / kRouterRowsPerBlock), 1, 1);
    const dim3 block(WARP_SIZE, kRouterRowsPerBlock, 1);

    const int ept = (n_expert + WARP_SIZE - 1) / WARP_SIZE;
    if (expert_scale == nullptr)
        launch_router<false>(ept, grid, block, stream, logits, ids, weights, n_tokens, n_expert, top_k, stride,
                             nullptr);
    else
        launch_router<true>(ept, grid, block, stream, logits, ids, weights, n_tokens, n_expert, top_k, stride,
                            expert_scale);

    gpu::check_last_error("router_topk");
}

void router_sigmoid_topk(const float* logits, const float* bias, int32_t* ids, float* weights, int64_t n_tokens,
                         int n_expert, int top_k, int64_t logits_stride, RouterBiasSpace bias_space, float routed_scale,
                         cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (logits == nullptr || ids == nullptr || weights == nullptr)
        fatal("router_sigmoid_topk: null logits/ids/weights");
    if (n_expert <= 0 || n_expert > kMaxExperts)
        fatal("router_sigmoid_topk: n_expert {} out of range [1, {}]", n_expert, kMaxExperts);
    if (top_k <= 0 || top_k > n_expert)
        fatal("router_sigmoid_topk: top_k {} out of range [1, {}]", top_k, n_expert);
    const int64_t stride = logits_stride == 0 ? n_expert : logits_stride;
    if (stride < n_expert)
        fatal("router_sigmoid_topk: logits_stride {} < n_expert {}", stride, n_expert);

    const dim3 grid(unsigned((n_tokens + kRouterRowsPerBlock - 1) / kRouterRowsPerBlock), 1, 1);
    const dim3 block(WARP_SIZE, kRouterRowsPerBlock, 1);
    const int ept = (n_expert + WARP_SIZE - 1) / WARP_SIZE;
    if (bias_space != RouterBiasSpace::Logit && bias_space != RouterBiasSpace::Score)
        fatal("router_sigmoid_topk: unsupported bias space {}", int(bias_space));

    auto launch = [&]<bool kLogit>() {
#define AM_LAUNCH_SIGMOID_EPT(EPT)                                                                                     \
    launch_pdl(k_router_sigmoid_topk<EPT, kLogit>, grid, block, 0, stream, logits, bias, ids, weights, n_tokens,       \
               n_expert, top_k, stride, routed_scale)
        if (ept <= 1)
            AM_LAUNCH_SIGMOID_EPT(1);
        else if (ept <= 2)
            AM_LAUNCH_SIGMOID_EPT(2);
        else if (ept <= 4)
            AM_LAUNCH_SIGMOID_EPT(4);
        else if (ept <= 8)
            AM_LAUNCH_SIGMOID_EPT(8);
        else
            AM_LAUNCH_SIGMOID_EPT(16);
#undef AM_LAUNCH_SIGMOID_EPT
    };
    if (bias_space == RouterBiasSpace::Logit)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
    gpu::check_last_error("router_sigmoid_topk");
}

} // namespace am::kernels
