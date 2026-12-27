// kernels::moe_combine: fp32 weighted sum of routed expert outputs plus optional gated shared expert.
// Follows Lowtide's moe_weighted_sum_merge (ggml_ops.cu:767-912, Apache-2.0): fp32 sum in route order, then shared.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/moe_combine.h"
#include "kernels/pdl.cuh"

#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kCombineBlockSize = 256;

bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

template <bool has_ids, bool has_shared, bool has_gate>
__global__ void k_moe_combine_vec(const float* __restrict__ routed, const float* __restrict__ weights,
                                  const int32_t* __restrict__ ids, const float* __restrict__ shared,
                                  const float* __restrict__ gate_logits, int64_t gate_stride,
                                  const float* __restrict__ cpu_out, const int32_t* __restrict__ cpu_count,
                                  float* __restrict__ out, int top_k, int64_t n_embd4) {
    pdl_trigger();
    const int64_t tok = blockIdx.x;
    const int64_t col4 = int64_t(blockIdx.y) * blockDim.x + threadIdx.x;
    if (col4 >= n_embd4)
        return;

    const float4* routed4 = reinterpret_cast<const float4*>(routed);
    const int64_t row0 = tok * top_k;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    pdl_wait();
    for (int j = 0; j < top_k; ++j) {
        if constexpr (has_ids) {
            if (ids[row0 + j] < 0)
                continue;
        }
        const float w = weights[row0 + j];
        const float4 r = routed4[(row0 + j) * n_embd4 + col4];
        sum.x += r.x * w;
        sum.y += r.y * w;
        sum.z += r.z * w;
        sum.w += r.w * w;
    }

    if (cpu_out != nullptr && (cpu_count == nullptr || *cpu_count > 0)) {
        const float4 c = reinterpret_cast<const float4*>(cpu_out)[tok * n_embd4 + col4];
        sum.x += c.x;
        sum.y += c.y;
        sum.z += c.z;
        sum.w += c.w;
    }

    if constexpr (has_shared) {
        const float4 s = reinterpret_cast<const float4*>(shared)[tok * n_embd4 + col4];
        if constexpr (has_gate) {
            const float g = 1.0f / (1.0f + expf(-gate_logits[tok * gate_stride]));
            sum.x += s.x * g;
            sum.y += s.y * g;
            sum.z += s.z * g;
            sum.w += s.w * g;
        } else {
            sum.x += s.x;
            sum.y += s.y;
            sum.z += s.z;
            sum.w += s.w;
        }
    }

    reinterpret_cast<float4*>(out)[tok * n_embd4 + col4] = sum;
}

template <bool has_ids, bool has_shared, bool has_gate>
__global__ void k_moe_combine_scalar(const float* __restrict__ routed, const float* __restrict__ weights,
                                     const int32_t* __restrict__ ids, const float* __restrict__ shared,
                                     const float* __restrict__ gate_logits, int64_t gate_stride,
                                     const float* __restrict__ cpu_out, const int32_t* __restrict__ cpu_count,
                                     float* __restrict__ out, int top_k, int64_t n_embd) {
    pdl_trigger();
    const int64_t tok = blockIdx.x;
    const int64_t col = int64_t(blockIdx.y) * blockDim.x + threadIdx.x;
    if (col >= n_embd)
        return;

    const int64_t row0 = tok * top_k;
    float sum = 0.0f;

    pdl_wait();
    for (int j = 0; j < top_k; ++j) {
        if constexpr (has_ids) {
            if (ids[row0 + j] < 0)
                continue;
        }
        sum += routed[(row0 + j) * n_embd + col] * weights[row0 + j];
    }

    if (cpu_out != nullptr && (cpu_count == nullptr || *cpu_count > 0))
        sum += cpu_out[tok * n_embd + col];

    if constexpr (has_shared) {
        const float s = shared[tok * n_embd + col];
        if constexpr (has_gate)
            sum += s * (1.0f / (1.0f + expf(-gate_logits[tok * gate_stride])));
        else
            sum += s;
    }

    out[tok * n_embd + col] = sum;
}

template <bool has_ids, bool has_shared, bool has_gate>
void launch_moe_combine(const float* routed, const float* weights, const int32_t* ids, const float* shared,
                        const float* gate_logits, int64_t gate_stride, const float* cpu_out, const int32_t* cpu_count,
                        float* out, int64_t n_tokens, int top_k, int64_t n_embd, cudaStream_t stream) {
    bool vec = (n_embd % 4 == 0) && is_aligned16(routed) && is_aligned16(out);
    if constexpr (has_shared)
        vec = vec && is_aligned16(shared);
    if (cpu_out != nullptr)
        vec = vec && is_aligned16(cpu_out);

    if (vec) {
        const int64_t n_embd4 = n_embd / 4;
        const dim3 grid(unsigned(n_tokens), unsigned((n_embd4 + kCombineBlockSize - 1) / kCombineBlockSize), 1);
        launch_pdl(k_moe_combine_vec<has_ids, has_shared, has_gate>, grid, kCombineBlockSize, 0, stream, routed,
                   weights, ids, shared, gate_logits, gate_stride, cpu_out, cpu_count, out, top_k, n_embd4);
    } else {
        const dim3 grid(unsigned(n_tokens), unsigned((n_embd + kCombineBlockSize - 1) / kCombineBlockSize), 1);
        launch_pdl(k_moe_combine_scalar<has_ids, has_shared, has_gate>, grid, kCombineBlockSize, 0, stream, routed,
                   weights, ids, shared, gate_logits, gate_stride, cpu_out, cpu_count, out, top_k, n_embd);
    }
    gpu::check_last_error("moe_combine");
}

} // namespace

void moe_combine(const float* routed, const float* weights, const int32_t* ids, const float* shared,
                 const float* gate_logits, int64_t gate_stride, float* out, int64_t n_tokens, int top_k, int64_t n_embd,
                 cudaStream_t stream, const float* cpu_out, const int32_t* cpu_count) {
    if (n_tokens <= 0)
        return;
    if (top_k <= 0)
        fatal("moe_combine: top_k {} must be >= 1", top_k);
    if (n_embd <= 0)
        fatal("moe_combine: n_embd {} must be >= 1", n_embd);

    const int64_t stride = gate_stride == 0 ? 1 : gate_stride;
    if (shared != nullptr && gate_logits != nullptr && stride < 1)
        fatal("moe_combine: gate_stride {} must be >= 1", stride);

    const bool has_ids = ids != nullptr;
    const bool has_shared = shared != nullptr;
    const bool has_gate = has_shared && gate_logits != nullptr;

    if (has_ids && has_shared && has_gate)
        launch_moe_combine<true, true, true>(routed, weights, ids, shared, gate_logits, stride, cpu_out, cpu_count, out,
                                             n_tokens, top_k, n_embd, stream);
    else if (has_ids && has_shared)
        launch_moe_combine<true, true, false>(routed, weights, ids, shared, nullptr, stride, cpu_out, cpu_count, out,
                                              n_tokens, top_k, n_embd, stream);
    else if (has_ids)
        launch_moe_combine<true, false, false>(routed, weights, ids, nullptr, nullptr, stride, cpu_out, cpu_count, out,
                                               n_tokens, top_k, n_embd, stream);
    else if (has_shared && has_gate)
        launch_moe_combine<false, true, true>(routed, weights, nullptr, shared, gate_logits, stride, cpu_out, cpu_count,
                                              out, n_tokens, top_k, n_embd, stream);
    else if (has_shared)
        launch_moe_combine<false, true, false>(routed, weights, nullptr, shared, nullptr, stride, cpu_out, cpu_count,
                                               out, n_tokens, top_k, n_embd, stream);
    else
        launch_moe_combine<false, false, false>(routed, weights, nullptr, nullptr, nullptr, stride, cpu_out, cpu_count,
                                                out, n_tokens, top_k, n_embd, stream);
}

} // namespace am::kernels
