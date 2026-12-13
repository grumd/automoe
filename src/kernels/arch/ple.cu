// Per-Layer Embedding (PLE) CUDA kernels: ple_gate and ple_conv_silu.
// Semantics match llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, file src/models/qwen4exp.cpp (build_ple).

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/conv_history.cuh"
#include "kernels/arch/ple.h"
#include "kernels/quant/common.cuh"

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>

namespace am::kernels {

namespace {

constexpr int kGateBlockSize = 256;
constexpr int kConvBlockSize = 128;

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Both PLE conv weight formats widen to fp32 once per thread; the conv arithmetic is fp32 either way.
__device__ __forceinline__ float w16_to_f32(uint16_t bits, bool bf16) {
    return bf16 ? __bfloat162float(__ushort_as_bfloat16(bits)) : __half2float(__ushort_as_half(bits));
}

bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// ple_gate

template <bool kVec>
__global__ void k_ple_gate(const float* key, const float* query, const float* value, float* gated, float* gate_out,
                           int64_t hc, int64_t n_embd, float inv_sqrt_embd) {
    constexpr int kWarps = kGateBlockSize / WARP_SIZE;
    __shared__ float smem[kWarps];

    const int64_t row = blockIdx.x;
    const int64_t t = row / hc;
    const float* kr = key + row * n_embd;
    const float* qr = query + row * n_embd;
    const float* vr = value + t * n_embd;
    float* gr = gated + row * n_embd;

    float sum = 0.0f;
    if constexpr (kVec) {
        const int64_t n4 = n_embd / 4;
        const auto* k4 = reinterpret_cast<const float4*>(kr);
        const auto* q4 = reinterpret_cast<const float4*>(qr);
        for (int64_t i = threadIdx.x; i < n4; i += kGateBlockSize) {
            const float4 kv = k4[i];
            const float4 qv = q4[i];
            sum += kv.x * qv.x + kv.y * qv.y + kv.z * qv.z + kv.w * qv.w;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_embd; i += kGateBlockSize)
            sum += kr[i] * qr[i];
    }

    sum = warp_reduce_sum(sum);
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    if (lane == 0)
        smem[warp] = sum;
    __syncthreads();

    if (threadIdx.x == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w)
            total += smem[w];
        const float s = total * inv_sqrt_embd;
        // Match ggml_sgn: sgn(0.0f) == 0.0f.
        const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        const float gate = 1.0f / (1.0f + expf(-(sgn * mag)));
        smem[0] = gate;
        if (gate_out != nullptr)
            gate_out[row] = gate;
    }
    __syncthreads();

    const float gate = smem[0];
    if constexpr (kVec) {
        const int64_t n4 = n_embd / 4;
        const auto* v4 = reinterpret_cast<const float4*>(vr);
        auto* g4 = reinterpret_cast<float4*>(gr);
        for (int64_t i = threadIdx.x; i < n4; i += kGateBlockSize) {
            const float4 vv = v4[i];
            g4[i] = make_float4(vv.x * gate, vv.y * gate, vv.z * gate, vv.w * gate);
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_embd; i += kGateBlockSize)
            gr[i] = vr[i] * gate;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// ple_conv_silu

__device__ __forceinline__ void write_conv_outputs(int64_t idx, float val, float* conv_out, const float* gated,
                                                   float* residual) {
    if (conv_out != nullptr)
        conv_out[idx] = val;
    if (residual != nullptr)
        residual[idx] += gated[idx] + val;
}

// Fast path for Qwen4 PLE (kernel_size = 4, dilation = 3, hist = 9): short sequences & verify mode.
template <int kKernel, int kDilation>
__global__ void k_ple_conv_silu_short(const float* x, const uint16_t* __restrict__ weight, bool bf16,
                                      float* conv_state, int64_t conv_state_slot_stride,
                                      const int32_t* __restrict__ slot_ids, float* conv_out, const float* gated,
                                      float* residual, float* stash_conv_out, int64_t stash_entry_stride,
                                      int64_t stash_max_width, int64_t n_seq_tokens, int64_t channels) {
    constexpr int kHist = (kKernel - 1) * kDilation;
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels)
        return;
    const int64_t seq = blockIdx.y;
    const int64_t slot = int64_t(slot_ids[seq]);

    float w[kKernel];
    const uint16_t* w_row = weight + c * kKernel;
#pragma unroll
    for (int k = 0; k < kKernel; ++k)
        w[k] = w16_to_f32(w_row[k], bf16);

    float* slot_state = conv_state + slot * conv_state_slot_stride;
    float hist[kHist];
#pragma unroll
    for (int j = 0; j < kHist; ++j)
        hist[j] = slot_state[int64_t(j) * channels + c];

    const int64_t tok_base = seq * n_seq_tokens;
    for (int64_t t = 0; t < n_seq_tokens; ++t) {
        const int64_t idx = (tok_base + t) * channels + c;
        const float x_cur = x[idx];

        float sum = x_cur * w[kKernel - 1];
#pragma unroll
        for (int k = 0; k < kKernel - 1; ++k)
            sum += hist[k * kDilation] * w[k];

        write_conv_outputs(idx, silu_f32(sum), conv_out, gated, residual);

        // Shift history window forward by 1 token.
#pragma unroll
        for (int j = 0; j < kHist - 1; ++j)
            hist[j] = hist[j + 1];
        hist[kHist - 1] = x_cur;

        if (stash_conv_out != nullptr) {
            float* dst = stash_conv_out + (seq * stash_max_width + t) * stash_entry_stride;
#pragma unroll
            for (int j = 0; j < kHist; ++j)
                dst[int64_t(j) * channels + c] = hist[j];
        }
    }

    if (stash_conv_out == nullptr) {
#pragma unroll
        for (int j = 0; j < kHist; ++j)
            slot_state[int64_t(j) * channels + c] = hist[j];
    }
}

// Long-sequence prefill fast path (normal mode only): parallelizes across channels and token tiles.
// conv_state is read-only here; k_ple_conv_update_state updates conv_state afterwards.
template <int kKernel, int kDilation, int kTokTile>
__global__ void k_ple_conv_silu_long(const float* x, const uint16_t* __restrict__ weight, bool bf16,
                                     const float* conv_state, int64_t conv_state_slot_stride,
                                     const int32_t* __restrict__ slot_ids,
                                     float* conv_out, const float* gated, float* residual, int64_t n_seq_tokens,
                                     int64_t channels) {
    constexpr int kHist = (kKernel - 1) * kDilation;
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels)
        return;
    const int64_t t0 = int64_t(blockIdx.y) * kTokTile;
    const int64_t seq = blockIdx.z;
    const int64_t slot = int64_t(slot_ids[seq]);
    const int64_t t_end = (t0 + kTokTile < n_seq_tokens) ? (t0 + kTokTile) : n_seq_tokens;

    float w[kKernel];
    const uint16_t* w_row = weight + c * kKernel;
#pragma unroll
    for (int k = 0; k < kKernel; ++k)
        w[k] = w16_to_f32(w_row[k], bf16);

    const float* slot_state = conv_state + slot * conv_state_slot_stride;
    const int64_t tok_base = seq * n_seq_tokens;

    float hist[kHist];
#pragma unroll
    for (int j = 0; j < kHist; ++j) {
        const int64_t pos = t0 - kHist + j;
        hist[j] = pos < 0 ? slot_state[(pos + kHist) * channels + c] : x[(tok_base + pos) * channels + c];
    }

    for (int64_t t = t0; t < t_end; ++t) {
        const int64_t idx = (tok_base + t) * channels + c;
        const float x_cur = x[idx];

        float sum = x_cur * w[kKernel - 1];
#pragma unroll
        for (int k = 0; k < kKernel - 1; ++k)
            sum += hist[k * kDilation] * w[k];

        write_conv_outputs(idx, silu_f32(sum), conv_out, gated, residual);

#pragma unroll
        for (int j = 0; j < kHist - 1; ++j)
            hist[j] = hist[j + 1];
        hist[kHist - 1] = x_cur;
    }
}

__global__ void k_ple_conv_update_state(const float* x, float* conv_state, int64_t conv_state_slot_stride,
                                        const int32_t* __restrict__ slot_ids, int64_t n_seq_tokens, int64_t channels,
                                        int64_t hist_len) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels)
        return;
    const int64_t seq = blockIdx.y;
    const int64_t slot = int64_t(slot_ids[seq]);
    float* slot_state = conv_state + slot * conv_state_slot_stride;
    const int64_t tok_base = seq * n_seq_tokens;

    for (int64_t j = 0; j < hist_len; ++j) {
        const int64_t pos = n_seq_tokens - hist_len + j;
        slot_state[j * channels + c] =
            pos < 0 ? slot_state[(pos + hist_len) * channels + c] : x[(tok_base + pos) * channels + c];
    }
}

// General fallback for arbitrary kernel_size >= 1 and dilation >= 1.
__global__ void k_ple_conv_silu_general(const float* x, const uint16_t* __restrict__ weight, bool bf16,
                                        float* conv_state, int64_t conv_state_slot_stride,
                                        const int32_t* __restrict__ slot_ids,
                                        float* conv_out, const float* gated, float* residual, float* stash_conv_out,
                                        int64_t stash_entry_stride, int64_t stash_max_width, int64_t n_seq_tokens,
                                        int64_t channels, int64_t kernel_size, int64_t dilation) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels)
        return;
    const int64_t seq = blockIdx.y;
    const int64_t hist_len = (kernel_size - 1) * dilation;
    float* slot_state = hist_len > 0 ? conv_state + int64_t(slot_ids[seq]) * conv_state_slot_stride : nullptr;
    const int64_t tok_base = seq * n_seq_tokens;

    for (int64_t t = 0; t < n_seq_tokens; ++t) {
        float sum = 0.0f;
        for (int64_t k = 0; k < kernel_size; ++k) {
            const int64_t pos = t - (kernel_size - 1 - k) * dilation;
            const float x_val =
                pos < 0 ? slot_state[(pos + hist_len) * channels + c] : x[(tok_base + pos) * channels + c];
            sum += x_val * w16_to_f32(weight[c * kernel_size + k], bf16);
        }
        const int64_t idx = (tok_base + t) * channels + c;
        write_conv_outputs(idx, silu_f32(sum), conv_out, gated, residual);

        if (stash_conv_out != nullptr && hist_len > 0) {
            float* dst = stash_conv_out + (seq * stash_max_width + t) * stash_entry_stride;
            for (int64_t j = 0; j < hist_len; ++j) {
                const int64_t pos = t - hist_len + 1 + j;
                const float x_val =
                    pos < 0 ? slot_state[(pos + hist_len) * channels + c] : x[(tok_base + pos) * channels + c];
                dst[j * channels + c] = x_val;
            }
        }
    }

    if (stash_conv_out == nullptr && hist_len > 0) {
        for (int64_t j = 0; j < hist_len; ++j) {
            const int64_t pos = n_seq_tokens - hist_len + j;
            const float x_val =
                pos < 0 ? slot_state[(pos + hist_len) * channels + c] : x[(tok_base + pos) * channels + c];
            slot_state[j * channels + c] = x_val;
        }
    }
}

} // namespace

void ple_gate(const float* key, const float* query, const float* value, float* gated, float* gate_out, int64_t n_tokens,
              int64_t hc, int64_t n_embd, cudaStream_t stream) {
    if (n_tokens < 0)
        fatal("ple_gate: negative n_tokens {}", n_tokens);
    if (n_tokens == 0)
        return;
    if (hc <= 0 || n_embd <= 0)
        fatal("ple_gate: hc ({}) and n_embd ({}) must be positive", hc, n_embd);

    int64_t n_rows = 0;
    if (__builtin_mul_overflow(n_tokens, hc, &n_rows) || n_rows > INT32_MAX)
        fatal("ple_gate: n_tokens * hc overflow ({} * {})", n_tokens, hc);

    const float inv_sqrt_embd = 1.0f / std::sqrt(float(n_embd));
    const dim3 grid(unsigned(n_rows), 1, 1);
    const bool vec =
        (n_embd % 4 == 0) && is_aligned16(key) && is_aligned16(query) && is_aligned16(value) && is_aligned16(gated);

    if (vec)
        k_ple_gate<true>
            <<<grid, kGateBlockSize, 0, stream>>>(key, query, value, gated, gate_out, hc, n_embd, inv_sqrt_embd);
    else
        k_ple_gate<false>
            <<<grid, kGateBlockSize, 0, stream>>>(key, query, value, gated, gate_out, hc, n_embd, inv_sqrt_embd);
    gpu::check_last_error("ple_gate");
}

void ple_conv_silu(const float* x, const uint16_t* weight, QuantType weight_type, float* conv_state,
                   int64_t conv_state_slot_stride, const int32_t* slot_ids, float* conv_out, const float* gated,
                   float* residual, float* stash_conv_out, int64_t stash_entry_stride, int64_t stash_max_width,
                   int64_t snapshot_pos, float* snapshot_out, int64_t snapshot_slot_stride, int64_t n_seqs,
                   int64_t n_seq_tokens, int64_t channels, int64_t kernel_size, int64_t dilation,
                   cudaStream_t stream) {
    if (n_seqs < 0 || n_seq_tokens < 0)
        fatal("ple_conv_silu: negative n_seqs ({}) or n_seq_tokens ({})", n_seqs, n_seq_tokens);
    if (n_seqs == 0 || n_seq_tokens == 0)
        return;
    if (channels <= 0 || kernel_size <= 0 || dilation <= 0)
        fatal("ple_conv_silu: channels ({}), kernel_size ({}), dilation ({}) must be positive", channels, kernel_size,
              dilation);
    if ((residual != nullptr) != (gated != nullptr))
        fatal("ple_conv_silu: residual and gated must both be non-null or both nullptr");
    if (conv_out == nullptr && residual == nullptr)
        fatal("ple_conv_silu: at least one of conv_out or (residual, gated) must be non-null");
    if (weight_type != QuantType::F16 && weight_type != QuantType::BF16)
        fatal("ple_conv_silu: weight type {} is not F16 or BF16", quant_info(weight_type)->name);

    int64_t hist_len = 0;
    if (__builtin_mul_overflow(kernel_size - 1, dilation, &hist_len))
        fatal("ple_conv_silu: history length overflow");
    if (hist_len > 0 && (conv_state == nullptr || slot_ids == nullptr))
        fatal("ple_conv_silu: conv_state and slot_ids must be non-null when hist_len > 0");
    if (stash_conv_out != nullptr && n_seq_tokens > stash_max_width)
        fatal("ple_conv_silu: n_seq_tokens ({}) > stash_max_width ({})", n_seq_tokens, stash_max_width);

    // Before the conv kernels below, which overwrite the slot's history.
    if (snapshot_pos != -1)
        conv_history_snapshot("ple_conv_silu snapshot", x, channels, conv_state, conv_state_slot_stride, slot_ids,
                              snapshot_out, snapshot_slot_stride, n_seqs, n_seq_tokens, snapshot_pos, channels,
                              hist_len, stream);

    const bool bf16 = weight_type == QuantType::BF16;
    const unsigned ch_blocks = unsigned((channels + kConvBlockSize - 1) / kConvBlockSize);

    if (kernel_size == 4 && dilation == 3) {
        if (stash_conv_out == nullptr && n_seq_tokens > 32) {
            constexpr int kTokTile = 32;
            const unsigned tok_blocks = unsigned((n_seq_tokens + kTokTile - 1) / kTokTile);
            const dim3 grid(ch_blocks, tok_blocks, unsigned(n_seqs));
            k_ple_conv_silu_long<4, 3, kTokTile>
                <<<grid, kConvBlockSize, 0, stream>>>(x, weight, bf16, conv_state, conv_state_slot_stride, slot_ids,
                                                      conv_out, gated, residual, n_seq_tokens, channels);
            gpu::check_last_error("ple_conv_silu_long");

            const dim3 upd_grid(ch_blocks, unsigned(n_seqs), 1);
            k_ple_conv_update_state<<<upd_grid, kConvBlockSize, 0, stream>>>(
                x, conv_state, conv_state_slot_stride, slot_ids, n_seq_tokens, channels, hist_len);
            gpu::check_last_error("ple_conv_update_state");
        } else {
            const dim3 grid(ch_blocks, unsigned(n_seqs), 1);
            k_ple_conv_silu_short<4, 3><<<grid, kConvBlockSize, 0, stream>>>(
                x, weight, bf16, conv_state, conv_state_slot_stride, slot_ids, conv_out, gated, residual,
                stash_conv_out, stash_entry_stride, stash_max_width, n_seq_tokens, channels);
            gpu::check_last_error("ple_conv_silu_short");
        }
    } else {
        const dim3 grid(ch_blocks, unsigned(n_seqs), 1);
        k_ple_conv_silu_general<<<grid, kConvBlockSize, 0, stream>>>(
            x, weight, bf16, conv_state, conv_state_slot_stride, slot_ids, conv_out, gated, residual,
            stash_conv_out, stash_entry_stride, stash_max_width, n_seq_tokens, channels, kernel_size, dilation);
        gpu::check_last_error("ple_conv_silu_general");
    }
}

} // namespace am::kernels
