// Gated DeltaProduct (GDP) kernels: gates, packed conv wrapper, token-serial recurrent/prefill/snapshot/verify.
// Math follows Mistral's vLLM reference (vllm/models/mistral/mistral_large5/nvidia/gdp.py): l2-normalized q/k inside
// the recurrence, one decayed delta-rule update per Householder step, q read on the final step.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/arch/gdp.h"
#include "kernels/arch/gdn.h"
#include "kernels/quant/common.cuh"

#include <cmath>
#include <cstdint>
#include <mutex>

namespace am::kernels {

namespace {

constexpr int kGdpBlockSize = 256;
constexpr int kGdpColsPerWarp = 4;
constexpr int kGdpLanesPerCol = WARP_SIZE / kGdpColsPerWarp; // 8 lanes per value column
constexpr int kGdpStagedWarps = 4;                           // staged prefill block warps (cols = warps * 4)
constexpr float kGdpNormEps = 1e-6f;

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__global__ void k_gdp_gates(const float* __restrict__ decay_logit, const float* __restrict__ beta_logit,
                            const float* __restrict__ ssm_a, const float* __restrict__ dt_bias,
                            float* __restrict__ g_out, float* __restrict__ beta_out, int64_t n_tokens,
                            int64_t n_v_heads, int64_t n_householder, bool clamp_decay, float decay_lower_bound) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t beta_total = n_tokens * n_v_heads * n_householder;
    if (idx < beta_total) {
        const int64_t t = idx / (n_v_heads * n_householder);
        const int64_t rem = idx - t * (n_v_heads * n_householder);
        const int64_t j = rem / n_v_heads;
        const int64_t h = rem - j * n_v_heads;
        if (j == 0) {
            const float g = ssm_a[h] * softplus_f32(decay_logit[t * n_v_heads + h] + dt_bias[h]);
            g_out[t * n_v_heads + h] = clamp_decay ? fmaxf(g, decay_lower_bound) : g;
        }
        beta_out[idx] = sigmoid_f32(beta_logit[idx]);
    }
}

// One block per (value-column block, value head, sequence). Each warp covers four value columns with eight lanes per
// column; each lane owns key rows lane_in_col + 8*m in registers for the block's whole token sequence.
template <int kKeyDim>
__global__ void k_gdp_recurrent(const float* __restrict__ q, int64_t q_tok_stride, const float* __restrict__ k,
                                int64_t k_tok_stride, const float* __restrict__ v, int64_t v_tok_stride,
                                const float* __restrict__ g, const float* __restrict__ beta, float* state,
                                int64_t state_slot_stride, const int32_t* __restrict__ slot_ids, float* out,
                                float* stash_state_out, int64_t stash_entry_stride, int64_t stash_max_width,
                                int64_t snapshot_pos, float* snapshot_state_out, int64_t snapshot_slot_stride,
                                int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t head_v_dim,
                                int64_t num_householder, float scale) {
    constexpr int kRG = kGdpLanesPerCol;
    constexpr int kRPG = kKeyDim / kRG;
    static_assert(kKeyDim % kRG == 0);

    const int64_t h_v = int64_t(blockIdx.y);
    const int64_t seq = int64_t(blockIdx.z);
    const int64_t h_k = h_v % n_k_heads;
    const int64_t slot = int64_t(slot_ids[seq]);
    const int64_t tok_base = seq * n_seq_tokens;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int col_in_warp = lane / kRG;
    const int lane_in_col = lane - col_in_warp * kRG;
    const int64_t col = int64_t(blockIdx.x * blockDim.y + warp) * kGdpColsPerWarp + col_in_warp;
    const bool active = col < head_v_dim;

    const int64_t head_state_off = h_v * head_v_dim * kKeyDim + (active ? col : 0) * kKeyDim;
    float* slot_head = state + slot * state_slot_stride + head_state_off;
    float s[kRPG];
#pragma unroll
    for (int m = 0; m < kRPG; ++m)
        s[m] = active ? slot_head[lane_in_col + kRG * m] : 0.0f;

    for (int64_t t = 0; t < n_seq_tokens; ++t) {
        const int64_t tok = tok_base + t;

        // Load and L2-normalize q for this key head (used only after the last update).
        const float* q_row = q + tok * q_tok_stride + h_k * kKeyDim;
        float qr[kRPG];
        float qss = 0.0f;
#pragma unroll
        for (int m = 0; m < kRPG; ++m) {
            const int i = lane_in_col + kRG * m;
            qr[m] = active ? q_row[i] : 0.0f;
            qss = fmaf(qr[m], qr[m], qss);
        }
        qss = warp_reduce_sum<kRG>(qss);
        const float inv_q = rsqrtf(qss + kGdpNormEps);
#pragma unroll
        for (int m = 0; m < kRPG; ++m)
            qr[m] *= inv_q;

        const float decay = (num_householder > 0)
                                ? expf(g[tok * n_v_heads + h_v])
                                : 1.0f;
        for (int64_t j = 0; j < num_householder; ++j) {
            const float* k_row = k + tok * k_tok_stride + (j * n_k_heads + h_k) * kKeyDim;
            float kr[kRPG];
            float kss = 0.0f;
#pragma unroll
            for (int m = 0; m < kRPG; ++m) {
                const int i = lane_in_col + kRG * m;
                kr[m] = active ? k_row[i] : 0.0f;
                kss = fmaf(kr[m], kr[m], kss);
            }
            kss = warp_reduce_sum<kRG>(kss);
            const float inv_k = rsqrtf(kss + kGdpNormEps);
#pragma unroll
            for (int m = 0; m < kRPG; ++m)
                kr[m] *= inv_k;

            if (j == 0) {
#pragma unroll
                for (int m = 0; m < kRPG; ++m)
                    s[m] *= decay;
            }
            float kv = 0.0f;
#pragma unroll
            for (int m = 0; m < kRPG; ++m)
                kv = fmaf(s[m], kr[m], kv);
            kv = warp_reduce_sum<kRG>(kv);

            const float* v_row = v + tok * v_tok_stride + (j * n_v_heads + h_v) * head_v_dim;
            const float vv = active ? v_row[col] : 0.0f;
            const float delta = (vv - kv) * beta[(tok * num_householder + j) * n_v_heads + h_v];
#pragma unroll
            for (int m = 0; m < kRPG; ++m)
                s[m] = fmaf(kr[m], delta, s[m]);
        }

        float o = 0.0f;
#pragma unroll
        for (int m = 0; m < kRPG; ++m)
            o = fmaf(s[m], qr[m], o);
        o = warp_reduce_sum<kRG>(o);
        if (active && lane_in_col == 0)
            out[(tok * n_v_heads + h_v) * head_v_dim + col] = o * scale;

        if (stash_state_out != nullptr) {
            float* dst = stash_state_out + (seq * stash_max_width + t) * stash_entry_stride + head_state_off;
            if (active) {
#pragma unroll
                for (int m = 0; m < kRPG; ++m)
                    dst[lane_in_col + kRG * m] = s[m];
            }
        }
        if (snapshot_state_out != nullptr && t + 1 == snapshot_pos) {
            float* dst = snapshot_state_out + seq * snapshot_slot_stride + head_state_off;
            if (active) {
#pragma unroll
                for (int m = 0; m < kRPG; ++m)
                    dst[lane_in_col + kRG * m] = s[m];
            }
        }
    }

    if (stash_state_out == nullptr && active) {
#pragma unroll
        for (int m = 0; m < kRPG; ++m)
            slot_head[lane_in_col + kRG * m] = s[m];
    }
}

#ifdef CP_ASYNC_AVAILABLE
__device__ __forceinline__ void gdp_stage_copy_4(void* dst, const void* src) {
    const unsigned int d = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(d), "l"(src));
}

__device__ __forceinline__ void gdp_stage_commit() {
    asm volatile("cp.async.commit_group;");
}

__device__ __forceinline__ void gdp_stage_wait_all() {
    asm volatile("cp.async.wait_group 0;");
}
#else
__device__ __forceinline__ void gdp_stage_copy_4(void* dst, const void* src) {
    *static_cast<float*>(dst) = *reinterpret_cast<const float*>(src);
}

__device__ __forceinline__ void gdp_stage_commit() {}

__device__ __forceinline__ void gdp_stage_wait_all() {}
#endif

// Token-serial GDP prefill with double-buffered token staging (H=3): the block's q/k/v/g/beta rows are prefetched
// into shared memory with cp.async while the current token batch computes. Arithmetic, lane mapping and reduction
// order are k_gdp_recurrent's, so outputs, state and snapshots match it bit for bit.
template <int kKeyDim>
__global__ void k_gdp_prefill_staged(const float* __restrict__ q, int64_t q_tok_stride, const float* __restrict__ k,
                                     int64_t k_tok_stride, const float* __restrict__ v, int64_t v_tok_stride,
                                     const float* __restrict__ g, const float* __restrict__ beta, float* state,
                                     int64_t state_slot_stride, const int32_t* __restrict__ slot_ids, float* out,
                                     int64_t snapshot_pos, float* snapshot_state_out, int64_t snapshot_slot_stride,
                                     int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t head_v_dim,
                                     float scale) {
    constexpr int kRG = kGdpLanesPerCol;
    constexpr int kRPG = kKeyDim / kRG;
    constexpr int kStage = 4;
    constexpr int kH = 3;
    constexpr int kMaxColsPerBlock = kGdpStagedWarps * kGdpColsPerWarp;
    static_assert(kKeyDim % kRG == 0);

    const int64_t h_v = int64_t(blockIdx.y);
    const int64_t seq = int64_t(blockIdx.z);
    const int64_t h_k = h_v % n_k_heads;
    const int64_t slot = int64_t(slot_ids[seq]);
    const int64_t tok_base = seq * n_seq_tokens;

    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int col_in_warp = lane / kRG;
    const int lane_in_col = lane - col_in_warp * kRG;
    const int cols_per_block = int(blockDim.y) * kGdpColsPerWarp;
    const int64_t col0 = int64_t(blockIdx.x) * cols_per_block;
    const int64_t col = col0 + int64_t(warp * kGdpColsPerWarp + col_in_warp);
    const bool active = col < head_v_dim;

    const int64_t head_state_off = h_v * head_v_dim * kKeyDim + (active ? col : 0) * kKeyDim;
    float* slot_head = state + slot * state_slot_stride + head_state_off;
    float s[kRPG];
#pragma unroll
    for (int m = 0; m < kRPG; ++m)
        s[m] = active ? slot_head[lane_in_col + kRG * m] : 0.0f;

    __shared__ float s_qk[2][kStage][(1 + kH) * kKeyDim];
    __shared__ float s_v[2][kStage][kH][kMaxColsPerBlock];
    __shared__ float s_g[2][kStage];
    __shared__ float s_beta[2][kStage][kH];

    const int tid = int(threadIdx.y * blockDim.x + threadIdx.x);
    const int nthreads = int(blockDim.x * blockDim.y);
    const int qk_elems = (1 + kH) * kKeyDim;
    const int v_elems = kH * cols_per_block;
    const int per_token = qk_elems + v_elems + 1 + kH;

    auto stage = [&](int buf, int64_t t0) {
        const int n = int(n_seq_tokens - t0 < kStage ? n_seq_tokens - t0 : kStage);
        for (int idx = tid; idx < n * per_token; idx += nthreads) {
            const int b = idx / per_token;
            const int r = idx - b * per_token;
            const int64_t tok = tok_base + t0 + b;
            if (r < qk_elems) {
                if (r < kKeyDim) {
                    gdp_stage_copy_4(&s_qk[buf][b][r], q + tok * q_tok_stride + h_k * kKeyDim + r);
                } else {
                    const int rem = r - kKeyDim;
                    const int j = rem / kKeyDim;
                    const int d = rem - j * kKeyDim;
                    gdp_stage_copy_4(&s_qk[buf][b][r],
                                     k + tok * k_tok_stride + (j * n_k_heads + h_k) * kKeyDim + d);
                }
            } else if (r < qk_elems + v_elems) {
                const int vr = r - qk_elems;
                const int j = vr / cols_per_block;
                const int cc = vr - j * cols_per_block;
                const int64_t c = col0 + cc;
                if (c < head_v_dim)
                    gdp_stage_copy_4(&s_v[buf][b][j][cc],
                                     v + tok * v_tok_stride + (j * n_v_heads + h_v) * head_v_dim + c);
            } else if (r == qk_elems + v_elems) {
                gdp_stage_copy_4(&s_g[buf][b], g + tok * n_v_heads + h_v);
            } else {
                const int j = r - (qk_elems + v_elems + 1);
                gdp_stage_copy_4(&s_beta[buf][b][j], beta + (tok * kH + j) * n_v_heads + h_v);
            }
        }
        gdp_stage_commit();
    };

    const int64_t nblk = (n_seq_tokens + kStage - 1) / kStage;
    stage(0, 0);
    for (int64_t blk = 0; blk < nblk; ++blk) {
        gdp_stage_wait_all();
        __syncthreads();
        if (blk + 1 < nblk)
            stage(int((blk + 1) & 1), (blk + 1) * kStage);
        const int buf = int(blk & 1);
        const int n = int(n_seq_tokens - blk * kStage < kStage ? n_seq_tokens - blk * kStage : kStage);

        // Normalize the batch's q and k vectors (exactly the per-column lane order) and fold expf(g), so the
        // serial token loop below only runs the state recurrence.
        {
            const int nvec = n * (1 + kH);
            for (int base = warp * 4; base < nvec; base += int(blockDim.y) * 4) {
                const int v = base + col_in_warp;
                const bool valid = v < nvec;
                int b = 0;
                int which = 0;
                float* row = nullptr;
                if (valid) {
                    b = v / (1 + kH);
                    which = v - b * (1 + kH);
                    row = &s_qk[buf][b][which * kKeyDim];
                }
                float val[kRPG];
                float ss = 0.0f;
#pragma unroll
                for (int m = 0; m < kRPG; ++m) {
                    val[m] = valid ? row[lane_in_col + kRG * m] : 0.0f;
                    ss = fmaf(val[m], val[m], ss);
                }
                ss = warp_reduce_sum<kRG>(ss);
                if (valid) {
                    const float inv = rsqrtf(ss + kGdpNormEps);
#pragma unroll
                    for (int m = 0; m < kRPG; ++m)
                        row[lane_in_col + kRG * m] = val[m] * inv;
                }
            }
            if (tid < n)
                s_g[buf][tid] = expf(s_g[buf][tid]);
        }
        __syncthreads();

        for (int b = 0; b < n; ++b) {
            const int64_t t = blk * kStage + b;
            const int64_t tok = tok_base + t;

            float qr[kRPG];
#pragma unroll
            for (int m = 0; m < kRPG; ++m) {
                const int i = lane_in_col + kRG * m;
                qr[m] = active ? s_qk[buf][b][i] : 0.0f;
            }
            const float decay = s_g[buf][b];
#pragma unroll
            for (int j = 0; j < kH; ++j) {
                float kr[kRPG];
#pragma unroll
                for (int m = 0; m < kRPG; ++m) {
                    const int i = lane_in_col + kRG * m;
                    kr[m] = active ? s_qk[buf][b][(1 + j) * kKeyDim + i] : 0.0f;
                }
                if (j == 0) {
#pragma unroll
                    for (int m = 0; m < kRPG; ++m)
                        s[m] *= decay;
                }
                float kv = 0.0f;
#pragma unroll
                for (int m = 0; m < kRPG; ++m)
                    kv = fmaf(s[m], kr[m], kv);
                kv = warp_reduce_sum<kRG>(kv);

                const float vv = active ? s_v[buf][b][j][warp * kGdpColsPerWarp + col_in_warp] : 0.0f;
                const float delta = (vv - kv) * s_beta[buf][b][j];
#pragma unroll
                for (int m = 0; m < kRPG; ++m)
                    s[m] = fmaf(kr[m], delta, s[m]);
            }

            float o = 0.0f;
#pragma unroll
            for (int m = 0; m < kRPG; ++m)
                o = fmaf(s[m], qr[m], o);
            o = warp_reduce_sum<kRG>(o);
            if (active && lane_in_col == 0)
                out[(tok * n_v_heads + h_v) * head_v_dim + col] = o * scale;

            if (snapshot_state_out != nullptr && t + 1 == snapshot_pos) {
                float* dst = snapshot_state_out + seq * snapshot_slot_stride + head_state_off;
                if (active) {
#pragma unroll
                    for (int m = 0; m < kRPG; ++m)
                        dst[lane_in_col + kRG * m] = s[m];
                }
            }
        }
    }

    if (active) {
#pragma unroll
        for (int m = 0; m < kRPG; ++m)
            slot_head[lane_in_col + kRG * m] = s[m];
    }
}

template <int kKeyDim>
void launch_gdp(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride, const float* v,
                int64_t v_tok_stride, const float* g, const float* beta, float* state, int64_t state_slot_stride,
                const int32_t* slot_ids, float* out, float* stash_state_out, int64_t stash_entry_stride,
                int64_t stash_max_width, int64_t snapshot_pos, float* snapshot_state_out, int64_t snapshot_slot_stride,
                int64_t n_seqs, int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t value_dim,
                int64_t num_householder, cudaStream_t stream) {
    const float scale = 1.0f / std::sqrt(float(kKeyDim));
    const int nsm = gpu::current_device_info().sm_count;
    int num_warps = 4;
    while (num_warps > 1 &&
           n_v_heads * n_seqs * ((value_dim + kGdpColsPerWarp * num_warps - 1) / (kGdpColsPerWarp * num_warps)) < nsm)
        num_warps /= 2;
    const int64_t col_blocks = (value_dim + kGdpColsPerWarp * num_warps - 1) / (kGdpColsPerWarp * num_warps);
    const dim3 grid{unsigned(col_blocks), unsigned(n_v_heads), unsigned(n_seqs)};
    const dim3 block(WARP_SIZE, unsigned(num_warps), 1);
    k_gdp_recurrent<kKeyDim><<<grid, block, 0, stream>>>(
        q, q_tok_stride, k, k_tok_stride, v, v_tok_stride, g, beta, state, state_slot_stride, slot_ids, out,
        stash_state_out, stash_entry_stride, stash_max_width, snapshot_pos, snapshot_state_out, snapshot_slot_stride,
        n_seq_tokens, n_v_heads, n_k_heads, value_dim, num_householder, scale);
    gpu::check_last_error("gdp_recurrent");
}

template <int kKeyDim>
void launch_gdp_prefill_staged(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride,
                               const float* v, int64_t v_tok_stride, const float* g, const float* beta, float* state,
                               int64_t state_slot_stride, const int32_t* slot_ids, float* out, int64_t snapshot_pos,
                               float* snapshot_state_out, int64_t snapshot_slot_stride, int64_t n_seqs,
                               int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t value_dim,
                               cudaStream_t stream) {
    const float scale = 1.0f / std::sqrt(float(kKeyDim));
    // Four warps per block (16 value columns): keeping the block wide lowers staging duplication and wins on both
    // 24-head single-GPU and 12-head TP shards despite fewer blocks than the warp-shrinking heuristic.
    constexpr int num_warps = kGdpStagedWarps;
    const int64_t col_blocks = (value_dim + kGdpColsPerWarp * num_warps - 1) / (kGdpColsPerWarp * num_warps);
    const dim3 grid{unsigned(col_blocks), unsigned(n_v_heads), unsigned(n_seqs)};
    const dim3 block(WARP_SIZE, unsigned(num_warps), 1);
    k_gdp_prefill_staged<kKeyDim><<<grid, block, 0, stream>>>(
        q, q_tok_stride, k, k_tok_stride, v, v_tok_stride, g, beta, state, state_slot_stride, slot_ids, out,
        snapshot_pos, snapshot_state_out, snapshot_slot_stride, n_seq_tokens, n_v_heads, n_k_heads, value_dim, scale);
    gpu::check_last_error("gdp_prefill_recurrent");
}

void check_gdp_args(const char* what, const float* q, const float* k, const float* v, const float* g,
                    const float* beta, float* state, const int32_t* slot_ids, float* out, int64_t n_seqs,
                    int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t key_dim, int64_t value_dim,
                    int64_t num_householder) {
    if (n_seqs <= 0 || n_seq_tokens <= 0)
        return;
    if (q == nullptr || k == nullptr || v == nullptr || g == nullptr || beta == nullptr || state == nullptr ||
        slot_ids == nullptr || out == nullptr)
        fatal("{}: null input or output pointer", what);
    if (n_v_heads <= 0 || n_k_heads <= 0 || n_v_heads % n_k_heads != 0)
        fatal("{}: invalid head counts n_v_heads={}, n_k_heads={}", what, n_v_heads, n_k_heads);
    if (value_dim <= 0 || num_householder <= 0)
        fatal("{}: invalid value_dim {} or num_householder {}", what, value_dim, num_householder);
    if (key_dim != 16 && key_dim != 32 && key_dim != 64 && key_dim != 128)
        fatal("{}: unsupported key_dim {} (supported: 16, 32, 64, 128)", what, key_dim);
}

} // namespace

Status gdp_init() {
    static std::once_flag logged;
    std::call_once(logged, [] {
        const gpu::KernelOccupancy occ =
            gpu::kernel_occupancy(reinterpret_cast<const void*>(k_gdp_recurrent<128>), WARP_SIZE * 4);
        log_info("kernels: GDP recurrent 128-key register-state, {} blocks/SM", occ.blocks_per_sm);
    });
    return {};
}

void gdp_gates(const float* decay_logit, const float* beta_logit, const float* ssm_a, const float* dt_bias,
               float* g_out, float* beta_out, int64_t n_tokens, int64_t n_v_heads, int64_t num_householder,
               bool clamp_decay, float decay_lower_bound, cudaStream_t stream) {
    if (n_tokens <= 0)
        return;
    if (n_v_heads <= 0 || num_householder <= 0)
        fatal("gdp_gates: invalid n_v_heads={} or num_householder={}", n_v_heads, num_householder);
    if (decay_logit == nullptr || beta_logit == nullptr || ssm_a == nullptr || dt_bias == nullptr ||
        g_out == nullptr || beta_out == nullptr)
        fatal("gdp_gates: null input or output pointer");
    const int64_t n_total = n_tokens * n_v_heads * num_householder;
    const unsigned blocks = unsigned((n_total + kGdpBlockSize - 1) / kGdpBlockSize);
    k_gdp_gates<<<blocks, kGdpBlockSize, 0, stream>>>(decay_logit, beta_logit, ssm_a, dt_bias, g_out, beta_out,
                                                      n_tokens, n_v_heads, num_householder, clamp_decay,
                                                      decay_lower_bound);
    gpu::check_last_error("gdp_gates");
}

void gdp_conv_silu(const float* qkv_in, int64_t qkv_in_stride, const float* weight, float* conv_state,
                   int64_t conv_state_slot_stride, const int32_t* slot_ids, float* qkv_out, float* stash_conv_out,
                   int64_t stash_entry_stride, int64_t stash_max_width, int64_t snapshot_pos, float* snapshot_out,
                   int64_t snapshot_slot_stride, int64_t n_seqs, int64_t n_seq_tokens, int64_t conv_dim,
                   cudaStream_t stream) {
    gdn_conv_silu(qkv_in, qkv_in_stride, weight, conv_state, conv_state_slot_stride, slot_ids, qkv_out, stash_conv_out,
                  stash_entry_stride, stash_max_width, snapshot_pos, snapshot_out, snapshot_slot_stride, n_seqs,
                  n_seq_tokens, conv_dim, /*d_conv=*/4, stream);
}

void gdp_recurrent(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride, const float* v,
                   int64_t v_tok_stride, const float* g, const float* beta, float* state, int64_t state_slot_stride,
                   const int32_t* slot_ids, float* out, float* stash_state_out, int64_t stash_entry_stride,
                   int64_t stash_max_width, int64_t n_seqs, int64_t n_seq_tokens, int64_t n_v_heads,
                   int64_t n_k_heads, int64_t key_dim, int64_t value_dim, int64_t num_householder,
                   cudaStream_t stream) {
    if (n_seqs <= 0 || n_seq_tokens <= 0)
        return;
    check_gdp_args("gdp_recurrent", q, k, v, g, beta, state, slot_ids, out, n_seqs, n_seq_tokens, n_v_heads, n_k_heads,
                   key_dim, value_dim, num_householder);
    if (stash_state_out != nullptr && stash_max_width < n_seq_tokens)
        fatal("gdp_recurrent: stash_max_width {} < n_seq_tokens {}", stash_max_width, n_seq_tokens);
    const int64_t q_min = n_k_heads * key_dim;
    const int64_t k_min = n_k_heads * num_householder * key_dim;
    const int64_t v_min = n_v_heads * num_householder * value_dim;
    const int64_t q_s = q_tok_stride == 0 ? q_min : q_tok_stride;
    const int64_t k_s = k_tok_stride == 0 ? k_min : k_tok_stride;
    const int64_t v_s = v_tok_stride == 0 ? v_min : v_tok_stride;
    if (q_s < q_min || k_s < k_min || v_s < v_min)
        fatal("gdp_recurrent: invalid token strides q={}, k={}, v={}", q_s, k_s, v_s);
    switch (key_dim) {
    case 16:
        launch_gdp<16>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, stash_state_out,
                       stash_entry_stride, stash_max_width, -1, nullptr, 0, n_seqs, n_seq_tokens, n_v_heads,
                       n_k_heads, value_dim, num_householder, stream);
        break;
    case 32:
        launch_gdp<32>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, stash_state_out,
                       stash_entry_stride, stash_max_width, -1, nullptr, 0, n_seqs, n_seq_tokens, n_v_heads,
                       n_k_heads, value_dim, num_householder, stream);
        break;
    case 64:
        launch_gdp<64>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, stash_state_out,
                       stash_entry_stride, stash_max_width, -1, nullptr, 0, n_seqs, n_seq_tokens, n_v_heads,
                       n_k_heads, value_dim, num_householder, stream);
        break;
    case 128:
        launch_gdp<128>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, stash_state_out,
                        stash_entry_stride, stash_max_width, -1, nullptr, 0, n_seqs, n_seq_tokens, n_v_heads,
                        n_k_heads, value_dim, num_householder, stream);
        break;
    default:
        fatal("gdp_recurrent: unsupported key_dim {}", key_dim);
    }
}

void gdp_prefill_recurrent(const float* q, int64_t q_tok_stride, const float* k, int64_t k_tok_stride,
                           const float* v, int64_t v_tok_stride, const float* g, const float* beta, float* state,
                           int64_t state_slot_stride, const int32_t* slot_ids, float* out, int64_t snapshot_pos,
                           float* snapshot_state_out, int64_t snapshot_slot_stride, int64_t n_seqs,
                           int64_t n_seq_tokens, int64_t n_v_heads, int64_t n_k_heads, int64_t key_dim,
                           int64_t value_dim, int64_t num_householder, cudaStream_t stream) {
    if (n_seqs <= 0 || n_seq_tokens <= 0)
        return;
    check_gdp_args("gdp_prefill_recurrent", q, k, v, g, beta, state, slot_ids, out, n_seqs, n_seq_tokens, n_v_heads,
                   n_k_heads, key_dim, value_dim, num_householder);
    if (snapshot_pos != -1) {
        if (snapshot_pos <= 0 || snapshot_pos > n_seq_tokens)
            fatal("gdp_prefill_recurrent: invalid snapshot_pos {} for n_seq_tokens {} (must be -1 or in (0, T])",
                  snapshot_pos, n_seq_tokens);
        if (snapshot_state_out == nullptr)
            fatal("gdp_prefill_recurrent: snapshot_pos {} requires non-null snapshot_state_out", snapshot_pos);
    }
    const int64_t q_min = n_k_heads * key_dim;
    const int64_t k_min = n_k_heads * num_householder * key_dim;
    const int64_t v_min = n_v_heads * num_householder * value_dim;
    const int64_t q_s = q_tok_stride == 0 ? q_min : q_tok_stride;
    const int64_t k_s = k_tok_stride == 0 ? k_min : k_tok_stride;
    const int64_t v_s = v_tok_stride == 0 ? v_min : v_tok_stride;
    if (q_s < q_min || k_s < k_min || v_s < v_min)
        fatal("gdp_prefill_recurrent: invalid token strides q={}, k={}, v={}", q_s, k_s, v_s);
    const bool staged = num_householder == 3 && n_seq_tokens >= 8;
    switch (key_dim) {
    case 16:
        if (staged)
            launch_gdp_prefill_staged<16>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out,
                                          snapshot_pos, snapshot_state_out, snapshot_slot_stride, n_seqs,
                                          n_seq_tokens, n_v_heads, n_k_heads, value_dim, stream);
        else
            launch_gdp<16>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, nullptr, 0, 0,
                           snapshot_pos, snapshot_state_out, snapshot_slot_stride, n_seqs, n_seq_tokens, n_v_heads,
                           n_k_heads, value_dim, num_householder, stream);
        break;
    case 32:
        if (staged)
            launch_gdp_prefill_staged<32>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out,
                                          snapshot_pos, snapshot_state_out, snapshot_slot_stride, n_seqs,
                                          n_seq_tokens, n_v_heads, n_k_heads, value_dim, stream);
        else
            launch_gdp<32>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, nullptr, 0, 0,
                           snapshot_pos, snapshot_state_out, snapshot_slot_stride, n_seqs, n_seq_tokens, n_v_heads,
                           n_k_heads, value_dim, num_householder, stream);
        break;
    case 64:
        if (staged)
            launch_gdp_prefill_staged<64>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out,
                                          snapshot_pos, snapshot_state_out, snapshot_slot_stride, n_seqs,
                                          n_seq_tokens, n_v_heads, n_k_heads, value_dim, stream);
        else
            launch_gdp<64>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, nullptr, 0, 0,
                           snapshot_pos, snapshot_state_out, snapshot_slot_stride, n_seqs, n_seq_tokens, n_v_heads,
                           n_k_heads, value_dim, num_householder, stream);
        break;
    case 128:
        if (staged)
            launch_gdp_prefill_staged<128>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out,
                                           snapshot_pos, snapshot_state_out, snapshot_slot_stride, n_seqs,
                                           n_seq_tokens, n_v_heads, n_k_heads, value_dim, stream);
        else
            launch_gdp<128>(q, q_s, k, k_s, v, v_s, g, beta, state, state_slot_stride, slot_ids, out, nullptr, 0, 0,
                            snapshot_pos, snapshot_state_out, snapshot_slot_stride, n_seqs, n_seq_tokens, n_v_heads,
                            n_k_heads, value_dim, num_householder, stream);
        break;
    default:
        fatal("gdp_prefill_recurrent: unsupported key_dim {}", key_dim);
    }
}

} // namespace am::kernels
