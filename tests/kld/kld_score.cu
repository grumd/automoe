#include "kld_score.h"

#include "gpu/device.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <cuda_runtime.h>

namespace am::kld {
namespace {

constexpr int kBlock = 256;
constexpr size_t kMaxSharedMaskBytes = 32768; // 262144 bits = 32 KiB (fits in default 48 KiB smem)

__device__ __forceinline__ void combine_max(float& best_v, int32_t& best_i, float v, int32_t i) {
    if (v > best_v || (v == best_v && i < best_i)) {
        best_v = v;
        best_i = i;
    }
}

__global__ void kld_score_kernel(const float* __restrict__ logits,
                                 const uint8_t* __restrict__ recs,
                                 TokenScore* __restrict__ out,
                                 uint32_t* __restrict__ global_mask,
                                 int n_vocab,
                                 int k,
                                 size_t rec_bytes,
                                 size_t mask_words,
                                 bool use_shared_mask) {
    extern __shared__ uint32_t smem_mask[];
    __shared__ float s_max_v[kBlock];
    __shared__ int32_t s_max_i[kBlock];
    __shared__ int s_bad[kBlock];
    __shared__ double s_sum[kBlock];
    __shared__ double s_qrest[kBlock];
    __shared__ float s_mx;
    __shared__ int32_t s_top;
    __shared__ int s_any_bad;
    __shared__ double s_lse;
    __shared__ double s_total_sum;
    __shared__ double s_total_qrest;

    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const float* l = logits + int64_t(row) * int64_t(n_vocab);
    const uint8_t* r = recs + size_t(row) * rec_bytes;
    int32_t next = 0;
    memcpy(&next, r, 4);
    const auto* ids = reinterpret_cast<const int32_t*>(r + 4);
    const auto* lp = reinterpret_cast<const float*>(r + 4 + 4 * size_t(k));

    uint32_t* mask = use_shared_mask ? smem_mask : (global_mask + size_t(row) * mask_words);

    // 1. Zero bitmask and mark the reference top-k indices.
    for (size_t i = size_t(tid); i < mask_words; i += size_t(kBlock))
        mask[i] = 0u;
    __syncthreads();
    for (int i = tid; i < k; i += kBlock) {
        const int32_t id = ids[i];
        atomicOr(&mask[size_t(id) >> 5], 1u << (uint32_t(id) & 31u));
    }

    // 2. Find max logit (tie-break lower index) and verify finiteness.
    float local_max = -INFINITY;
    int32_t local_top = n_vocab;
    int local_bad = 0;
    for (int j = tid; j < n_vocab; j += kBlock) {
        const float v = l[j];
        if (!isfinite(v)) {
            local_bad = 1;
        } else {
            combine_max(local_max, local_top, v, int32_t(j));
        }
    }
    s_max_v[tid] = local_max;
    s_max_i[tid] = local_top;
    s_bad[tid] = local_bad;
    __syncthreads();

    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (tid < s) {
            combine_max(s_max_v[tid], s_max_i[tid], s_max_v[tid + s], s_max_i[tid + s]);
            s_bad[tid] |= s_bad[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_mx = s_max_v[0];
        s_top = s_max_i[0];
        s_any_bad = s_bad[0];
    }
    __syncthreads();

    if (s_any_bad != 0) {
        if (tid == 0) {
            out[row] = TokenScore{.kld = 0.0, .nll = 0.0, .same_top = 0, .bad_logits = 1};
        }
        return;
    }

    // 3. Sum exp(l[j] - mx) over full vocab and over complement of top-k mask in fp64.
    const float mx = s_mx;
    double local_sum = 0.0;
    double local_qrest = 0.0;
    for (int j = tid; j < n_vocab; j += kBlock) {
        const double e = exp(double(l[j] - mx));
        local_sum += e;
        const bool in_topk = (mask[size_t(j) >> 5] & (1u << (uint32_t(j) & 31u))) != 0u;
        if (!in_topk)
            local_qrest += e;
    }
    s_sum[tid] = local_sum;
    s_qrest[tid] = local_qrest;
    __syncthreads();

    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_qrest[tid] += s_qrest[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_total_sum = s_sum[0];
        s_total_qrest = s_qrest[0];
        s_lse = double(s_mx) + log(s_total_sum);
    }
    __syncthreads();

    // 4. Accumulate KLD over the top-k reference entries in fp64.
    const double lse = s_lse;
    double local_kld = 0.0;
    for (int i = tid; i < k; i += kBlock) {
        const double logp = double(lp[i]);
        const double logq = double(l[ids[i]]) - lse;
        local_kld += exp(logp) * (logp - logq);
    }
    s_sum[tid] = local_kld;
    __syncthreads();

    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (tid < s)
            s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        double kld = s_sum[0];
        const double q_rest = fmax(s_total_qrest / s_total_sum, DBL_MIN);
        const double p_rest = exp(double(lp[k]));
        if (p_rest > 0.0)
            kld += p_rest * (log(p_rest) - log(q_rest));
        const double nll = lse - double(l[next]);
        out[row] = TokenScore{
            .kld = kld,
            .nll = nll,
            .same_top = uint8_t(s_top == ids[0] ? 1 : 0),
            .bad_logits = 0,
        };
    }
}

} // namespace

Result<GpuKldScorer> GpuKldScorer::create(int device, int max_batch, int n_vocab, int k, size_t rec_bytes) {
    if (max_batch <= 0 || n_vocab <= 0 || k <= 0 || k > n_vocab)
        return make_error("GpuKldScorer::create: invalid args (max_batch={}, n_vocab={}, k={})",
                          max_batch, n_vocab, k);
    if (rec_bytes == 0)
        rec_bytes = 8 + 8 * size_t(k);
    if (rec_bytes != 8 + 8 * size_t(k) && rec_bytes != 12 + 8 * size_t(k))
        return make_error("GpuKldScorer::create: invalid rec_bytes {}", rec_bytes);
    GpuKldScorer s;
    s.device_ = device;
    s.max_batch_ = max_batch;
    s.n_vocab_ = n_vocab;
    s.k_ = k;
    s.rec_bytes_ = rec_bytes;
    s.mask_words_ = (size_t(n_vocab) + 31u) / 32u;
    const size_t mask_bytes = s.mask_words_ * sizeof(uint32_t);
    s.use_shared_mask_ = (mask_bytes <= kMaxSharedMaskBytes);

    gpu::set_device(device);
    const size_t recs_bytes = size_t(max_batch) * s.rec_bytes_;
    const size_t out_bytes = size_t(max_batch) * sizeof(TokenScore);
    AM_TRY(gpu::DeviceBuffer d_recs, gpu::DeviceBuffer::create(device, recs_bytes));
    AM_TRY(gpu::DeviceBuffer d_out, gpu::DeviceBuffer::create(device, out_bytes));
    s.d_recs_.emplace(std::move(d_recs));
    s.d_out_.emplace(std::move(d_out));
    if (!s.use_shared_mask_) {
        AM_TRY(gpu::DeviceBuffer d_mask, gpu::DeviceBuffer::create(device, size_t(max_batch) * mask_bytes));
        s.d_mask_.emplace(std::move(d_mask));
    }
    AM_TRY(gpu::PinnedBuffer h_recs, gpu::PinnedBuffer::create(recs_bytes));
    AM_TRY(gpu::PinnedBuffer h_out, gpu::PinnedBuffer::create(out_bytes));
    s.h_recs_.emplace(std::move(h_recs));
    s.h_out_.emplace(std::move(h_out));
    return Result<GpuKldScorer>(std::move(s));
}

Result<void> GpuKldScorer::score(const float* d_logits, int n_score, const uint8_t* h_recs,
                                 std::vector<TokenScore>& out, cudaStream_t stream) {
    if (n_score < 0 || n_score > max_batch_)
        return make_error("GpuKldScorer::score: n_score {} out of range [0, {}]", n_score, max_batch_);
    out.resize(size_t(n_score));
    if (n_score == 0)
        return {};
    if (d_logits == nullptr || h_recs == nullptr)
        return make_error("GpuKldScorer::score: null pointer");

    gpu::set_device(device_);
    const size_t recs_bytes = size_t(n_score) * rec_bytes_;
    const size_t out_bytes = size_t(n_score) * sizeof(TokenScore);
    std::memcpy(h_recs_->host(), h_recs, recs_bytes);
    gpu::copy_async(d_recs_->data(), h_recs_->host(), recs_bytes, stream);

    const size_t smem_bytes = use_shared_mask_ ? (mask_words_ * sizeof(uint32_t)) : 0;
    auto* d_mask = use_shared_mask_ ? nullptr : static_cast<uint32_t*>(d_mask_->data());
    kld_score_kernel<<<dim3(uint32_t(n_score)), dim3(kBlock), smem_bytes, stream>>>(
        d_logits,
        static_cast<const uint8_t*>(d_recs_->data()),
        static_cast<TokenScore*>(d_out_->data()),
        d_mask,
        n_vocab_,
        k_,
        rec_bytes_,
        mask_words_,
        use_shared_mask_);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        return make_error("kld_score_kernel launch failed: {}", cudaGetErrorString(err));

    gpu::copy_async(h_out_->host(), d_out_->data(), out_bytes, stream);
    const cudaError_t sync_err = cudaStreamSynchronize(stream);
    if (sync_err != cudaSuccess)
        return make_error("GpuKldScorer::score sync failed: {}", cudaGetErrorString(sync_err));
    std::memcpy(out.data(), h_out_->host(), out_bytes);
    return {};
}

} // namespace am::kld
