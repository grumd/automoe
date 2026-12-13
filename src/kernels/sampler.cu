#include "kernels/sampler_internal.cuh"

namespace am::kernels {

using namespace sampler_detail;

namespace {

__launch_bounds__(kBlockThreads, 1) __global__
    void k_sample_greedy(const float* __restrict__ logits, int64_t n_vocab, int32_t* __restrict__ out_ids) {
    __shared__ float s_vals[kNumWarps];
    __shared__ int32_t s_ids[kNumWarps];

    const int64_t seq = int64_t(blockIdx.x);
    const float* row = logits + seq * n_vocab;
    const MaxPair best = block_argmax(row, n_vocab, s_vals, s_ids);
    if (threadIdx.x == 0)
        out_ids[seq] = best.id;
}


} // namespace

size_t sample_workspace_bytes(int64_t n_seqs, int64_t n_vocab) {
    if (n_seqs <= 0 || n_vocab <= 0)
        return 0;
    return size_t(n_seqs) * 4 * per_seq_array_bytes(n_vocab);
}


void sample_tokens(const float* logits, int64_t n_seqs, int64_t n_vocab, const SamplingParams* params_dev,
                   int32_t* out_ids, void* workspace, size_t workspace_bytes, cudaStream_t stream) {
    if (n_seqs <= 0)
        return;
    if (n_vocab <= 0)
        fatal("sample_tokens: n_vocab {} must be > 0", n_vocab);
    const size_t need = sample_workspace_bytes(n_seqs, n_vocab);
    if (workspace_bytes < need || (need > 0 && workspace == nullptr))
        fatal("sample_tokens: workspace {} bytes < required {}", workspace_bytes, need);

    const size_t arr_bytes = per_seq_array_bytes(n_vocab);
    k_sample_tokens<SampleMode::kPlain><<<unsigned(n_seqs), kBlockThreads, 0, stream>>>(
        logits, n_vocab, params_dev, out_ids, nullptr, static_cast<uint8_t*>(workspace), arr_bytes, 1, nullptr, nullptr,
        nullptr, nullptr, 0, nullptr, nullptr);
    gpu::check_last_error("sample_tokens");
}


void sample_greedy(const float* logits, int64_t n_seqs, int64_t n_vocab, int32_t* out_ids, cudaStream_t stream) {
    if (n_seqs <= 0)
        return;
    if (n_vocab <= 0)
        fatal("sample_greedy: n_vocab {} must be > 0", n_vocab);

    k_sample_greedy<<<unsigned(n_seqs), kBlockThreads, 0, stream>>>(logits, n_vocab, out_ids);
    gpu::check_last_error("sample_greedy");
}


} // namespace am::kernels
