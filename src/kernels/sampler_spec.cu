#include "kernels/sampler_internal.cuh"

namespace am::kernels {

using namespace sampler_detail;

namespace {

__global__ void k_spec_finalize(int64_t n_seqs, int64_t W, const int32_t* __restrict__ draft_ids,
                                const int32_t* __restrict__ row_accepted, const int32_t* __restrict__ row_bonus,
                                int32_t* __restrict__ out_tokens, int32_t* __restrict__ out_n_accepted) {
    const int64_t seq = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (seq >= n_seqs)
        return;
    int64_t acc = 0;
    while (acc < W - 1 && row_accepted[seq * W + acc] != 0) {
        out_tokens[seq * W + acc] = draft_ids[seq * (W - 1) + acc];
        ++acc;
    }
    out_tokens[seq * W + acc] = row_bonus[seq * W + acc];
    out_n_accepted[seq] = int32_t(acc + 1);
}

// Block verification (arXiv 2403.10444, Algorithm 2; SGLang's speculative_sampling_classic_kernel with
// BLOCK_VERIFICATION). With g = W - 1 drafts d_i, their proposal q_i and the target P_i of row i:
//   r_0 = 1, r_i = min(1, r_{i-1} P_{i-1}(d_{i-1}) / q_{i-1}(d_{i-1}))
//   h_i = m_i / (m_i + 1 - r_i), m_i = sum_x max(0, r_i P_i(x) - q_i(x)) for i < g; h_g = r_g
// and the longest prefix i with coin_i < h_i is accepted (tau = 0 if none). Row tau then draws from
// normalize(max(0, r_tau P_tau - q_tau)), or from P_g when every draft is accepted. q is sparse (the candidate
// rows), so m_i = r_i - sum_c min(r_i P_i(c), q_i(c)). Writes the accepted drafts, L = tau + 1, and the draw scale
// of each row (r_tau on row tau, -1 elsewhere). coin_i is the token-wise accept coin of draft i - 1.
__global__ void k_block_verify(int64_t n_seqs, int64_t W, const SamplingParams* __restrict__ params,
                               const int32_t* __restrict__ draft_ids, const int32_t* __restrict__ cand_ids,
                               const float* __restrict__ cand_q, int64_t n_cand, const float* __restrict__ block_pc,
                               float* __restrict__ block_scale, int32_t* __restrict__ out_tokens,
                               int32_t* __restrict__ out_n_accepted) {
    const int64_t seq = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (seq >= n_seqs)
        return;
    const SamplingParams p = params[seq];
    const int64_t g = W - 1;
    float prefix[kMaxBlockDrafts + 1];
    prefix[0] = 1.0f;
    for (int64_t i = 1; i <= g; ++i) {
        const int64_t base = (seq * g + (i - 1)) * n_cand;
        const int32_t d = draft_ids[seq * g + (i - 1)];
        float pd = 0.0f, qd = 0.0f;
        for (int64_t c = 0; c < n_cand; ++c) {
            if (cand_ids[base + c] == d) {
                pd = block_pc[base + c];
                qd = cand_q[base + c];
                break;
            }
        }
        prefix[i] = (qd > 0.0f && qd <= 1.0f) ? fminf(prefix[i - 1] * pd / qd, 1.0f) : 0.0f;
    }
    int64_t tau = 0;
    for (int64_t i = g; i >= 1; --i) {
        const float ri = prefix[i];
        const float coin = uniform_open_01(p.seed, p.step + uint64_t(i - 1));
        if (!(coin < ri)) // h_i <= r_i
            continue;
        float h = ri;
        if (i < g && ri > 0.0f && ri < 1.0f) {
            const int64_t base = (seq * g + i) * n_cand;
            float overlap = 0.0f;
            for (int64_t c = 0; c < n_cand; ++c)
                if (cand_ids[base + c] >= 0)
                    overlap += fminf(ri * block_pc[base + c], cand_q[base + c]);
            const float mass = fmaxf(ri - overlap, 0.0f);
            h = mass / (mass + 1.0f - ri);
        }
        if (coin < h) {
            tau = i;
            break;
        }
    }
    for (int64_t k = 0; k < tau; ++k)
        out_tokens[seq * W + k] = draft_ids[seq * g + k];
    for (int64_t k = 0; k < W; ++k)
        block_scale[seq * W + k] = k == tau ? (tau < g ? prefix[tau] : 1.0f) : -1.0f;
    out_n_accepted[seq] = int32_t(tau + 1);
}

} // namespace

size_t draft_sample_workspace_bytes(int64_t n_seqs, int64_t n_vocab) {
    return sample_workspace_bytes(n_seqs, n_vocab);
}


void sample_draft(const float* logits, int64_t n_seqs, int64_t n_vocab, const SamplingParams* params_dev,
                  int32_t* out_ids, float* out_p, int32_t* cand_ids, float* cand_q, int n_cand, void* workspace,
                  size_t workspace_bytes, cudaStream_t stream) {
    if (n_seqs <= 0)
        return;
    if (n_vocab <= 0)
        fatal("sample_draft: n_vocab {} must be > 0", n_vocab);
    if (n_cand < 1 || n_cand > kDraftCandidates)
        fatal("sample_draft: n_cand {} outside [1, {}]", n_cand, kDraftCandidates);
    if (cand_ids == nullptr || cand_q == nullptr)
        fatal("sample_draft: candidate outputs must be non-null");
    const size_t need = draft_sample_workspace_bytes(n_seqs, n_vocab);
    if (workspace_bytes < need || (need > 0 && workspace == nullptr))
        fatal("sample_draft: workspace {} bytes < required {}", workspace_bytes, need);

    const size_t arr_bytes = per_seq_array_bytes(n_vocab);
    k_sample_tokens<SampleMode::kDraft><<<unsigned(n_seqs), kBlockThreads, 0, stream>>>(
        logits, n_vocab, params_dev, out_ids, out_p, static_cast<uint8_t*>(workspace), arr_bytes, 1, nullptr, nullptr,
        cand_ids, cand_q, n_cand, nullptr, nullptr);
    gpu::check_last_error("sample_draft");
}


size_t speculative_accept_workspace_bytes(int64_t n_seqs, int64_t W, int64_t n_vocab) {
    if (n_seqs <= 0 || W <= 0 || n_vocab <= 0)
        return 0;
    const int64_t rows = n_seqs * W;
    const size_t meta = align_up(size_t(rows) * sizeof(int32_t), kWsAlign);
    // Block verification: the per-candidate target probabilities and the per-row draw scale.
    const size_t pc = align_up(size_t(rows) * size_t(kDraftCandidates) * sizeof(float), kWsAlign);
    const size_t scale = align_up(size_t(rows) * sizeof(float), kWsAlign);
    return sample_workspace_bytes(rows, n_vocab) + 2 * meta + pc + scale;
}

void speculative_accept(const float* logits, int64_t n_seqs, int64_t W, int64_t n_vocab,
                        const SamplingParams* params_dev, const int32_t* draft_ids_dev, int32_t* cand_ids_dev,
                        float* cand_q_dev, int64_t n_cand, int32_t* out_tokens_dev, int32_t* out_n_accepted_dev,
                        void* workspace, size_t workspace_bytes, cudaStream_t stream, bool block_verify) {
    if (n_seqs <= 0)
        return;
    if (W <= 0 || n_vocab <= 0)
        fatal("speculative_accept: invalid W={} n_vocab={}", W, n_vocab);
    if (block_verify && W - 1 > kMaxBlockDrafts)
        fatal("speculative_accept: block verification takes at most {} drafts, got {}", kMaxBlockDrafts, W - 1);
    if (cand_ids_dev == nullptr || cand_q_dev == nullptr)
        fatal("speculative_accept: candidate ids and probabilities are required");
    if (n_cand < 1 || n_cand > kDraftCandidates)
        fatal("speculative_accept: n_cand {} outside [1, {}]", n_cand, kDraftCandidates);
    const size_t need = speculative_accept_workspace_bytes(n_seqs, W, n_vocab);
    if (workspace_bytes < need || (need > 0 && workspace == nullptr))
        fatal("speculative_accept: workspace {} bytes < required {}", workspace_bytes, need);

    const int64_t rows = n_seqs * W;
    const size_t sample_ws = sample_workspace_bytes(rows, n_vocab);
    const size_t meta = align_up(size_t(rows) * sizeof(int32_t), kWsAlign);
    auto* ws_bytes = static_cast<uint8_t*>(workspace);
    auto* row_accepted = reinterpret_cast<int32_t*>(ws_bytes + sample_ws);
    auto* row_bonus = reinterpret_cast<int32_t*>(ws_bytes + sample_ws + meta);

    const size_t arr_bytes = per_seq_array_bytes(n_vocab);
    if (block_verify && W > 1) {
        auto* block_pc = reinterpret_cast<float*>(ws_bytes + sample_ws + 2 * meta);
        auto* block_scale = reinterpret_cast<float*>(
            ws_bytes + sample_ws + 2 * meta + align_up(size_t(rows) * size_t(kDraftCandidates) * sizeof(float), kWsAlign));
        k_sample_tokens<SampleMode::kSpec><<<unsigned(rows), kBlockThreads, 0, stream>>>(
            logits, n_vocab, params_dev, row_bonus, nullptr, ws_bytes, arr_bytes, W, draft_ids_dev, row_accepted,
            cand_ids_dev, cand_q_dev, n_cand, block_pc, nullptr);
        gpu::check_last_error("speculative_accept(block stats)");
        const unsigned bt = unsigned(n_seqs < 32 ? 32 : (n_seqs < 256 ? n_seqs : 256));
        k_block_verify<<<unsigned((n_seqs + bt - 1) / bt), bt, 0, stream>>>(n_seqs, W, params_dev, draft_ids_dev,
                                                                           cand_ids_dev, cand_q_dev, n_cand, block_pc,
                                                                           block_scale, out_tokens_dev,
                                                                           out_n_accepted_dev);
        gpu::check_last_error("speculative_accept(block verify)");
        // The chosen row of each sequence draws straight into its out_tokens slot (row index seq * W + tau).
        k_sample_tokens<SampleMode::kSpec><<<unsigned(rows), kBlockThreads, 0, stream>>>(
            logits, n_vocab, params_dev, out_tokens_dev, nullptr, ws_bytes, arr_bytes, W, draft_ids_dev, row_accepted,
            cand_ids_dev, cand_q_dev, n_cand, nullptr, block_scale);
        gpu::check_last_error("speculative_accept(block draw)");
        return;
    }
    k_sample_tokens<SampleMode::kSpec>
        <<<unsigned(rows), kBlockThreads, 0, stream>>>(logits, n_vocab, params_dev, row_bonus, nullptr, ws_bytes,
                                                       arr_bytes, W, draft_ids_dev, row_accepted, cand_ids_dev,
                                                       cand_q_dev, n_cand, nullptr, nullptr);
    gpu::check_last_error("speculative_accept(sample)");

    const unsigned threads = unsigned(n_seqs < 32 ? 32 : (n_seqs < 256 ? n_seqs : 256));
    const unsigned blocks = unsigned((n_seqs + threads - 1) / threads);
    k_spec_finalize<<<blocks, threads, 0, stream>>>(n_seqs, W, draft_ids_dev, row_accepted, row_bonus, out_tokens_dev,
                                                    out_n_accepted_dev);
    gpu::check_last_error("speculative_accept(finalize)");
}

} // namespace am::kernels
