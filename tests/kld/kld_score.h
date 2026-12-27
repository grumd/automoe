#pragma once

#include "base/result.h"
#include "gpu/memory.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>
#include <optional>
#include <vector>

namespace am::kld {

struct TokenScore {
    double kld = 0.0;
    double nll = 0.0;
    uint8_t same_top = 0;
    uint8_t bad_logits = 0;
};

// GPU-accelerated KLD scorer matching automoe_kld's exact fp64 reference math.
// Holds reusable staging buffers so scoring chunks does not reallocate per step.
class GpuKldScorer {
public:
    static Result<GpuKldScorer> create(int device, int max_batch, int n_vocab, int k, size_t rec_bytes = 0);

    // Scores `n_score` consecutive rows at `d_logits` ([n_score, n_vocab] float on device) against packed
    // automoe-kld records (`rec_bytes = 8 + 8 * k`: int32 next, int32 ids[k], float logp[k], float log_rest;
    // optional trailing float target_lp -> 12 + 8 * k).
    // Writes `n_score` entries into `out` and synchronizes on `stream`.
    Result<void> score(const float* d_logits, int n_score, const uint8_t* h_recs,
                       std::vector<TokenScore>& out, cudaStream_t stream);

    int max_batch() const { return max_batch_; }
    size_t rec_bytes() const { return rec_bytes_; }

private:
    GpuKldScorer() = default;

    int device_ = 0;
    int max_batch_ = 0;
    int n_vocab_ = 0;
    int k_ = 0;
    size_t rec_bytes_ = 0;
    size_t mask_words_ = 0;
    bool use_shared_mask_ = true;

    std::optional<gpu::DeviceBuffer> d_recs_;
    std::optional<gpu::DeviceBuffer> d_out_;
    std::optional<gpu::DeviceBuffer> d_mask_; // allocated only when mask exceeds 32 KiB shared memory
    std::optional<gpu::PinnedBuffer> h_recs_;
    std::optional<gpu::PinnedBuffer> h_out_;
};

} // namespace am::kld
