#pragma once

#include "model/model.h"

#include <cstddef>
#include <cstdint>
#include <driver_types.h>
#include <span>
#include <vector>

namespace am {

// One sequence's draft proposal for a speculative verify round.
struct DraftProposal {
    int seq_id = -1;
    std::vector<int32_t> tokens;
    int gated = 0; // drafts dropped because their proposal probability fell below threshold
    // Optional candidate distributions (mapped-pinned host memory, row-major [tokens.size(), n_cand]).
    const int32_t* cand_ids = nullptr;
    const float* cand_q = nullptr;
    int n_cand = 0;
};

struct DraftBatch {
    std::vector<DraftProposal> proposals;
};

// Per-step services passed to Drafter hooks (built by the engine for the current step).
struct DraftContext {
    std::span<const ModelRuntime> runtimes;
    cudaStream_t stream = nullptr;
    int64_t step_start_pos = 0;
    int n_step_tokens = 0;
};

// Model-agnostic speculative drafter contract (MTP, DFlash2, N-gram).
class Drafter {
public:
    virtual ~Drafter() = default;

    virtual int max_draft_tokens() const = 0;
    virtual size_t fixed_vram_bytes(int rank) const {
        (void)rank;
        return 0;
    }

    virtual void on_admit(int seq_id, std::span<const int32_t> prompt) = 0;
    virtual void on_finish(int seq_id) = 0;
    virtual void on_prefill(int seq_id, const StepPlan& plan, const DraftContext& ctx) = 0;
    virtual DraftBatch propose(std::span<const int> seq_ids, const DraftContext& ctx) = 0;
    virtual void on_verify_commit(std::span<const int> seq_ids, const int32_t* accepted_dev,
                                  const DraftContext& ctx) = 0;
};

} // namespace am
