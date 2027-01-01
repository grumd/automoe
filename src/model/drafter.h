#pragma once

// The speculative drafter seam: a family (or the engine) proposes draft tokens for one sequence, the engine verifies
// them in one target step, and every drafter follows the target steps it did or did not draft.

#include "base/result.h"
#include "gguf/gguf.h"
#include "gpu/stream.h"
#include "kernels/sampler.h"
#include "model/model.h"
#include "runtime/tp_comm.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace am {

class Drafter;

// One drafter the user asked for (--spec). The engine builds kind "ngram"; the model family's loader builds every
// other kind and rejects kinds it does not provide.
struct DraftConfig {
    std::string kind;
    int n_max = 0;                    // drafts per round
    float p_min = 0.0f;               // drop a draft whose proposal probability is below this (0 = off)
    const GgufModel* model = nullptr; // the drafter's own weights, when it has them; must outlive the Engine
};

// How the verify step accepts drafts: a chain of single tokens, or a block whose rows carry candidate sets.
// Fixed when the verify graphs are captured, so every drafter of one engine must agree.
enum class VerifyMode { Chain, Block };

// Read once right after load, before the engine allocates anything.
struct DraftRequirements {
    int max_drafts = 0;              // drafts per round; verify window = max_drafts + 1
    VerifyMode verify = VerifyMode::Chain;
    int min_logit_rows = 0;          // target LM-head rows one propose() projects through the fixed logits buffer
    size_t peer_broadcast_bytes = 0; // TP: bytes of the TpComm rank 0 -> rank 1 broadcast slot
};

// Fixed VRAM sizing, before the sequence-cap fit measures what is left.
struct DraftCapacity {
    int max_seqs = 0;           // maximum parallel sequences
    int max_prefill_tokens = 0; // the largest prefill chunk a TargetStep may report
};

// After the streams exist, before warm-up.
struct BoundTarget {
    std::span<gpu::Stream* const> streams = {}; // per TP rank: the engine's step stream
    const TpComm* tp = nullptr;
    int max_seqs = 0;           // draft slots are [0, max_seqs)
    int max_step_tokens = 0;    // token limit of the fixed decode step buffers
    bool shared_rounds = false; // another drafter may supply rounds this one did not draft
};

enum class WarmPhase { Prefill, Decode };

struct WarmInputs {
    std::span<const int32_t> tokens = {};   // zeros, at least max_tokens
    int max_tokens = 0;                // the warm prefill chunk (Prefill) or 1 (Decode)
    KvPageTables kv_pages = {};             // mapped warm-up pages, every table
};

// One served target step over a sequence holding a draft slot. A verify step is delivered twice: Accepted as soon as
// L is known, while the other ranks still commit and the rejected tail pages are still mapped (work that reads only
// rank 0's step outputs goes here, overlapping that commit), then Verify once the step is fully committed.
struct TargetStep {
    enum class Kind { Prefill, Decode, Accepted, Verify };
    Kind kind = Kind::Decode;
    int seq = -1; // draft slot
    int state_slot = -1;
    int64_t cell = 0;                  // first cell: prefill start, decode n_done, verify C
    int64_t pos = 0;                   // temporal position of `cell`
    int n_tokens = 0;                  // chunk length, 1, or W
    int row = 0;                       // decode: this sequence's row in the step
    int batch_rows = 1;                // decode: sequences in the step
    int n_accepted = 0;                // accepted / verify: committed L in [1, W]
    std::span<const int32_t> drafts = {};   // verify: the window's drafts
    const Drafter* source = nullptr;   // verify: who drafted them
    std::span<const int32_t> tokens = {};   // prompt + generated so far
    KvPageTables kv_pages = {};             // verify: after the rejected tail pages were released
    const StepPlan* plan = nullptr;    // prefill: the chunk's plan
    std::span<const ModelRuntime> rts = {}; // per rank: no doorbell (step_seq 0), no verify scratch
};

struct DraftQuery {
    int seq = -1;
    int state_slot = -1;
    int64_t n_done = 0;
    int64_t next_pos = 0;
    int max_k = 0;                   // drafts the round may hold (generation and context left)
    std::span<const int32_t> tokens = {}; // prompt + generated so far; tokens[n_done] is the next input
    kernels::SamplingParams sampling{};
    std::span<const ModelRuntime> rts = {}; // per rank: no doorbell (step_seq 0), no verify scratch
    // Maps KV pages for cells [0, end) and returns the sequence's page tables, or an empty span when VRAM is short
    // (the drafter then skips the round). A drafter that writes target KV while drafting calls it first.
    std::function<KvPageTables(int64_t end)> map_cells = {};
};

// The engine's pinned verify staging. A proposal writes its rows [0, n) here; the verify step uploads them.
struct DraftStaging {
    int32_t* tokens = nullptr;   // [max drafts]
    int32_t* cand_ids = nullptr; // [max drafts][n_cand], -1 pads
    float* cand_q = nullptr;     // [max drafts][n_cand]
    int n_cand = 0;
};

// Stages draft `j`: its token and the first min(src_cand, n_cand) proposal candidates, then -1 / 0 pads.
inline void stage_draft(const DraftStaging& st, int j, int32_t token, const int32_t* ids, const float* q,
                        int src_cand) {
    const size_t row = size_t(j) * size_t(st.n_cand);
    const int n = std::min(src_cand, st.n_cand);
    st.tokens[j] = token;
    std::copy_n(ids, n, st.cand_ids + row);
    std::copy_n(q, n, st.cand_q + row);
    std::fill(st.cand_ids + row + size_t(n), st.cand_ids + row + size_t(st.n_cand), -1);
    std::fill(st.cand_q + row + size_t(n), st.cand_q + row + size_t(st.n_cand), 0.0f);
}

// Stages a point-mass draft: q is one-hot on its token.
inline void stage_one_hot(const DraftStaging& st, int j, int32_t token) {
    const float one = 1.0f;
    stage_draft(st, j, token, &token, &one, 1);
}

// What one propose() did; the outcome feeds the stats.
enum class DraftOutcome { None, Proposed, NotReady, Failed, Gated };

struct Proposal {
    int n = 0;
    DraftOutcome outcome = DraftOutcome::None;
};

class Drafter {
public:
    virtual ~Drafter() = default;
    virtual std::string_view name() const = 0;   // static storage: logs and stats
    virtual std::string config_text() const = 0; // its settings on the startup line, e.g. "k=2"
    virtual DraftRequirements requirements() const = 0;
    // Fixed VRAM the drafter allocates up front; returns the bytes.
    virtual Result<size_t> reserve_fixed(const DraftCapacity& cap) {
        (void)cap;
        return size_t(0);
    }
    virtual Status bind(const BoundTarget& target) = 0;
    virtual Status warm_up(WarmPhase phase, const WarmInputs& in, std::span<const ModelRuntime> rts) {
        (void)phase;
        (void)in;
        (void)rts;
        return {};
    }
    // A sequence takes draft slot `seq`; its first `cached_cells` cells came from the prefix cache.
    virtual Status on_admit(int seq, int64_t cached_cells) = 0;
    virtual Status on_target_step(const TargetStep& step) = 0;
    // Batched step notification (defaults to per-sequence on_target_step).
    virtual Status on_target_step_batch(std::span<const TargetStep> steps) {
        for (const TargetStep& s : steps)
            AM_CHECK(on_target_step(s));
        return {};
    }
    // Whether this drafter can propose and track state for batched verify steps (n_seqs > 1).
    virtual bool supports_batched_propose() const { return false; }
    // Writes rows [0, n) of the staging.
    virtual Proposal propose(const DraftQuery& query, const DraftStaging& staging) = 0;
    // Batched proposal over multiple sequences (defaults to per-sequence propose).
    virtual void propose_batch(std::span<const DraftQuery> queries, std::span<const DraftStaging> stagings,
                               std::span<Proposal> out) {
        for (size_t i = 0; i < queries.size(); ++i)
            out[i] = propose(queries[i], stagings[i]);
    }
    virtual void on_finish(int seq) = 0;
};

} // namespace am
