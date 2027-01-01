#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "gpu/memory.h"
#include "model/sequence_view.h"
#include "model/vision_encoder.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"
#include "runtime/tp_comm.h"
#include "runtime/state_slots.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <driver_types.h>
#include <span>
#include <string>
#include <vector>

namespace am {

// Default sampling parameters advertised by a model (e.g. from GGUF general.sampling.* metadata).
struct SamplingDefaults {
    float temperature = 0.8f;
    int32_t top_k = 40;
    float top_p = 0.95f;
    float min_p = 0.05f;
};

// Reads general.sampling.* overrides from GGUF metadata, falling back to SamplingDefaults defaults.
inline SamplingDefaults sampling_defaults_from_gguf(const GgufModel& model) {
    SamplingDefaults d;
    const auto real = [&](const char* key, float& dst) {
        if (model.has(key))
            if (const Result<double> v = model.f64(key); v)
                dst = float(v.value());
    };
    real("general.sampling.temp", d.temperature);
    real("general.sampling.top_p", d.top_p);
    real("general.sampling.min_p", d.min_p);
    if (model.has("general.sampling.top_k"))
        if (const Result<int64_t> v = model.i64("general.sampling.top_k"); v)
            d.top_k = int32_t(v.value());
    return d;
}

// One image's embeddings in a prompt: prompt cell cells[i] receives row i of embeddings[rank] (row-major
// [cells.size(), n_embd]). Cells are prompt cell indices in increasing order and need not be contiguous (row-break
// tokens can sit between image rows). A prefill chunk copies only the rows whose cells it contains. In TP=2, the
// engine encodes across both ranks so each rank holds its own local copy.
struct ImageSlice {
    std::span<const int32_t> cells;
    std::array<const float*, 2> embeddings{};
};

// One page table per ModelSpec::kv table: kv_pages[t][i] is the page of table t that holds cells [i * page_tokens,
// (i + 1) * page_tokens), so cell c of table t lives in page kv_pages[t][c / page_tokens].
using KvPageTables = std::span<const std::span<const int32_t>>;

// One sequence's part of a step. Decode steps have n_tokens = 1 (or W when verifying a draft);
// a prefill chunk is one sequence with many tokens.
struct SeqSlice {
    int state_slot = 0;  // StateSlots index
    int first_token = 0; // into StepPlan::tokens
    int n_tokens = 0;
    // start_pos is the temporal position of the first token; start_tok is its KV cell. Text has cell == position.
    // An image's N cells share one temporal position, so only the KV cell fixes pages, indexer pool membership and
    // per-cell model inputs. start_tok < 0 means start_pos, which is what every text-only plan uses.
    int64_t start_pos = 0;
    int64_t start_tok = -1;
    // Optional per-cell 4-tuples (t, y, x, z), AoS: token j's section s is positions[4 * j + s]. Empty means text,
    // where all four sections are start_pos + j.
    std::span<const int32_t> positions{};
    KvPageTables kv_pages; // every table's pages covering [0, start_tok + n_tokens)
    // The sequence's history, for inputs the model derives from earlier cells (e.g. n-gram predecessors or a block's
    // first position). Null = no history: earlier tokens are missing and earlier cells' positions unknown.
    const SequenceView* seq = nullptr;
    // Prefill only (prefix cache): the recurrent state after the cells before snapshot_tok also goes to snapshot_slot.
    // One sequence per step, with snapshot_tok - start_tok in (0, n_tokens]. -1 when unused.
    int snapshot_slot = -1;
    int64_t snapshot_tok = -1;
    // Image embeddings to splice over this slice's token embeddings after the token-embedding gather (prefill only).
    // Each slice's cells are prompt cells; empty for text.
    std::span<const ImageSlice> images{};
};

struct StepPlan {
    std::span<const int32_t> tokens;
    std::vector<SeqSlice> seqs;
    bool all_logits = false; // logits for every token (parity tests), else for each sequence's last token
};

// What fixes a step's launch configuration. enqueue() reads everything else (tokens, positions, slots, pages, model
// inputs) from the staging prepare() wrote, so one capture of a shape replays for every step that fits it.
struct StepShape {
    int n_seqs = 0;
    int n_seq_tokens = 0;
    int64_t max_context = 0; // bound for context-sized launches: at least every sequence's cell context
    bool all_logits = false;
    int snapshot_slot = -1;       // the staged prefill's snapshot slot (SeqSlice), -1 for none and in decode graphs
    int64_t snapshot_tokens = -1; // the snapshot cell offset into the step
    // Trailing so old aggregate initializers keep working. position_table: the step staged per-cell 4-tuples.
    bool position_table = false;
    int64_t max_position = 0; // exclusive bound of the staged positions, for int32 validation only
    // Which model-defined host staging prepare() filled. 0 is the fixed set captured graphs read; only a step that
    // consumed a prefetch() may report another, and such a step runs eagerly on this shape.
    int staging_set = 0;
};

// The largest step forward() will be given. reserve() sizes every step buffer for it once, so forward() never
// allocates; a step beyond these limits fails.
struct StepLimits {
    int max_tokens = 0;      // tokens in one step
    int max_seqs = 0;        // sequences in one step
    int64_t max_context = 0; // cells of the longest sequence, the step's own tokens included
    int max_logit_rows = 0;  // logits per step: one per sequence, or one per token with all_logits
    int page_tokens = 0;     // the KvPools' page size, which bounds the page tables
};

// The services the model uses. Owned by the engine; the model holds no memory policy of its own.
struct ModelRuntime {
    MoeExecutor* moe = nullptr;
    std::span<KvPool> kv{}; // one pool per ModelSpec::kv table, in its order
    StateSlots* states = nullptr;
    // This step's doorbell sequence: Graph::launch patches captured waits to it and the MoeExecutor step uses it.
    // 0 = no doorbell, so the model finishes its host inputs inside prepare().
    uint64_t step_seq = 0;
    const TpComm* tp = nullptr;              // non-null when running TP=2
    const TpComm* tp_b = nullptr;            // two-chunk prefill: the second chunk's communicator (TP=2 only)
    cudaStream_t stream_b = nullptr;         // two-chunk prefill: the second chunk's stream (TP=2 only)
    VerifyScratch* verify_scratch = nullptr; // non-null for non-mutating speculative verify
};

// A hint for the step likely to follow the current one: cells [first_cell, first_cell + n_tokens) of `seq`. The view
// is valid only during the prefetch() call that receives it.
struct StepLookahead {
    const SequenceView* seq = nullptr;
    int64_t first_cell = 0;
    int n_tokens = 0;
};

// Model-agnostic metadata the engine needs for memory planning, scheduling, and graph capture.
struct ModelSpec {
    std::string arch;
    int n_vocab = 0;
    int64_t n_ctx_train = 0;
    int n_embd = 0;
    int page_tokens = 64;
    KvLayout kv; // the KV page tables
    StateLayout state;
    int max_select_blocks = 0; // max sparse-selected context blocks per query (0 = none): sizes the KV tier cache
    // Optional layer-major span prefill: a prefill step may cover up to prefill_span_tokens tokens (the engine
    // still caps it by its prefill chunk/shape limits), which the model executes in sub-chunks of at most
    // prefill_subchunk_tokens so only inter-layer state is materialized across the whole span. 0 = no span.
    int prefill_span_tokens = 0;
    int prefill_subchunk_tokens = 0;
    std::vector<MoeLayerDesc> moe_layers; // empty for dense models
    SamplingDefaults sampling_defaults;
};

// Model-agnostic inference contract. Virtual dispatch happens once per step, never per kernel.
class Model {
public:
    virtual ~Model() = default;

    virtual const ModelSpec& spec() const = 0;
    virtual size_t dense_bytes() const = 0;
    virtual float* logits_ptr() const = 0;
    virtual VisionEncoder* vision() { return nullptr; }
    virtual const VisionEncoder* vision() const { return nullptr; }

    // Step buffer & elastic prefill lifecycle
    virtual Status reserve(const StepLimits& limits) = 0;
    virtual Status reserve_elastic(gpu::ChunkPool& pool, const StepLimits& decode,
                                   const StepLimits& max_prefill) = 0;
    virtual void release_elastic() = 0;
    virtual Status resize_prefill(int max_tokens, bool split = false) = 0;
    virtual bool pipeline_capable(int64_t n_tokens, int64_t min_tokens) const = 0;
    virtual int64_t prefill_step_capacity() const = 0;
    virtual size_t step_bytes(const StepLimits& limits) const = 0;
    virtual size_t prefill_chunks_for(int max_tokens, bool split = false) const = 0;
    virtual size_t prefill_chunks_for(const StepLimits& limits, size_t chunk_bytes, bool split = false) const = 0;
    // Largest token count one MoE call sees during a prefill step of `tokens` tokens: `tokens` unless the model
    // splits a span prefill into activation sub-chunks. Used to size the MoE executor's scratch.
    virtual int prefill_moe_tokens(int tokens) const { return tokens; }
    virtual size_t mapped_prefill_bytes() const = 0;
    virtual size_t fixed_step_bytes() const = 0;
    // Fixed (non-elastic) VRAM the step buffers add beyond step_bytes(decode limits) to serve prefill chunks of
    // `max_prefill_tokens` tokens.
    virtual size_t prefill_fixed_bytes(int max_prefill_tokens) const {
        (void)max_prefill_tokens;
        return 0;
    }

    // Step execution (prepare -> enqueue -> fence_staging; forward = all three)
    virtual Result<StepShape> prepare(const StepPlan& plan, const ModelRuntime& rt) = 0;
    virtual Result<const float*> enqueue(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream,
                                         const char* dump_dir = nullptr) = 0;
    virtual void fence_staging(cudaStream_t stream) = 0;
    virtual Result<const float*> forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                         const char* dump_dir = nullptr) = 0;
    // Waits up to `timeout` (a watchdog) for every host input read the model has in flight. The engine calls it on
    // every rank before a step's timed region, and again after enqueue, before it waits for the GPU.
    virtual Status await_io(std::chrono::milliseconds timeout) {
        (void)timeout;
        return {};
    }
    // Hint: `next` is likely the following step. May start reading its inputs; never blocks. Called after await_io
    // succeeded, while the GPU still runs the current step.
    virtual void prefetch(const StepLookahead& next) { (void)next; }

    // Optional model capability hooks (default no-ops for models that do not use them).
    virtual size_t vision_max_image_tokens() const { return 0; }
    virtual Result<const float*> encode_image_copy(const vision::Preprocessed& image, float* dst, cudaStream_t stream,
                                                   const TpComm* tp = nullptr) {
        (void)image;
        (void)dst;
        (void)stream;
        (void)tp;
        return make_error("model has no vision encoder");
    }
};

} // namespace am
