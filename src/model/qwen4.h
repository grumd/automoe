#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/qwen4_config.h"
#include "model/qwen4_weights.h"
#include "runtime/moe.h"
#include "runtime/p2p.h"
#include "runtime/kv_pool.h"
#include "runtime/row_store.h"
#include "runtime/state_slots.h"

#include <array>
#include <memory>
#include <span>
#include <vector>

namespace am {

namespace vision {
class Model;
struct Preprocessed;
}

// One image's embeddings in a prompt: prompt cells [first_token, first_token + n_tokens) receive rows
// [0, n_tokens) of embeddings[rank], row-major [n_tokens, n_embd]. A prefill chunk that splits the image copies only
// the rows it contains. The engine encodes on rank 0 and peer-copies the block to rank 1 in TP=2.
struct ImageSlice {
    int64_t first_token = 0;
    int n_tokens = 0;
    std::array<const float*, 2> embeddings{};
};

// One sequence's part of a step. Decode steps have n_tokens = 1 (or W when verifying a draft);
// a prefill chunk is one sequence with many tokens (ARCHITECTURE.md section 5).
struct SeqSlice {
    int state_slot = 0;  // StateSlots index
    int first_token = 0; // into StepPlan::tokens
    int n_tokens = 0;
    // start_pos is the IMROPE position (temporal section) of the first token; start_tok is its KV cell. Text has
    // cell == position. An image's N cells share one temporal position, so only the KV cell fixes pages, indexer
    // pool membership and PLE rank. start_tok < 0 means start_pos, which is what every text-only plan uses.
    int64_t start_pos = 0;
    int64_t start_tok = -1;
    // Optional per-cell 4-tuples (t, y, x, z), AoS: token j's section s is positions[4 * j + s]. Empty means text,
    // where all four sections are start_pos + j. pool_positions, when set, is the block-first 4-tuple for a token
    // that completes a compress_ratio indexer block; empty falls back to positions.
    std::span<const int32_t> positions{};
    std::span<const int32_t> pool_positions{};
    std::span<const int32_t> kv_pages;        // pages covering [0, start_tok + n_tokens)
    std::span<const int32_t> ple_prev_tokens; // oldest-first (ple_ngram - 1) tokens before first_token (empty at cell 0)
    // Prefill only (prefix cache): the GDN and PLE state after the cells before snapshot_tok also goes to
    // snapshot_slot. One sequence per step, with snapshot_tok - start_tok in (0, n_tokens] (ARCHITECTURE.md 4). -1
    // when unused.
    int snapshot_slot = -1;
    int64_t snapshot_tok = -1;
    // Image embeddings to splice over this slice's token embeddings after the token-embedding gather (prefill only,
    // and only with a position table). Empty for text.
    std::span<const ImageSlice> images{};
};

struct StepPlan {
    std::span<const int32_t> tokens;
    std::vector<SeqSlice> seqs;
    bool all_logits = false; // logits for every token (parity tests), else for each sequence's last token
};

// What fixes a step's launch configuration. enqueue() reads everything else (tokens, positions, slots, pages, PLE
// rows) from the staging prepare() wrote, so one capture of a shape replays for every step that fits it.
struct StepShape {
    int n_seqs = 0;
    int n_seq_tokens = 0;
    int64_t max_context = 0; // bound for context-sized launches (the indexer): at least every sequence's cell context
    bool all_logits = false;
    int snapshot_slot = -1;       // the staged prefill's snapshot slot (SeqSlice), -1 for none and in decode graphs
    int64_t snapshot_tokens = -1; // the snapshot cell offset into the step
    // Trailing so old aggregate initializers keep working. position_table: the step staged per-cell 4-tuples, so QSA
    // rotates with IMROPE and the pooled indexer key at the block first cell's tuple (prefill only).
    bool position_table = false;
    int64_t max_position = 0; // exclusive bound of the staged positions, for int32 validation only
};

// The largest step forward() will be given. reserve() sizes every step buffer for it once, so forward() never
// allocates; a step beyond these limits fails.
struct StepLimits {
    int max_tokens = 0;      // tokens in one step
    int max_seqs = 0;        // sequences in one step
    int64_t max_context = 0; // cells of the longest sequence, the step's own tokens included
    int max_logit_rows = 0;  // logits per step: one per sequence, or one per token with all_logits
    int page_tokens = 0;     // the KvPool's page size, which bounds the page table
};

// The services the model uses. Owned by the engine; the model holds no memory policy of its own.
struct ModelRuntime {
    MoeExecutor* moe = nullptr;
    KvPool* kv = nullptr;
    StateSlots* states = nullptr;
    RowStore* ple_rows = nullptr;
    const gpu::Doorbell* ple_ready = nullptr;
    uint64_t ple_wait_seq = 0;
    const void* ple_prefetched_raw = nullptr; // mapped pinned buffer already holding this step's PLE rows
    const TpComm* tp = nullptr;               // non-null when running TP=2
    const TpComm* tp_b = nullptr;             // two-chunk prefill: the second chunk's communicator (TP=2 only)
    cudaStream_t stream_b = nullptr;          // two-chunk prefill: the second chunk's stream (TP=2 only)
    VerifyScratch* verify_scratch = nullptr;  // non-null for non-mutating speculative verify
};

class Qwen4 {
public:
    // Validates the config, binds every tensor to its role, uploads the dense weights to one VRAM arena on
    // `device` and describes the routed experts to the runtime (moe_layers()). When `tp_size > 1`, uploads only
    // `tp_rank`'s tensor-parallel shard and sets config() to this rank's local head/FFN dimensions.
    // When `load_mtp` is true and the GGUF carries an MTP block (`nextn_predict_layers > 0`), binds and uploads it.
    // `model` must outlive the Qwen4.
    static Result<Qwen4> load(const GgufModel& model, int device, int tp_rank = 0, int tp_size = 1,
                              bool load_mtp = false);
    Qwen4(Qwen4&&) noexcept;
    Qwen4& operator=(Qwen4&&) noexcept;
    ~Qwen4();

    const Qwen4Config& config() const;
    const Qwen4Weights& weights() const;
    bool has_mtp() const;
    std::span<const MoeLayerDesc> moe_layers() const;
    size_t dense_bytes() const;       // this rank's text arena plus vision projector, padding included
    bool has_vision() const;          // the mmproj is loaded on this rank (rank 0 only in TP=2)
    const vision::Model* vision() const; // nullptr without an mmproj
    // Encodes one preprocessed image through the vision tower and returns its device embeddings
    // [image_tokens, n_embd], valid until the next encode. Fails on a rank without the projector.
    Result<const float*> encode_image(const vision::Preprocessed& image, cudaStream_t stream);
    // Encodes one image, copies its [image_tokens, n_embd] block to `dst`, and waits for the copy. The tower has one
    // pinned staging buffer (vision.h), so consecutive encodes on a stream must go through this call.
    Result<const float*> encode_image_copy(const vision::Preprocessed& image, float* dst, cudaStream_t stream);
    float* logits_ptr() const;        // fixed DeviceBuffer logits address (for TpComm::set_rank0_logits)

    // DFlash2 target services. enable_dflash_taps allocates the tap scratch on rank 0 only; call
    // it before reserve() (the scratch is part of dflash_bytes(), which the memory plan counts). Each step writes the
    // fp32 hc-stream mean entering every tapped block for its retained rows, immediately before the block's PLE.
    Status enable_dflash_taps(std::span<const int32_t> layers, int window);
    // [window][layers.size()][n_embd] fp32, rank 0 only; null on rank 1. A step of T tokens packs its last
    // n = min(T, window) rows at rows [0, n): feed them with after_step(pos0 = step_start + T - n, n, first_row = 0).
    // Rows past n are stale and must never be injected.
    const float* dflash_taps() const;
    size_t dflash_bytes() const;      // this rank's tap scratch (0 on rank 1), counted in the dense memory plan
    // Full token-embedding table (never TP-sharded): out[t] = token_embd[ids_dev[t]], fp32 [n_tokens, n_embd].
    void embed_tokens(const int32_t* ids_dev, float* out, int n_tokens, cudaStream_t stream) const;
    // The shared LM head on an arbitrary hidden [n_tokens, n_embd], raw logits before logit_scale or a softcap. Reuses
    // the fixed decode logits buffers and the TpComm gather, so it needs reserve() and n_tokens <= max_logit_rows.
    // Rank 0 returns the full [n_tokens, n_vocab]; rank 1 returns its local shard. With TP=2 the calls are ordered:
    // rank 0's (which peer-copies the hidden rows and records the exchange event) must be enqueued before rank 1's.
    // Both are stream-ordered; the caller syncs rank 0's stream after driving rank 1, when it needs the rows on host.
    Result<const float*> project_logits(const float* h, int n_tokens, const ModelRuntime& rt, cudaStream_t stream);
    void* ple_raw_ptr() const;        // pinned PLE staging buffer (rank 1 reuses rank 0's in TP=2)
    const float* residual_ptr() const;        // device residual [T, hc, n_embd] from the last eager forward/enqueue
    const float* decode_residual_ptr() const; // fixed decode/verify residual buffer (valid after graph replay)
    uint64_t pipelined_steps_for_test() const; // steps served by the two-chunk prefill pipeline

    // Allocates the step buffers for steps up to `limits`, replacing an earlier reservation. Call it before the
    // first step: forward() and the *_for_test calls fail without it.
    Status reserve(const StepLimits& limits);
    // Reserves fixed decode step buffers (`decode_limits`, fixed DeviceBuffer so decode CUDA graphs never move)
    // plus an elastic VirtualBuffer in `pool` for prefill steps up to `max_prefill_limits` (initially 0 mapped).
    // `pool` must outlive the elastic reservation (call release_elastic() before destroying `pool`).
    Status reserve_elastic(gpu::ChunkPool& pool, const StepLimits& decode_limits, const StepLimits& max_prefill_limits);
    // Releases any elastic prefill VirtualBuffer (caller must fence the stream first).
    void release_elastic();
    // Maps exact chunks in the elastic prefill buffer for `max_tokens` (0 releases all prefill chunks back to pool).
    // With `split`, maps two half-size buffer sets (the two-chunk prefill pipeline) instead of one full-size set.
    // Caller must fence the stream before shrinking.
    Status resize_prefill(int max_tokens, bool split = false);
    // Whether this TP=2 model may run `n_tokens` as two equal contiguous halves, one layer apart. `min_tokens` is the
    // caller's plan-derived profitability floor. Consulted before resize_prefill().
    bool pipeline_capable(int64_t n_tokens, int64_t min_tokens) const;
    // The largest single step the currently mapped buffers can serve (decode, the single prefill set, or one half of
    // the pipeline). MTP's after_prefill uses it to split its post-prefill pass when the trunk ran split.
    int64_t prefill_step_capacity() const;
    // The VRAM reserve() allocates for `limits` (SIZE_MAX for limits it rejects).
    size_t step_bytes(const StepLimits& limits) const;
    // Exact ChunkPool chunks needed for elastic prefill at `max_tokens` (0 if <= decode max_tokens, SIZE_MAX on error).
    size_t prefill_chunks_for(int max_tokens, bool split = false) const;
    // Exact ChunkPool chunks needed for elastic prefill at `limits` (without reserving); SIZE_MAX on error.
    size_t prefill_chunks_for(const StepLimits& limits, size_t chunk_bytes, bool split = false) const;
    size_t mapped_prefill_bytes() const;
    size_t fixed_step_bytes() const;

    // prepare() + enqueue() + fence_staging() for eager callers. Returns device logits [n_out, n_vocab], valid until
    // the next step. When `dump_dir` is set, writes per-layer activations in the format of the llama.cpp reference
    // fixtures (--debug dump=layers).
    Result<const float*> forward(const StepPlan& plan, const ModelRuntime& rt, cudaStream_t stream,
                                 const char* dump_dir = nullptr);

    // A step's host work: validates `plan` against the reserved limits, waits until the GPU has read the previous
    // step's staging (fence_staging), and writes the step metadata and PLE rows into the pinned staging at fixed
    // addresses. Returns the plan's shape, with its exact context.
    Result<StepShape> prepare(const StepPlan& plan, const ModelRuntime& rt);
    // Capturable: copies the staging to the device and enqueues the whole step on `stream`; returns device logits.
    // The staged step must have the shape's n_seqs, n_seq_tokens and all_logits and a context of at most
    // shape.max_context. `dump_dir` syncs, so it is for eager steps only.
    Result<const float*> enqueue(const StepShape& shape, const ModelRuntime& rt, cudaStream_t stream,
                                 const char* dump_dir = nullptr);
    // Marks the work enqueued on `stream` so far (enqueue, or a graph launch of it) as reading the staging: the next
    // prepare() waits for it.
    void fence_staging(cudaStream_t stream);

    // Runs the MTP block (blk.<n_layer>) on `plan`'s tokens and trunk/prev-draft residual `h_dev` [T, hc, n_embd].
    // Writes the MTP layer's output residual [T, hc, n_embd] to `h_out_dev` when non-null.
    // When `need_logits` is true, runs the MTP HC head + shared LM head and returns device logits [n_out, n_vocab];
    // when false (prefill KV population), skips the head and returns nullptr.
    Result<const float*> mtp_forward(const StepPlan& plan, const float* h_dev, const ModelRuntime& rt,
                                     cudaStream_t stream, bool need_logits = true, float* h_out_dev = nullptr);

    // Runs a single trunk layer `layer` in isolation, updating device residual `residual_dev`
    // [n_tokens, hc_count, n_embd] in place to the layer's output residual (`l_last`).
    // Optional `router_ids_out` / `router_weights_out` receive [n_tokens, n_expert_used] on device.
    Status forward_layer_for_test(int layer, const StepPlan& plan, const ModelRuntime& rt, float* residual_dev,
                                  cudaStream_t stream, int32_t* router_ids_out = nullptr,
                                  float* router_weights_out = nullptr);

    // Runs the final HC mixer and LM head on device residual `residual_dev` [n_tokens, hc_count, n_embd],
    // returning device logits [n_out, n_vocab].
    Result<const float*> forward_head_for_test(const StepPlan& plan, const float* residual_dev, cudaStream_t stream);

private:
    struct Impl;
    explicit Qwen4(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
