#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "kernels/sampler.h"
#include "model/loader.h"
#include "model/model.h"
#include "model/vision_image.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace am {

// One image's place in a prompt: N = nx*ny cells starting at `first_token`.
struct ImageSpan {
    int first_token = 0;
    int n_tokens = 0;
};

// One generation request, as tokens: the engine sits below `text`, so the server tokenizes (ARCHITECTURE.md 3).
struct Request {
    std::vector<int32_t> prompt;
    // Optional IMROPE positions for the prompt, one (t, y, x, z) per prompt cell (AoS). Empty means text, where a
    // token's KV cell and its position are the same number.
    std::vector<std::array<int32_t, 4>> prompt_positions{};
    // Position of the first generated token; -1 derives it (prompt_positions.back()[0] + 1, or prompt size for
    // text). A table must end on the vision_end cell, so this is its last cell's position + 1.
    int64_t next_pos = -1;
    kernels::SamplingParams sampling; // the engine sets `step` to the position of each sampled token
    int max_tokens = 0;               // at least 1
    // A request with images carries the preprocessed pixels and one span per image (in prompt order). The engine
    // encodes them on rank 0 at admission and splices the embeddings into the prompt before the first text layer.
    // Such a request has a prompt_positions table and skips the prefix cache.
    std::vector<vision::Preprocessed> images;
    std::vector<ImageSpan> image_spans;
    std::vector<int32_t> stop_tokens; // empty: run to max_tokens (ignore_eos)
};

enum class FinishReason { Stop, Length, Cancelled, Error };

struct Finish {
    FinishReason reason = FinishReason::Error;
    std::string error; // set for Error
    int prompt_tokens = 0;
    int completion_tokens = 0; // a matched stop token counts, though it isn't pushed
    int cached_tokens = 0;     // prompt tokens reused from the prefix cache, not computed again
};

// One request's token stream, shared by the thread that reads it (HTTP) and the engine thread. Thread-safe.
class Channel {
public:
    struct Events {
        std::vector<int32_t> tokens;  // pushed since the last read, in order
        std::optional<Finish> finish; // with the last tokens, and on every read after
        int cached_tokens = 0;        // the prompt tokens the prefix cache gave, set at admission (before any token)
    };

    // Waits until a token or the finish event is pending or `timeout` passes, then takes what is pending.
    Events read(std::chrono::milliseconds timeout);
    // The client is gone: the engine frees the sequence before its next step and finishes it as Cancelled.
    void cancel();
    bool cancelled() const;

    // Engine side. Calls fatal() on a push or a second finish after the finish event (an engine bug).
    void admitted(int cached_tokens);
    void push(int32_t token);
    void finish(Finish finish);

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<int32_t> tokens_;
    std::optional<Finish> finish_;
    int cached_tokens_ = 0;
    std::atomic<bool> cancelled_{false};
};

enum class KvRamOffload { Auto, On, Off };

// What the CLI sets: the device, VRAM/RAM reserves, and optional --max-context. The remaining
// limits default to the engine policy values; tests lower them, the CLI doesn't expose them.
struct EngineOptions {
    int device = 0;            // single-GPU shorthand when `devices` is empty
    std::vector<int> devices = {};     // 1 or 2 CUDA device ordinals (--gpus); overrides `device` when non-empty
    uint64_t keep_free_vram_bytes = 0; // --keep-free-vram-mib
    uint64_t keep_free_ram_bytes = 0;  // --keep-free-ram-mib
    int max_seqs = 8;                  // the default cap, lowered at startup when the states don't fit
    int max_context = 0;               // --max-context (0 = auto: largest fitting elastic pool, <= model n_ctx)
    int kv_step_tokens = 16384;        // elastic KV growth/hysteresis step (not a CLI flag)
    int max_chunk = 32768;             // solo prefill chunk ceiling (elastic workspace borrowed from ChunkPool)
    int concurrent_max_chunk = 2048;   // prefill chunk cap while other sequences are decoding
    uint64_t cache_bytes = 0;          // --debug cache-mib: cap expert cache instead of using all remaining chunks
    std::string dump_dir = {};         // --debug dump: each step's activations (Qwen4::forward's dump_dir); eager
    bool decode_graphs = true;         // --debug graphs=off: decode steps run eagerly, for A/B
    bool prefill_pipeline = true;      // --debug pipeline=off: no two-chunk prefill pipeline, for A/B
    std::string logit_dump = {};       // --debug logit-dump=FILE: write the last prefill logits row (A/B, tests)
    bool autotune = true;              // --debug autotune=off: disable startup probe and online A/B tuners
    std::optional<float> decode_fetch_share = std::nullopt; // --debug decode-share=plain|<0..1>: nullopt = auto
    std::optional<float> routed_fetch_share = std::nullopt; // --debug routed-share=gpu|<0..1>: nullopt = auto
    std::optional<int> stream_cutoff = std::nullopt;        // --debug stream-cutoff=N: nullopt = auto
    int cpu_threads = 0;                                    // --debug cpu-threads=N: 0 = auto (physical cores - 1)
    double probe_min_h2d_s = 0.4; // H2D probe minimum duration (tests may pass 0.0 for fast startup)
    bool prefix_cache = true;            // --debug prefix-cache=off: no prefix matching or inserting, for A/B
    // --prefix-cache-ram-mib N|auto: cap for cached session history in pinned RAM (default 8192 MiB; nullopt = auto,
    // uses all remaining RAM within keep_free_ram_bytes; 0 = VRAM-only). Always clamped by keep_free_ram_bytes.
    std::optional<uint64_t> prefix_cache_ram_bytes = uint64_t(8192) << 20;
    int older_snapshot_spacing = 8192;   // older snapshots in RAM are this many tokens apart (tests lower it)
    uint64_t max_pool_bytes = 0;         // caps the elastic VRAM pool (tests: pressure on a tiny model); 0 = no cap
    bool spec_mtp = false;     // --spec mtp: MTP draft tokens (inline nextn block); needs a checkpoint that has one
    bool spec_ngram = false;   // --spec ngram: prompt-lookup (suffix) drafts; needs no extra weights
    int spec_mtp_n_max = 2;    // --spec-mtp-n-max: MTP drafts per round (verify width is this + 1)
    int spec_ngram_n_max = 8;  // --spec-ngram-n-max: n-gram drafts per round (verify width is this + 1)
    float spec_mtp_p_min = 0.5f; // --spec-mtp-p-min: drop an MTP draft whose proposal probability is below this
    bool spec_dflash = false;     // --spec dflash: DFlash2 draft model; needs the --draft-model GgufModel
    int spec_dflash_n_max = 7;    // --spec-dflash-n-max: DFlash2 proposals per round (verify width is this + 1)
    float spec_dflash_p_min = 0.0f; // --spec-dflash-p-min: drop a proposal whose selected probability is below this (0 = off)
    KvRamOffload kv_ram_offload = KvRamOffload::Auto; // --kv-ram-offload auto|on|off
    KvType kv_type = KvType::F16;                     // --kv-cache-type f16|q8_0
};

// The memory plan of the engine's GPU at startup (ARCHITECTURE.md 4). Bytes; the CUDA context, the fixed regions
// (dense, workspace, graphs), the elastic ChunkPool, and `unaccounted` are what the process uses, and that plus
// `left` is the budget. Inside `elastic_pool`, KV, state slots, and the expert cache grow and shrink dynamically.
struct MemoryPlan {
    uint64_t vram_total = 0;
    uint64_t vram_free = 0;        // at startup, with the CUDA context, before the engine allocated anything
    uint64_t vram_allocatable = 0; // of that, the largest allocation the driver grants (measured)
    uint64_t context = 0;          // the CUDA context, measured with a second one (counted in the budget)
    uint64_t budget = 0;           // min(vram_total - keep_free, context + vram_allocatable)
    uint64_t dense = 0;
    uint64_t dflash = 0;       // DFlash2 draft fixed VRAM on rank 0: weights, ring and scratch (rank 1: 0)
    uint64_t elastic_pool = 0; // the single VMM ChunkPool backing KV, states, and expert cache
    uint64_t kv = 0;           // initial mapped KV bytes inside elastic_pool
    uint64_t states = 0;       // initial mapped state slot bytes inside elastic_pool
    uint64_t workspace = 0;    // step buffers, expert tables and scratch, sampler buffers
    uint64_t graphs = 0;       // the decode graphs (measured: free VRAM before and after their first capture)
    uint64_t vision = 0;       // free VRAM headroom for image embedding buffers (allocated per request)
    uint64_t cache = 0;        // initial logical expert cache bytes inside elastic_pool
    uint64_t cache_mapped = 0; // initial mapped expert cache bytes inside elastic_pool
    uint64_t cache_floor = 0;
    int64_t unaccounted = 0; // measured use minus the regions: kernel local memory, allocation rounding
    int64_t left = 0;        // budget minus measured use
    int max_seqs = 0;
    int max_context = 0;       // whole pages: VA capacity of KvPool and max prompt/context length
    int initial_kv_tokens = 0; // whole pages: initially mapped KV (also the idle hysteresis floor)
    int max_chunk = 0;
    // RAM: the budget is total RAM minus --keep-free-ram-mib; the prefix cache's RAM tier gets
    // what the pinned experts leave of it, capped by what was available at startup (0 with the cache off).
    uint64_t ram_budget = 0;
    uint64_t ram_pinned = 0;
    uint64_t ram_tier = 0;
};

// Live elastic VRAM residency snapshot, updated on the engine thread after every resize (thread-safe to read).
struct ElasticSnapshot {
    int kv_pages = 0;
    int state_slots = 0;
    uint64_t cache_bytes = 0;
    uint64_t mapped_kv_bytes = 0;
    uint64_t mapped_state_bytes = 0;
    uint64_t mapped_cache_bytes = 0;
    uint64_t mapped_prefill_bytes = 0;
    uint64_t free_chunks = 0;
    // What the prefix cache holds: VRAM tips' pages and snapshots, then the RAM tier's.
    int cached_pages = 0;
    int cached_snapshots = 0;
    int ram_pages = 0;
    int ram_snapshots = 0;
    uint64_t ram_pinned_bytes = 0; // the RAM tier's pinned blocks (they stay pinned once used)
};

// Speculation counters since create(): verify rounds, plain W = 1 rounds while speculating, drafts, accepted drafts.
struct SpecTotals {
    uint64_t rounds = 0;
    uint64_t plain = 0;
    uint64_t drafted = 0;
    uint64_t accepted = 0;
};

// Serves requests on one GPU: a scheduler and step loop over the model (ARCHITECTURE.md 2, 5). Requests come in
// through submit() from any thread; one engine thread calls run(). A decode step of n sequences replays the CUDA graph
// captured for n in create(); prefill chunks run eagerly.
class Engine {
public:
    // Loads the model on options.device, pins the experts, builds the memory plan (measured with a warm-up step)
    // and logs it. Fails on anything the plan can't fit, naming the reserve when a budget is the cause.
    // `model` must outlive the Engine; its PLE companion file, if any, is read through a RowStore. `draft` is the
    // DFlash2 draft model, required with options.spec_dflash and rejected otherwise; it must outlive the Engine too.
    static Result<Engine> create(const GgufModel& model, const ModelLoader& loader, const EngineOptions& options,
                                 const GgufModel* draft = nullptr);
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;
    // Finishes every request still queued or running with Error. Stop and join the run() thread first.
    ~Engine();

    // Thread-safe. A prompt that is empty, longer than the KV budget or holds an invalid token, or max_tokens
    // below 1, is finished with Error at once.
    std::shared_ptr<Channel> submit(Request request);
    // The engine thread's loop, until stop(). Every request left is then finished with Error.
    void run();
    // Thread-safe: run() returns after its current step.
    void stop();

    const MemoryPlan& memory_plan() const;
    // Architecture name advertised by the loaded model (e.g. "qwen4exp").
    std::string_view arch() const;
    // Default sampling parameters advertised by the loaded model.
    const SamplingDefaults& sampling_defaults() const;
    // Whether rank 0 loaded a vision projector (an image request without one is rejected by the server).
    bool has_vision() const;
    ElasticSnapshot elastic_snapshot() const;
    // Thread-safe: switches between plain GPU-only decode (`nullopt`) and CPU-split decode (`share` in [0, 1]) on the
    // next decode step without re-capturing CUDA graphs.
    void set_decode_share(std::optional<float> share);
    // Not thread-safe: read after stop() and the run() thread returned (tests).
    SpecTotals spec_totals() const;

private:
    struct Impl;
    explicit Engine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
