#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "kernels/sampler.h"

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

// One generation request, as tokens: the engine sits below `text`, so the server tokenizes (ARCHITECTURE.md 3).
struct Request {
    std::vector<int32_t> prompt;
    kernels::SamplingParams sampling; // the engine sets `step` to the position of each sampled token
    int max_tokens = 0;               // at least 1
    std::vector<int32_t> stop_tokens; // empty: run to max_tokens (ignore_eos)
};

enum class FinishReason { Stop, Length, Cancelled, Error };

struct Finish {
    FinishReason reason = FinishReason::Error;
    std::string error; // set for Error
    int prompt_tokens = 0;
    int completion_tokens = 0; // a matched stop token counts, though it isn't pushed
};

// One request's token stream, shared by the thread that reads it (HTTP) and the engine thread. Thread-safe.
class Channel {
public:
    struct Events {
        std::vector<int32_t> tokens;  // pushed since the last read, in order
        std::optional<Finish> finish; // with the last tokens, and on every read after
    };

    // Waits until a token or the finish event is pending or `timeout` passes, then takes what is pending.
    Events read(std::chrono::milliseconds timeout);
    // The client is gone: the engine frees the sequence before its next step and finishes it as Cancelled.
    void cancel();
    bool cancelled() const;

    // Engine side. Calls fatal() on a push or a second finish after the finish event (an engine bug).
    void push(int32_t token);
    void finish(Finish finish);

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<int32_t> tokens_;
    std::optional<Finish> finish_;
    std::atomic<bool> cancelled_{false};
};

// What the CLI sets: the device and the reserves. The limits default to the engine policy values;
// tests lower them, the CLI doesn't expose them.
struct EngineOptions {
    int device = 0;
    uint64_t keep_free_vram_bytes = 0; // --keep-free-vram-mib
    uint64_t keep_free_ram_bytes = 0;  // --keep-free-ram-mib
    int max_seqs = 8;                  // the cap, lowered at startup when the states don't fit
    int kv_tokens = 65536;             // KV budget shared by all sequences
    int max_chunk = 2048;              // prefill chunk: Lowtide's standing prefill reserve
    uint64_t cache_bytes = 0;          // --debug cache-mib: this expert cache instead of the rest of the budget
    std::string dump_dir = {};         // --debug dump: each step's activations (Qwen4::forward's dump_dir); eager
    bool decode_graphs = true;         // --debug graphs=off: decode steps run eagerly, for A/B
};

// The memory plan of the engine's GPU, split once at startup (ARCHITECTURE.md 4). Bytes; the CUDA context, the
// regions and `unaccounted` are what the process uses, and that plus `left` is the budget.
struct MemoryPlan {
    uint64_t vram_total = 0;
    uint64_t vram_free = 0;        // at startup, with the CUDA context, before the engine allocated anything
    uint64_t vram_allocatable = 0; // of that, the largest allocation the driver grants (measured)
    uint64_t context = 0;          // the CUDA context, measured with a second one (counts it in the budget)
    uint64_t budget = 0;           // min(vram_total - keep_free, context + vram_allocatable)
    uint64_t dense = 0;
    uint64_t kv = 0;
    uint64_t states = 0;
    uint64_t workspace = 0; // step buffers, expert tables and scratch, sampler buffers
    uint64_t graphs = 0;    // the decode graphs (measured: free VRAM before and after their first capture)
    uint64_t cache = 0;     // expert cache slots
    uint64_t cache_floor = 0;
    int64_t unaccounted = 0; // measured use minus the regions: kernel local memory, allocation rounding
    int64_t left = 0;        // budget minus measured use
    int max_seqs = 0;
    int kv_tokens = 0; // whole pages
    int max_chunk = 0;
};

// Serves requests on one GPU: a scheduler and step loop over the model (ARCHITECTURE.md 2, 5). Requests come in
// through submit() from any thread; one engine thread calls run(). A decode step of n sequences replays the CUDA graph
// captured for n in create(); prefill chunks run eagerly.
class Engine {
public:
    // Loads the model on options.device, pins the experts, builds the memory plan (measured with a warm-up step)
    // and logs it. Fails on anything the plan can't fit, naming the reserve when a budget is the cause.
    // `model` must outlive the Engine; its PLE companion file, if any, is read through a RowStore.
    static Result<Engine> create(const GgufModel& model, const EngineOptions& options);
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

private:
    struct Impl;
    explicit Engine(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
