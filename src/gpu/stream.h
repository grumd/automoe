#pragma once

#include "base/result.h"

#include <cstdint>
#include <driver_types.h>
#include <memory>

namespace am::gpu {

class Stream {
public:
    static Result<Stream> create(int device);
    Stream(Stream&&) noexcept;
    Stream& operator=(Stream&&) noexcept;
    ~Stream();

    cudaStream_t get() const { return stream_; }
    int device() const { return device_; }
    void sync() const;

private:
    Stream(cudaStream_t s, int device) : stream_(s), device_(device) {}
    cudaStream_t stream_ = nullptr;
    int device_ = -1;
};

void sync_stream(cudaStream_t stream);

class Event {
public:
    // Timing events cost more to record; step phase timings use them, fences don't.
    static Result<Event> create(int device, bool timing);
    Event(Event&&) noexcept;
    Event& operator=(Event&&) noexcept;
    ~Event();

    void record(const Stream& stream);
    void record(cudaStream_t stream);
    void make_wait(const Stream& stream) const; // `stream` waits for this event
    void make_wait(cudaStream_t stream) const;
    bool done() const;
    void sync() const;
    float elapsed_ms_since(const Event& start) const;
    cudaEvent_t get() const { return event_; }

private:
    Event(cudaEvent_t e, int device) : event_(e), device_(device) {}
    cudaEvent_t event_ = nullptr;
    int device_ = -1;
};

// A captured CUDA graph. Every doorbell op captured into it is patched to the current step's
// sequence number at launch (values baked in at capture break on the second replay).
class Graph {
public:
    // Thread-local capture mode: other threads' CUDA calls neither join nor break the capture.
    static void begin_capture(const Stream& stream);
    // Instantiates the capture and uploads it on `stream`, so its device memory is allocated here, not at a launch.
    static Result<Graph> end_capture(const Stream& stream);
    // Captures begun in this process so far.
    static uint64_t capture_count();
    Graph(Graph&&) noexcept;
    Graph& operator=(Graph&&) noexcept;
    ~Graph();

    void launch(const Stream& stream, uint64_t step_seq);

private:
    struct Impl;
    explicit Graph(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am::gpu
