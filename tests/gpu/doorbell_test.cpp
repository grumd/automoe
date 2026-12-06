#include "gpu/doorbell.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "gpu_test.h"
#include "test_kernels.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <doctest.h>
#include <thread>

using namespace am::gpu;
using am::test::as;
using am::test::must;

TEST_CASE("doorbell: a GPU ring wakes cpu_wait") {
    Doorbell db = must(Doorbell::create());
    CHECK(db.load() == 0);
    Stream s = must(Stream::create(0));
    am::test::sleep_ns(s.get(), 20'000'000);
    db.gpu_ring(s, 5);
    CHECK(db.load() == 0); // still behind 20 ms of sleep
    db.cpu_wait(5);
    CHECK(db.load() == 5);
    s.sync();
}

TEST_CASE("doorbell: a CPU ring releases a GPU wait, which then sees the CPU's data") {
    constexpr size_t n = 4096;
    Doorbell db = must(Doorbell::create());
    Stream s = must(Stream::create(0));
    Event done = must(Event::create(0, false));
    PinnedBuffer data = must(PinnedBuffer::create(n * sizeof(uint32_t)));
    PinnedBuffer out = must(PinnedBuffer::create(n * sizeof(uint32_t)));
    DeviceBuffer copy = must(DeviceBuffer::create(0, n * sizeof(uint32_t)));
    auto* in = as<uint32_t>(data.host());
    std::fill(in, in + n, 0);

    db.gpu_wait(s, 1);
    am::test::copy_u32(s.get(), as<uint32_t>(copy.data()), as<uint32_t>(data.device_ptr()), n);
    copy_async(out.host(), copy.data(), n * sizeof(uint32_t), s);
    done.record(s);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK_FALSE(done.done()); // the stream is blocked on the doorbell

    for (size_t i = 0; i < n; ++i)
        in[i] = uint32_t(i * 3 + 1);
    db.cpu_ring(1);
    done.sync();
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i)
        bad += as<uint32_t>(out.host())[i] != uint32_t(i * 3 + 1);
    CHECK(bad == 0);
}

TEST_CASE("doorbell: graph replays get the step sequence patched in") {
    constexpr uint64_t kSteps = 1000;
    Doorbell to_cpu = must(Doorbell::create());
    Doorbell to_gpu = must(Doorbell::create());
    Stream s = must(Stream::create(0));
    // Host words written by the GPU (in) and the CPU (out), on separate cache lines.
    PinnedBuffer host = must(PinnedBuffer::create(256));
    uint64_t* in = as<uint64_t>(host.host());
    uint64_t* out = in + 16;
    *in = 0;
    *out = 0;
    DeviceBuffer dev = must(DeviceBuffer::create(0, 2 * sizeof(uint64_t)));
    uint64_t* ctr = as<uint64_t>(dev.data());
    uint64_t* gpu_err = ctr + 1;
    memset_async(dev.data(), 0, dev.bytes(), s);
    s.sync();

    // Each step: produce -> ring the CPU -> wait for its answer -> consume. The values are placeholders.
    Graph::begin_capture(s);
    am::test::produce(s.get(), ctr, in);
    to_cpu.gpu_ring(s, 0);
    to_gpu.gpu_wait(s, 0);
    am::test::consume(s.get(), ctr, out, gpu_err);
    Graph graph = must(Graph::end_capture(s));

    std::atomic<uint64_t> cpu_err{0};
    std::thread responder([&] {
        for (uint64_t step = 1; step <= kSteps; ++step) {
            to_cpu.cpu_wait(step);
            // The GPU's data arrives before its ring, and the GPU never runs ahead of our answer.
            if (std::atomic_ref<uint64_t>(*in).load(std::memory_order_relaxed) != step)
                cpu_err.fetch_add(1);
            std::atomic_ref<uint64_t>(*out).store(3 * step + 1, std::memory_order_relaxed);
            to_gpu.cpu_ring(step);
        }
    });
    // All launches back to back: patching the next launch's values must not disturb queued ones (measured).
    for (uint64_t step = 1; step <= kSteps; ++step)
        graph.launch(s, step);
    s.sync();
    responder.join();

    uint64_t result[2] = {};
    copy_async(host.host(), dev.data(), sizeof(result), s);
    s.sync();
    std::memcpy(result, host.host(), sizeof(result));
    CHECK(cpu_err.load() == 0);
    CHECK(result[0] == kSteps); // ctr
    CHECK(result[1] == 0);      // gpu_err
    CHECK(to_cpu.load() == kSteps);
    CHECK(to_gpu.load() == kSteps);
}

TEST_CASE("doorbell: probe_memops succeeds on device 0") {
    CHECK(probe_memops(0).ok());
}

TEST_CASE("doorbell: cudaStream_t gpu_wait overload inside captured graph patches across replays") {
    constexpr size_t n = 1024;
    Doorbell db = must(Doorbell::create());
    Stream s = must(Stream::create(0));
    PinnedBuffer in_buf = must(PinnedBuffer::create(n * sizeof(uint32_t)));
    PinnedBuffer out_buf = must(PinnedBuffer::create(n * sizeof(uint32_t)));
    DeviceBuffer tmp = must(DeviceBuffer::create(0, n * sizeof(uint32_t)));
    auto* in = as<uint32_t>(in_buf.host());
    auto* out = as<uint32_t>(out_buf.host());
    std::fill(in, in + n, 0);
    std::fill(out, out + n, 0);

    // Capture using the raw cudaStream_t overload (as Qwen4::enqueue does for PLE).
    Graph::begin_capture(s);
    db.gpu_wait(s.get(), 1);
    am::test::copy_u32(s.get(), as<uint32_t>(tmp.data()), as<uint32_t>(in_buf.device_ptr()), n);
    copy_async(out_buf.host(), tmp.data(), n * sizeof(uint32_t), s);
    Graph graph = must(Graph::end_capture(s));

    for (uint64_t seq : {uint64_t(1), uint64_t(2), uint64_t(3)}) {
        Event done = must(Event::create(0, false));
        graph.launch(s, seq);
        done.record(s);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK_FALSE(done.done()); // blocked on doorbell seq

        for (size_t i = 0; i < n; ++i)
            in[i] = uint32_t(seq * 10000 + i);
        db.cpu_ring(seq);
        done.sync();

        size_t bad = 0;
        for (size_t i = 0; i < n; ++i)
            bad += out[i] != uint32_t(seq * 10000 + i);
        CHECK(bad == 0);
    }
    CHECK(db.load() == 3);
}
