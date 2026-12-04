#include "gpu/memory.h"
#include "gpu/stream.h"
#include "gpu_test.h"
#include "test_kernels.h"

#include <doctest.h>

using namespace am::gpu;
using am::test::as;
using am::test::must;

TEST_CASE("events order two streams and time a sleeping kernel") {
    Stream a = must(Stream::create(0));
    Stream b = must(Stream::create(0));
    Event start = must(Event::create(0, true));
    Event end = must(Event::create(0, true));
    DeviceBuffer x = must(DeviceBuffer::create(0, sizeof(uint32_t)));
    DeviceBuffer y = must(DeviceBuffer::create(0, sizeof(uint32_t)));
    PinnedBuffer out = must(PinnedBuffer::create(sizeof(uint32_t)));
    memset_async(x.data(), 0, sizeof(uint32_t), a);
    memset_async(y.data(), 0, sizeof(uint32_t), a);
    a.sync();

    start.record(a);
    am::test::sleep_ns(a.get(), 50'000'000);
    am::test::store_u32(a.get(), as<uint32_t>(x.data()), 42);
    end.record(a);
    end.make_wait(b);
    am::test::copy_u32(b.get(), as<uint32_t>(y.data()), as<uint32_t>(x.data()), 1);
    copy_async(out.host(), y.data(), sizeof(uint32_t), b);
    CHECK_FALSE(end.done()); // 50 ms of sleep are still queued on `a`

    b.sync();
    CHECK(end.done());
    CHECK(*as<uint32_t>(out.host()) == 42); // `b` saw `a`'s write
    end.sync();
    float ms = end.elapsed_ms_since(start);
    CHECK(ms >= 45.0f);
    CHECK(ms < 5000.0f);
}

TEST_CASE("a fence event without timing records, syncs and reports done") {
    Stream s = must(Stream::create(0));
    Event fence = must(Event::create(0, false));
    am::test::sleep_ns(s.get(), 20'000'000);
    fence.record(s);
    CHECK_FALSE(fence.done());
    fence.sync();
    CHECK(fence.done());
}

TEST_CASE("streams and events move") {
    Stream a = must(Stream::create(0));
    cudaStream_t raw = a.get();
    Stream b = std::move(a);
    CHECK(b.get() == raw);
    CHECK(b.device() == 0);
    Stream c = must(Stream::create(0));
    c = std::move(b);
    CHECK(c.get() == raw);
    c.sync();

    Event e = must(Event::create(0, false));
    Event f = std::move(e);
    f.record(c);
    f.sync();
    CHECK(f.done());
}
