#include "gpu/memory.h"
#include "gpu/stream.h"
#include "gpu_test.h"
#include "test_kernels.h"

#include <algorithm>
#include <cstring>
#include <doctest.h>
#include <random>

using namespace am::gpu;
using am::test::as;
using am::test::must;

TEST_CASE("DeviceBuffer and PinnedBuffer round trip through copy_async and memset_async") {
    constexpr size_t n = (size_t(1) << 20) + 3;
    Stream s = must(Stream::create(0));
    PinnedBuffer src = must(PinnedBuffer::create(n));
    PinnedBuffer dst = must(PinnedBuffer::create(n));
    CHECK(src.bytes() == n);
    CHECK(src.device_ptr() == src.host());
    DeviceBuffer a = must(DeviceBuffer::create(0, n));
    DeviceBuffer b = must(DeviceBuffer::create(0, n));
    CHECK(a.bytes() == n);
    auto* in = as<uint8_t>(src.host());
    for (size_t i = 0; i < n; ++i)
        in[i] = uint8_t(i * 7 + 3);

    copy_async(a.data(), src.host(), n, s);
    copy_async(b.data(), a.data(), n, s);
    copy_async(dst.host(), b.data(), n, s);
    s.sync();
    CHECK(std::memcmp(dst.host(), src.host(), n) == 0);

    memset_async(a.data(), 0x5a, n, s);
    copy_async(dst.host(), a.data(), n, s);
    s.sync();
    auto* out = as<uint8_t>(dst.host());
    CHECK(std::all_of(out, out + n, [](uint8_t v) { return v == 0x5a; }));

    void* p = a.data();
    DeviceBuffer moved = std::move(a);
    CHECK(moved.data() == p);
    CHECK(moved.bytes() == n);
}

TEST_CASE("a kernel reads pinned memory zero-copy with the same result as from VRAM") {
    constexpr size_t n = size_t(1) << 20;
    constexpr size_t bytes = n * sizeof(float);
    Stream s = must(Stream::create(0));
    PinnedBuffer in = must(PinnedBuffer::create(bytes));
    PinnedBuffer out_vram = must(PinnedBuffer::create(bytes));
    PinnedBuffer out_zero_copy = must(PinnedBuffer::create(bytes));
    DeviceBuffer in_dev = must(DeviceBuffer::create(0, bytes));
    DeviceBuffer out_dev = must(DeviceBuffer::create(0, bytes));
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    std::generate(as<float>(in.host()), as<float>(in.host()) + n, [&] { return dist(rng); });

    copy_async(in_dev.data(), in.host(), bytes, s);
    am::test::transform(s.get(), as<float>(in_dev.data()), as<float>(out_dev.data()), n);
    copy_async(out_vram.host(), out_dev.data(), bytes, s);
    am::test::transform(s.get(), as<float>(in.device_ptr()), as<float>(out_dev.data()), n);
    copy_async(out_zero_copy.host(), out_dev.data(), bytes, s);
    s.sync();
    CHECK(std::memcmp(out_vram.host(), out_zero_copy.host(), bytes) == 0);
    float x = as<float>(in.host())[5];
    CHECK(as<float>(out_vram.host())[5] == x * x * 0.75f + x * 0.5f - 1.0f);
}

namespace {

// Expected chunk patterns (word j of chunk c is base[c] + j), checked on the GPU.
struct Checker {
    PinnedBuffer base;
    PinnedBuffer bad;
    size_t words_per_chunk;

    Checker(size_t chunks, size_t chunk_bytes)
        : base(must(PinnedBuffer::create(chunks * sizeof(uint32_t)))),
          bad(must(PinnedBuffer::create(sizeof(unsigned long long)))), words_per_chunk(chunk_bytes / 4) {}

    uint32_t& expected(size_t chunk) { return as<uint32_t>(base.host())[chunk]; }

    void fill(const Stream& s, const VirtualBuffer& vb, size_t chunk, uint32_t value) {
        expected(chunk) = value;
        am::test::fill_pattern(s.get(), as<uint32_t>(vb.data()) + chunk * words_per_chunk, words_per_chunk, value);
    }

    // Mismatching words in the first `chunks` chunks; synchronizes `s`.
    unsigned long long mismatches(const Stream& s, const VirtualBuffer& vb, size_t chunks) {
        auto* count = as<unsigned long long>(bad.host());
        *count = 0;
        am::test::count_mismatches(s.get(), as<uint32_t>(vb.data()), words_per_chunk, chunks,
                                   as<uint32_t>(base.device_ptr()), as<unsigned long long>(bad.device_ptr()));
        s.sync();
        return *count;
    }
};

} // namespace

TEST_CASE("VirtualBuffer grows and shrinks over a ChunkPool") {
    ChunkPool pool = must(ChunkPool::create(0, size_t(32) << 20));
    const size_t chunk = pool.chunk_bytes();
    const size_t total = pool.total_chunks();
    CHECK(chunk > 0);
    CHECK(total == (size_t(32) << 20) / chunk);
    REQUIRE(total >= 6);
    CHECK(pool.device() == 0);
    CHECK(pool.free_chunks() == total);

    Stream s = must(Stream::create(0));
    VirtualBuffer vb = must(VirtualBuffer::reserve(pool, 4 * chunk + 1, {0}));
    void* data = vb.data();
    REQUIRE(data != nullptr);
    CHECK(vb.max_bytes() == 5 * chunk);
    CHECK(vb.mapped_bytes() == 0);
    Checker check(5, chunk);

    must(vb.resize(1));
    CHECK(vb.mapped_bytes() == chunk);
    CHECK(pool.free_chunks() == total - 1);
    check.fill(s, vb, 0, 1000);

    must(vb.resize(3 * chunk));
    CHECK(vb.data() == data);
    CHECK(vb.mapped_bytes() == 3 * chunk);
    check.fill(s, vb, 1, 2000);
    check.fill(s, vb, 2, 3000);
    CHECK(check.mismatches(s, vb, 3) == 0);

    must(vb.resize(2 * chunk));
    CHECK(pool.free_chunks() == total - 2);
    CHECK(check.mismatches(s, vb, 2) == 0); // chunks that stayed mapped kept their data

    must(vb.resize(5 * chunk));
    CHECK(vb.data() == data);
    CHECK(check.mismatches(s, vb, 2) == 0);
    CHECK_FALSE(vb.resize(5 * chunk + 1).ok());
    CHECK(vb.mapped_bytes() == 5 * chunk);

    must(vb.resize(0));
    CHECK(vb.mapped_bytes() == 0);
    CHECK(pool.free_chunks() == total);
    CHECK(vb.data() == data);

    SUBCASE("an exhausted pool fails without mapping anything") {
        VirtualBuffer big = must(VirtualBuffer::reserve(pool, (total + 1) * chunk, {0}));
        am::Status st = big.resize((total + 1) * chunk);
        REQUIRE_FALSE(st.ok());
        CHECK(st.error().message.find("free") != std::string::npos);
        CHECK(big.mapped_bytes() == 0);
        CHECK(pool.free_chunks() == total);
        must(big.resize(total * chunk));
        CHECK(pool.free_chunks() == 0);
    }
    SUBCASE("access_devices must include the pool's device") {
        CHECK_FALSE(VirtualBuffer::reserve(pool, chunk, {}).ok());
    }
    SUBCASE("a destroyed buffer returns its chunks") {
        {
            VirtualBuffer tmp = must(VirtualBuffer::reserve(pool, 2 * chunk, {0}));
            must(tmp.resize(2 * chunk));
            CHECK(pool.free_chunks() == total - 2);
        }
        CHECK(pool.free_chunks() == total);
    }
}

TEST_CASE("a graph captured once over a VirtualBuffer replays across random remaps") {
    ChunkPool pool = must(ChunkPool::create(0, size_t(32) << 20));
    const size_t chunk = pool.chunk_bytes();
    const size_t total = pool.total_chunks();
    constexpr size_t kActive = 2; // the graph increments these chunks
    REQUIRE(total > kActive);
    Stream s = must(Stream::create(0));
    VirtualBuffer vb = must(VirtualBuffer::reserve(pool, total * chunk, {0}));
    Checker check(total, chunk);

    must(vb.resize(kActive * chunk));
    for (size_t c = 0; c < kActive; ++c)
        check.fill(s, vb, c, uint32_t(c) << 24);
    Graph::begin_capture(s);
    am::test::increment(s.get(), as<uint32_t>(vb.data()), kActive * check.words_per_chunk);
    Graph graph = must(Graph::end_capture(s));

    std::mt19937 rng(11);
    size_t mapped = kActive;
    size_t remaps = 0;
    unsigned long long bad = 0;
    for (uint64_t round = 1; round <= 250; ++round) {
        // Shrink or grow anywhere (possibly unmapping the graph's chunks), then make sure the graph's chunks
        // are mapped again. Chunks that stayed mapped keep their data; the others get a fresh pattern.
        size_t first = rng() % (total + 1);
        size_t second = kActive + rng() % (total - kActive + 1);
        must(vb.resize(first * chunk));
        must(vb.resize(second * chunk));
        remaps += (first != mapped) + (second != first);
        for (size_t c = std::min({mapped, first, second}); c < second; ++c)
            check.fill(s, vb, c, uint32_t(rng()));
        mapped = second;

        graph.launch(s, round);
        for (size_t c = 0; c < kActive; ++c)
            check.expected(c) += 1;
        bad += check.mismatches(s, vb, mapped);
    }
    CHECK(bad == 0);
    CHECK(remaps >= 200);
    must(vb.resize(0));
    CHECK(pool.free_chunks() == total);
}

TEST_CASE("VirtualBuffer::resize zeroes recycled chunks") {
    ChunkPool pool = must(ChunkPool::create(0, size_t(4) << 20));
    const size_t chunk = pool.chunk_bytes();
    REQUIRE(pool.total_chunks() >= 2);
    Stream s = must(Stream::create(0));
    VirtualBuffer a = must(VirtualBuffer::reserve(pool, 2 * chunk, {0}));
    VirtualBuffer b = must(VirtualBuffer::reserve(pool, 2 * chunk, {0}));
    PinnedBuffer host = must(PinnedBuffer::create(2 * chunk));

    must(a.resize(2 * chunk));
    memset_async(a.data(), 0x5a, 2 * chunk, s);
    s.sync();
    must(a.resize(0));

    // Recycled chunks mapped into another buffer must be zeroed.
    must(b.resize(2 * chunk));
    copy_async(host.host(), b.data(), 2 * chunk, s);
    s.sync();
    const auto* bytes = as<uint8_t>(host.host());
    CHECK(std::all_of(bytes, bytes + 2 * chunk, [](uint8_t v) { return v == 0; }));

    // Partial grow preserves existing chunks and zeroes only the newly mapped tail.
    memset_async(b.data(), 0xab, 2 * chunk, s);
    s.sync();
    must(b.resize(chunk));
    must(b.resize(2 * chunk));
    copy_async(host.host(), b.data(), 2 * chunk, s);
    s.sync();
    CHECK(std::all_of(bytes, bytes + chunk, [](uint8_t v) { return v == 0xab; }));
    CHECK(std::all_of(bytes + chunk, bytes + 2 * chunk, [](uint8_t v) { return v == 0; }));
}
