// Needs two GPUs with P2P access between devices 0 and 1 (label `multigpu`).

#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "gpu_test.h"
#include "test_kernels.h"

#include <cstring>
#include <doctest.h>

using namespace am::gpu;
using am::test::as;
using am::test::must;

namespace {

void require_two_gpus_with_p2p() {
    std::vector<DeviceInfo> devices = must(list_devices());
    if (devices.size() < 2 || !can_access_peer(0, 1) || !can_access_peer(1, 0))
        FAIL("this test needs two GPUs with P2P access between devices 0 and 1 (found ", devices.size(),
             " devices); on a machine without them run `ctest -LE multigpu`");
}

} // namespace

TEST_CASE("enable_peer_access is idempotent") {
    require_two_gpus_with_p2p();
    for (int pass = 0; pass < 2; ++pass) {
        must(enable_peer_access(0, 1));
        must(enable_peer_access(1, 0));
    }
    CHECK_FALSE(enable_peer_access(0, 99).ok());
}

TEST_CASE("copy_peer_async matches for 4 B, 1 MiB and 64 MiB") {
    require_two_gpus_with_p2p();
    must(enable_peer_access(0, 1));
    must(enable_peer_access(1, 0));
    Stream s0 = must(Stream::create(0));
    Stream s1 = must(Stream::create(1));
    for (size_t bytes : {size_t(4), size_t(1) << 20, size_t(64) << 20}) {
        INFO("bytes = ", bytes);
        PinnedBuffer src = must(PinnedBuffer::create(bytes));
        PinnedBuffer dst = must(PinnedBuffer::create(bytes));
        auto* in = as<uint8_t>(src.host());
        for (size_t i = 0; i < bytes; ++i)
            in[i] = uint8_t(i * 13 + bytes);
        std::memset(dst.host(), 0, bytes);
        DeviceBuffer a = must(DeviceBuffer::create(0, bytes));
        DeviceBuffer b = must(DeviceBuffer::create(1, bytes));
        copy_async(a.data(), src.host(), bytes, s0);
        s0.sync();
        copy_peer_async(b.data(), 1, a.data(), 0, bytes, s1);
        copy_async(dst.host(), b.data(), bytes, s1);
        s1.sync();
        CHECK(std::memcmp(dst.host(), src.host(), bytes) == 0);
    }
}

TEST_CASE("a peer kernel reads a VirtualBuffer after remaps") {
    require_two_gpus_with_p2p();
    ChunkPool pool = must(ChunkPool::create(0, size_t(16) << 20));
    const size_t chunk = pool.chunk_bytes();
    const size_t words = chunk / sizeof(uint32_t);
    REQUIRE(pool.total_chunks() >= 4);
    VirtualBuffer vb = must(VirtualBuffer::reserve(pool, 4 * chunk, {0, 1}));
    Stream s0 = must(Stream::create(0));
    Stream s1 = must(Stream::create(1));
    PinnedBuffer base = must(PinnedBuffer::create(4 * sizeof(uint32_t)));
    PinnedBuffer bad = must(PinnedBuffer::create(sizeof(unsigned long long)));
    auto* expected = as<uint32_t>(base.host());
    auto* p = as<uint32_t>(vb.data());

    auto fill = [&](size_t from, size_t to) {
        set_device(0);
        for (size_t c = from; c < to; ++c) {
            expected[c] = uint32_t(0x01000000 * (c + 1) + to);
            am::test::fill_pattern(s0.get(), p + c * words, words, expected[c]);
        }
        s0.sync();
    };
    auto peer_mismatches = [&](size_t chunks) {
        *as<unsigned long long>(bad.host()) = 0;
        set_device(1);
        am::test::count_mismatches(s1.get(), p, words, chunks, as<uint32_t>(base.device_ptr()),
                                   as<unsigned long long>(bad.device_ptr()));
        s1.sync();
        set_device(0);
        return *as<unsigned long long>(bad.host());
    };

    must(vb.resize(2 * chunk));
    fill(0, 2);
    CHECK(peer_mismatches(2) == 0);

    // Chunk 1 is unmapped and chunks 1-3 are mapped again: the peer needs access to the new mappings.
    must(vb.resize(chunk));
    must(vb.resize(4 * chunk));
    fill(1, 4);
    CHECK(peer_mismatches(4) == 0);
}
