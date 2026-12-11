// expert_cache_classify against a host model of the cache (LRU among slots not used by the call, ties to the lowest
// slot), with the tables read back after every call; expert_cache_fetch against the host bytes.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/doorbell.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/expert_cache.h"
#include "kernels/kernels.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <doctest.h>
#include <random>
#include <set>
#include <vector>

using namespace am;
using am::test::must;

namespace {

template <typename T>
std::vector<T> download(const T* p, size_t n, const gpu::Stream& stream) {
    std::vector<T> v(n);
    gpu::copy_async(v.data(), p, n * sizeof(T), stream);
    stream.sync();
    return v;
}

// The cache rules, written plainly.
struct HostCache {
    int n_expert, n_slots;
    std::vector<int32_t> slot_of, owner;
    std::vector<uint64_t> usage;
    uint64_t step = kernels::kPrefillUsage;

    HostCache(int layers, int e, int slots)
        : n_expert(e), n_slots(slots), slot_of(size_t(layers * e), -1), owner(size_t(slots), -1),
          usage(size_t(slots), 0) {}

    struct Call {
        std::vector<int32_t> slot_ids, fetch_slots, fetch_experts;
        int active = 0;
    };

    Call classify(int pool_layer, const std::vector<int32_t>& ids, bool demote = false) {
        Call c;
        ++step;
        const int base = pool_layer * n_expert;
        const std::set<int32_t> active(ids.begin(), ids.end());
        std::vector<std::pair<int, uint64_t>> saved_hits;
        for (int32_t e : active) {
            if (e < 0)
                continue;
            ++c.active;
            const int s = slot_of[size_t(base + e)];
            if (s >= 0) {
                if (demote)
                    saved_hits.push_back({s, usage[size_t(s)]});
                usage[size_t(s)] = step;
            }
        }
        for (int32_t e : active) {
            if (e < 0 || slot_of[size_t(base + e)] >= 0)
                continue;
            int victim = -1;
            for (int s = 0; s < n_slots; ++s) {
                if (usage[size_t(s)] < step && (victim < 0 || usage[size_t(s)] < usage[size_t(victim)]))
                    victim = s;
            }
            REQUIRE(victim >= 0);
            if (owner[size_t(victim)] >= 0)
                slot_of[size_t(owner[size_t(victim)])] = -1;
            owner[size_t(victim)] = base + e;
            slot_of[size_t(base + e)] = victim;
            usage[size_t(victim)] = step;
            c.fetch_slots.push_back(victim);
            c.fetch_experts.push_back(e);
        }
        if (demote) {
            for (const auto& [s, u] : saved_hits)
                usage[size_t(s)] = u;
            for (int32_t s : c.fetch_slots)
                usage[size_t(s)] = kernels::kPrefillUsage;
        }
        for (int32_t e : ids)
            c.slot_ids.push_back(e < 0 ? -1 : slot_of[size_t(base + e)]);
        return c;
    }
};

// The device side: tables, fetch list, slot ids and counters in one buffer.
struct DeviceCache {
    gpu::DeviceBuffer buf;
    kernels::ExpertCacheTables t;
    kernels::ExpertFetchList fetch;
    int32_t* slot_ids;
    uint64_t* stats;
    size_t keys;

    DeviceCache(int layers, int n_expert, int n_slots, int max_routes, const gpu::Stream& stream)
        : buf(must(gpu::DeviceBuffer::create(0, size_t(1) << 20))), keys(size_t(layers * n_expert)) {
        auto* p = static_cast<std::byte*>(buf.data());
        size_t off = 0;
        auto take = [&](size_t bytes) {
            std::byte* r = p + off;
            off += (bytes + 255) / 256 * 256;
            REQUIRE(off <= buf.bytes());
            return r;
        };
        t.slot_of = reinterpret_cast<int32_t*>(take(keys * 4));
        t.owner = reinterpret_cast<int32_t*>(take(size_t(n_slots) * 4));
        t.usage = reinterpret_cast<uint64_t*>(take(size_t(n_slots) * 8));
        t.step = reinterpret_cast<uint64_t*>(take(8));
        auto* n_slots_dev = reinterpret_cast<int32_t*>(take(4));
        t.n_slots = n_slots_dev;
        fetch.slots = reinterpret_cast<int32_t*>(take(size_t(n_expert) * 4));
        fetch.experts = reinterpret_cast<int32_t*>(take(size_t(n_expert) * 4));
        fetch.count = reinterpret_cast<int32_t*>(take(4));
        slot_ids = reinterpret_cast<int32_t*>(take(size_t(max_routes) * 4));
        stats = reinterpret_cast<uint64_t*>(take(3 * 8));
        gpu::memset_async(buf.data(), 0, buf.bytes(), stream);
        gpu::memset_async(t.slot_of, 0xff, keys * 4, stream);
        gpu::memset_async(t.owner, 0xff, size_t(n_slots) * 4, stream);
        const uint64_t init_step = kernels::kPrefillUsage;
        gpu::copy_async(t.step, &init_step, sizeof(init_step), stream);
        const int32_t ns = n_slots;
        gpu::copy_async(n_slots_dev, &ns, sizeof(ns), stream);
        stream.sync();
    }
};

// One call on both sides, then every table, the slot ids, the fetch list and the counters must agree, and the slot
// table must be a bijection between present keys and owned slots.
void check_call(HostCache& host, DeviceCache& dev, int pool_layer, const std::vector<int32_t>& ids,
                const gpu::Stream& stream, uint64_t& calls, uint64_t& active, uint64_t& misses, bool demote = false) {
    gpu::DeviceBuffer d_ids = must(gpu::DeviceBuffer::create(0, ids.size() * 4));
    gpu::copy_async(d_ids.data(), ids.data(), ids.size() * 4, stream);
    kernels::expert_cache_classify(dev.t, pool_layer, host.n_expert, static_cast<const int32_t*>(d_ids.data()),
                                   int(ids.size()), dev.slot_ids, dev.fetch, dev.stats, stream.get(), demote);
    const HostCache::Call want = host.classify(pool_layer, ids, demote);
    calls += 1;
    active += uint64_t(want.active);
    misses += want.fetch_slots.size();

    CHECK(download(dev.slot_ids, ids.size(), stream) == want.slot_ids);
    const int32_t count = download(dev.fetch.count, 1, stream)[0];
    REQUIRE(count == int32_t(want.fetch_slots.size()));
    CHECK(download(dev.fetch.slots, size_t(count), stream) == want.fetch_slots);
    CHECK(download(dev.fetch.experts, size_t(count), stream) == want.fetch_experts);
    const auto slot_of = download(dev.t.slot_of, dev.keys, stream);
    const auto owner = download(dev.t.owner, size_t(host.n_slots), stream);
    CHECK(slot_of == host.slot_of);
    CHECK(owner == host.owner);
    CHECK(download(dev.t.usage, size_t(host.n_slots), stream) == host.usage);
    CHECK(download(dev.t.step, 1, stream)[0] == host.step);
    CHECK(download(dev.stats, 3, stream) == std::vector<uint64_t>{calls, active, misses});

    int present = 0, owned = 0;
    for (size_t k = 0; k < slot_of.size(); ++k) {
        if (slot_of[k] < 0)
            continue;
        ++present;
        CHECK(owner[size_t(slot_of[k])] == int32_t(k));
    }
    for (size_t s = 0; s < owner.size(); ++s) {
        if (owner[s] < 0)
            continue;
        ++owned;
        CHECK(slot_of[size_t(owner[s])] == int32_t(s));
    }
    CHECK(present == owned);
    // The call's own experts are all resident afterwards: it never evicted one of them.
    for (int32_t e : ids)
        CHECK((e < 0 || slot_of[size_t(pool_layer * host.n_expert + e)] >= 0));
}

} // namespace

TEST_CASE("expert_cache_classify: scripted LRU at the floor") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int E = 8;
    HostCache host(2, E, E);
    DeviceCache dev(2, E, E, 64, stream);
    uint64_t calls = 0, active = 0, misses = 0;

    // Empty slots go first, lowest slot first, misses in expert order.
    check_call(host, dev, 0, {3, 1}, stream, calls, active, misses);
    CHECK(host.slot_of[1] == 0);
    CHECK(host.slot_of[3] == 1);
    // A hit only restamps its slot.
    check_call(host, dev, 0, {1, -1}, stream, calls, active, misses);
    CHECK(misses == 2);
    // A call touching every expert of layer 1 fills the 6 empty slots, then evicts layer 0's expert 3 (slot 1, used
    // at step 1) before expert 1 (slot 0, step 2).
    check_call(host, dev, 1, {0, 1, 2, 3, 4, 5, 6, 7, 7, 0}, stream, calls, active, misses);
    CHECK(host.slot_of[3] == -1);
    CHECK(host.slot_of[1] == -1);
    CHECK(host.owner[1] == E + 6);
    CHECK(host.owner[0] == E + 7);
    // Layer 1's experts 2 and 5 are used again; layer 0's expert 3 then takes the least recently used other slot.
    check_call(host, dev, 1, {2, 5}, stream, calls, active, misses);
    check_call(host, dev, 0, {3, -1}, stream, calls, active, misses);
    CHECK(host.slot_of[3] == 0);
    CHECK(host.slot_of[E + 2] >= 0);
    CHECK(host.slot_of[E + 5] >= 0);
    // All inactive: a call with no work still counts and changes no slot.
    check_call(host, dev, 0, {-1, -1}, stream, calls, active, misses);
}

TEST_CASE("expert_cache_classify: random calls at and above the floor match the host model") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int E = 16, top_k = 4, layers = 3;
    for (const int n_slots : {E, E + 5, 3 * E}) {
        CAPTURE(n_slots);
        HostCache host(layers, E, n_slots);
        DeviceCache dev(layers, E, n_slots, 32 * top_k, stream);
        uint64_t calls = 0, active = 0, misses = 0;
        std::mt19937 rng{uint32_t(n_slots)};
        for (int call = 0; call < 200; ++call) {
            const int n_tokens = std::uniform_int_distribution<int>(1, 32)(rng);
            std::vector<int32_t> ids;
            for (int t = 0; t < n_tokens; ++t) {
                std::vector<int32_t> pool(E);
                for (int e = 0; e < E; ++e)
                    pool[size_t(e)] = e;
                std::shuffle(pool.begin(), pool.end(), rng);
                for (int j = 0; j < top_k; ++j)
                    ids.push_back(std::uniform_int_distribution<int>(0, 9)(rng) == 0 ? -1 : pool[size_t(j)]);
            }
            check_call(host, dev, std::uniform_int_distribution<int>(0, layers - 1)(rng), ids, stream, calls, active,
                       misses);
        }
    }
}

TEST_CASE("expert_cache_fetch copies the listed experts from pinned host memory into their slots") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int E = 6, n_slots = 5;
    // Three matrices: one under a 16 KiB chunk, one over several chunks with a partial last one, one exact.
    const uint64_t bytes[3] = {4096 + 16, 3 * 16384 + 4096 + 48, 16384};
    std::vector<gpu::PinnedBuffer> banks;
    std::vector<gpu::DeviceBuffer> slots;
    std::vector<kernels::ExpertMatrixCopy> m;
    std::mt19937 rng(7);
    for (const uint64_t b : bytes) {
        banks.push_back(must(gpu::PinnedBuffer::create(b * E)));
        auto* h = static_cast<uint8_t*>(banks.back().host());
        for (uint64_t i = 0; i < b * E; ++i)
            h[i] = uint8_t(rng());
        slots.push_back(must(gpu::DeviceBuffer::create(0, b * n_slots)));
        gpu::memset_async(slots.back().data(), 0, b * n_slots, stream);
        m.push_back({banks.back().device_ptr(), slots.back().data(), b});
    }
    gpu::DeviceBuffer list = must(gpu::DeviceBuffer::create(0, 256));
    const kernels::ExpertFetchList fetch{static_cast<int32_t*>(list.data()), static_cast<int32_t*>(list.data()) + 8,
                                         static_cast<int32_t*>(list.data()) + 16};

    // Expert e in slot s for each listed pair; slot 2 is never written.
    const std::vector<int32_t> fetch_slots{4, 0, 3, 1}, fetch_experts{5, 2, 0, 3};
    std::vector<std::vector<uint8_t>> want(3);
    for (size_t p = 0; p < 3; ++p)
        want[p].assign(bytes[p] * n_slots, 0);
    for (const int n_blocks : {1, 3, 68}) {
        CAPTURE(n_blocks);
        for (int count = 0; count <= int(fetch_slots.size()); ++count) {
            CAPTURE(count);
            gpu::copy_async(fetch.slots, fetch_slots.data(), fetch_slots.size() * 4, stream);
            gpu::copy_async(fetch.experts, fetch_experts.data(), fetch_experts.size() * 4, stream);
            gpu::copy_async(fetch.count, &count, 4, stream);
            kernels::expert_cache_fetch(m.data(), 3, fetch, n_blocks, stream.get());
            for (size_t p = 0; p < 3; ++p) {
                if (count > 0) {
                    const size_t i = size_t(count - 1);
                    std::memcpy(want[p].data() + size_t(fetch_slots[i]) * bytes[p],
                                static_cast<const uint8_t*>(banks[p].host()) + size_t(fetch_experts[i]) * bytes[p],
                                bytes[p]);
                }
                CHECK(download(static_cast<const uint8_t*>(slots[p].data()), want[p].size(), stream) == want[p]);
            }
        }
        for (auto& w : want)
            std::fill(w.begin(), w.end(), uint8_t(0));
        for (size_t p = 0; p < 3; ++p)
            gpu::memset_async(slots[p].data(), 0, bytes[p] * n_slots, stream);
    }
}

TEST_CASE("expert_cache_classify: demote=true stamps misses with kPrefillUsage and evicts 0 -> 1 -> >=2") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int E = 4, n_slots = 6;
    HostCache host(2, E, n_slots);
    DeviceCache dev(2, E, n_slots, 32, stream);
    uint64_t calls = 0, active = 0, misses = 0;

    // Decode step 1: load layer 0 experts 0, 1 into slots 0, 1 (usage = 2).
    check_call(host, dev, 0, {0, 1}, stream, calls, active, misses, /*demote=*/false);
    CHECK(host.usage[0] == 2);
    CHECK(host.usage[1] == 2);

    // Routed prefill (demote=true) on layer 0 touching {0, 2, 3}:
    // - expert 0 is a hit: preserves usage 2!
    // - experts 2, 3 are misses: fill empty slots 2, 3 and get usage = kPrefillUsage (1)!
    // - slots 4, 5 remain empty (usage = 0).
    check_call(host, dev, 0, {0, 2, 3}, stream, calls, active, misses, /*demote=*/true);
    CHECK(host.usage[0] == 2);
    CHECK(host.usage[1] == 2);
    CHECK(host.usage[2] == kernels::kPrefillUsage);
    CHECK(host.usage[3] == kernels::kPrefillUsage);
    CHECK(host.usage[4] == 0);
    CHECK(host.usage[5] == 0);

    // Decode step on layer 1 touching all 4 experts {0, 1, 2, 3}:
    // Must evict empty slots 4, 5 (usage 0) first, then demoted slots 2, 3 (usage 1), preserving decode slots 0, 1!
    check_call(host, dev, 1, {0, 1, 2, 3}, stream, calls, active, misses, /*demote=*/false);
    CHECK(host.slot_of[0] == 0); // layer 0 decode expert 0 survived
    CHECK(host.slot_of[1] == 1); // layer 0 decode expert 1 survived
    CHECK(host.slot_of[2] == -1);
    CHECK(host.slot_of[3] == -1);
    CHECK(host.owner[4] == E + 0);
    CHECK(host.owner[5] == E + 1);
    CHECK(host.owner[2] == E + 2);
    CHECK(host.owner[3] == E + 3);
}

TEST_CASE("expert_cache_stream_load copies cached experts D2D and misses H2D without mutating slot_of") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int E = 6, n_slots = 4, n_layers = 2, pool_layer = 1;
    const uint64_t bytes[3] = {4096 + 16, 2 * 16384 + 64, 16384};
    std::vector<gpu::PinnedBuffer> host_banks;
    std::vector<gpu::DeviceBuffer> cache_slots, dst_stage;
    std::vector<kernels::ExpertStreamMatrix> mats;
    std::mt19937 rng(99);
    for (const uint64_t b : bytes) {
        host_banks.push_back(must(gpu::PinnedBuffer::create(b * E)));
        auto* h = static_cast<uint8_t*>(host_banks.back().host());
        for (uint64_t i = 0; i < b * E; ++i)
            h[i] = uint8_t(rng());
        cache_slots.push_back(must(gpu::DeviceBuffer::create(0, b * n_slots)));
        // Fill cache_slots with distinct bytes so we can tell D2D apart from H2D.
        std::vector<uint8_t> cdata(b * n_slots);
        for (uint64_t i = 0; i < b * n_slots; ++i)
            cdata[i] = uint8_t(rng() ^ 0xa5u);
        gpu::copy_async(cache_slots.back().data(), cdata.data(), cdata.size(), stream);
        dst_stage.push_back(must(gpu::DeviceBuffer::create(0, b * E)));
        mats.push_back({host_banks.back().device_ptr(), cache_slots.back().data(), dst_stage.back().data(), b});
    }
    // Pool layer 1: experts 1, 3, 5 cached in slots 2, 0, 3; experts 0, 2, 4 uncached (-1).
    std::vector<int32_t> slot_of(n_layers * E, -1);
    slot_of[pool_layer * E + 1] = 2;
    slot_of[pool_layer * E + 3] = 0;
    slot_of[pool_layer * E + 5] = 3;
    gpu::DeviceBuffer d_slot_of = must(gpu::DeviceBuffer::create(0, slot_of.size() * sizeof(int32_t)));
    gpu::copy_async(d_slot_of.data(), slot_of.data(), slot_of.size() * sizeof(int32_t), stream);

    for (const int n_blocks : {1, 4, 68}) {
        CAPTURE(n_blocks);
        for (size_t p = 0; p < 3; ++p)
            gpu::memset_async(dst_stage[p].data(), 0, bytes[p] * E, stream);
        kernels::expert_cache_stream_load(mats.data(), 3, static_cast<const int32_t*>(d_slot_of.data()), pool_layer, E,
                                          n_blocks, stream.get());
        for (size_t p = 0; p < 3; ++p) {
            const auto got = download(static_cast<const uint8_t*>(dst_stage[p].data()), bytes[p] * E, stream);
            const auto cbytes =
                download(static_cast<const uint8_t*>(cache_slots[p].data()), bytes[p] * n_slots, stream);
            const auto* hbytes = static_cast<const uint8_t*>(host_banks[p].host());
            for (int e = 0; e < E; ++e) {
                const int s = slot_of[size_t(pool_layer * E + e)];
                const uint8_t* want = s >= 0 ? cbytes.data() + size_t(s) * bytes[p] : hbytes + size_t(e) * bytes[p];
                CHECK(std::memcmp(got.data() + size_t(e) * bytes[p], want, bytes[p]) == 0);
            }
        }
    }
    CHECK(download(static_cast<const int32_t*>(d_slot_of.data()), slot_of.size(), stream) == slot_of);
}

TEST_CASE("expert_cache_classify: hybrid split Q16 credit, recency admission, and GPU fast-path") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int E = 8, n_slots = 8, n_layers = 1, n_embd = 16;

    DeviceCache dev(n_layers, E, n_slots, 32, stream);
    gpu::DeviceBuffer d_last_seen = must(gpu::DeviceBuffer::create(0, n_layers * E * sizeof(uint64_t)));
    gpu::DeviceBuffer d_credit = must(gpu::DeviceBuffer::create(0, n_layers * sizeof(uint32_t)));
    gpu::DeviceBuffer d_share = must(gpu::DeviceBuffer::create(0, sizeof(uint32_t)));
    gpu::DeviceBuffer d_x = must(gpu::DeviceBuffer::create(0, n_embd * sizeof(float)));
    gpu::DeviceBuffer d_w = must(gpu::DeviceBuffer::create(0, 8 * sizeof(float)));
    gpu::memset_async(d_last_seen.data(), 0, n_layers * E * sizeof(uint64_t), stream);
    gpu::memset_async(d_credit.data(), 0, n_layers * sizeof(uint32_t), stream);

    const std::vector<float> hx(n_embd, 1.5f);
    const std::vector<float> hw = {0.25f, 0.75f, 0.5f, 0.5f};
    gpu::copy_async(d_x.data(), hx.data(), hx.size() * sizeof(float), stream);
    gpu::copy_async(d_w.data(), hw.data(), hw.size() * sizeof(float), stream);

    dev.t.last_seen_step = static_cast<uint64_t*>(d_last_seen.data());
    dev.t.fetch_credit_q16 = static_cast<uint32_t*>(d_credit.data());
    gpu::DeviceBuffer d_ids = must(gpu::DeviceBuffer::create(0, 32 * sizeof(int32_t)));

    gpu::PinnedBuffer pin = must(gpu::PinnedBuffer::create(4096));
    std::memset(pin.host(), 0, 4096);
    auto* base = static_cast<std::byte*>(pin.host());
    auto* mb = new (base) kernels::ExpertCpuMailbox{};
    mb->cpu_ids = reinterpret_cast<int32_t*>(base + 256);
    mb->cpu_weights = reinterpret_cast<float*>(base + 512);
    mb->x_pinned = reinterpret_cast<float*>(base + 1024);
    mb->cpu_out = reinterpret_cast<float*>(base + 2048);

    gpu::Doorbell done_db = must(gpu::Doorbell::create());

    // Share = 0.25 (16384 in Q16): 1 miss per step -> fetches on step 4, 8 (exact carried credit!).
    const uint32_t share_q16 = 16384u;
    gpu::copy_async(d_share.data(), &share_q16, sizeof(share_q16), stream);
    stream.sync();

    auto run_split = [&](uint64_t seq, const std::vector<int32_t>& ids) {
        mb->step_seq = seq;
        gpu::copy_async(d_ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
        kernels::ExpertSplitParams sp{
            .fetch_share_q16 = static_cast<const uint32_t*>(d_share.data()),
            .mailbox = mb,
            .done_doorbell_ptr = done_db.ptr(),
            .x = static_cast<const float*>(d_x.data()),
            .topk_weights = static_cast<const float*>(d_w.data()),
            .n_tokens = 1,
            .n_embd = n_embd,
            .layer = 3,
        };
        kernels::expert_cache_classify(dev.t, 0, E, static_cast<const int32_t*>(d_ids.data()), int(ids.size()),
                                       dev.slot_ids, dev.fetch, dev.stats, stream.get(), false, &sp);
        stream.sync();
        int32_t fc = -1;
        gpu::copy_async(&fc, dev.fetch.count, sizeof(fc), stream);
        stream.sync();
        return fc;
    };

    // Steps 1..3: 1 miss each -> credit 0.25, 0.50, 0.75 -> 0 fetches, 1 CPU miss each.
    // Expert 5 is routed at step 1 and step 2 (recency = 3); expert 2 at step 3 (recency = 4).
    CHECK(run_split(1, {5}) == 0);
    CHECK(mb->cpu_count == 1);
    CHECK(mb->cpu_ids[0] == 5);
    CHECK(mb->req == ((1ull << 16) | 3ull));
    CHECK(done_db.load() == 0); // CPU path: GPU did not ring done_db

    CHECK(run_split(2, {5}) == 0);
    CHECK(mb->cpu_count == 1);
    CHECK(mb->req == ((2ull << 16) | 3ull));

    CHECK(run_split(3, {2}) == 0);
    CHECK(mb->cpu_count == 1);
    CHECK(mb->req == ((3ull << 16) | 3ull));

    // Step 4: misses {0, 5, 2} -> credit 0.75 + 3*0.25 = 1.50 -> 1 fetch!
    // Expert 2 was seen most recently (step 4), ahead of 5 (step 3) and 0 (never = 0).
    // So recency-ordered admission MUST fetch expert 2, leaving {0, 5} on CPU!
    CHECK(run_split(4, {0, 5, 2}) == 1);
    int32_t fetched_e = -1;
    gpu::copy_async(&fetched_e, dev.fetch.experts, sizeof(fetched_e), stream);
    stream.sync();
    CHECK(fetched_e == 2);
    CHECK(mb->cpu_count == 2);
    CHECK(mb->cpu_ids[0] == 0);
    CHECK(mb->cpu_ids[1] == 5);
    CHECK(mb->cpu_ids[2] == -1); // expert 2 was fetched!

    // Step 5: route ONLY expert 2 (now a cache hit!) -> n_cpu == 0 -> GPU fast-path rings done_db directly,
    // AND carried credit (0.50 left over from step 4) must survive the 0-miss step!
    CHECK(run_split(5, {2}) == 0);
    CHECK(mb->cpu_count == 0);
    CHECK(done_db.load() == 5);

    // Step 6: 2 misses {0, 5} -> carried 0.50 + 2*0.25 = 1.00 -> MUST fetch 1 expert (proves credit survived step 5).
    CHECK(run_split(6, {0, 5}) == 1);
    CHECK(mb->cpu_count == 1);
}

TEST_CASE("expert_cache_classify: rank_by_frequency fetches most-routed misses with demote and leaves credit intact") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    constexpr int E = 8, n_slots = 8, n_layers = 1, n_embd = 16;

    DeviceCache dev(n_layers, E, n_slots, 64, stream);
    gpu::DeviceBuffer d_last_seen = must(gpu::DeviceBuffer::create(0, n_layers * E * sizeof(uint64_t)));
    gpu::DeviceBuffer d_credit = must(gpu::DeviceBuffer::create(0, n_layers * sizeof(uint32_t)));
    gpu::DeviceBuffer d_share = must(gpu::DeviceBuffer::create(0, sizeof(uint32_t)));
    gpu::DeviceBuffer d_x = must(gpu::DeviceBuffer::create(0, 8 * n_embd * sizeof(float)));
    gpu::DeviceBuffer d_w = must(gpu::DeviceBuffer::create(0, 16 * sizeof(float)));
    gpu::DeviceBuffer d_ids = must(gpu::DeviceBuffer::create(0, 16 * sizeof(int32_t)));
    gpu::memset_async(d_last_seen.data(), 0, n_layers * E * sizeof(uint64_t), stream);

    // Seed decode carried credit to 12345; frequency-ranked routed prefill must not touch it.
    const uint32_t init_credit = 12345u;
    gpu::copy_async(d_credit.data(), &init_credit, sizeof(init_credit), stream);
    const uint32_t share_q16 = 32768u; // 0.5 -> 2 of 4 misses fetched
    gpu::copy_async(d_share.data(), &share_q16, sizeof(share_q16), stream);

    dev.t.last_seen_step = static_cast<uint64_t*>(d_last_seen.data());
    dev.t.fetch_credit_q16 = static_cast<uint32_t*>(d_credit.data());

    // Pre-warm expert 0 as a decode hit (usage = 2).
    const std::vector<int32_t> warm_ids = {0};
    gpu::copy_async(d_ids.data(), warm_ids.data(), warm_ids.size() * sizeof(int32_t), stream);
    kernels::expert_cache_classify(dev.t, 0, E, static_cast<const int32_t*>(d_ids.data()), 1, dev.slot_ids, dev.fetch,
                                   dev.stats, stream.get(), /*demote=*/false);

    gpu::PinnedBuffer pin = must(gpu::PinnedBuffer::create(4096));
    std::memset(pin.host(), 0, 4096);
    auto* base = static_cast<std::byte*>(pin.host());
    auto* mb = new (base) kernels::ExpertCpuMailbox{};
    mb->cpu_ids = reinterpret_cast<int32_t*>(base + 256);
    mb->cpu_weights = reinterpret_cast<float*>(base + 512);
    mb->x_pinned = reinterpret_cast<float*>(base + 1024);
    mb->cpu_out = reinterpret_cast<float*>(base + 2048);
    mb->step_seq = 1;
    gpu::Doorbell done_db = must(gpu::Doorbell::create());

    // 10 routes: expert 0 (hit, freq 2); misses: expert 6 (freq 4), expert 3 (freq 2), expert 1 (freq 1), expert 5
    // (freq 1). With share=0.5, the 2 most-routed misses {6, 3} must be fetched (and demoted to kPrefillUsage), while
    // {1, 5} go to CPU.
    const std::vector<int32_t> ids = {0, 0, 6, 6, 6, 6, 3, 3, 1, 5};
    gpu::copy_async(d_ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
    kernels::ExpertSplitParams sp{
        .fetch_share_q16 = static_cast<const uint32_t*>(d_share.data()),
        .mailbox = mb,
        .done_doorbell_ptr = done_db.ptr(),
        .x = static_cast<const float*>(d_x.data()),
        .topk_weights = static_cast<const float*>(d_w.data()),
        .n_tokens = 5,
        .n_embd = n_embd,
        .layer = 0,
        .rank_by_frequency = true,
    };
    kernels::expert_cache_classify(dev.t, 0, E, static_cast<const int32_t*>(d_ids.data()), int(ids.size()),
                                   dev.slot_ids, dev.fetch, dev.stats, stream.get(), /*demote=*/true, &sp);
    stream.sync();

    CHECK(download(dev.fetch.count, 1, stream)[0] == 2);
    const auto fetched = download(dev.fetch.experts, 2, stream);
    CHECK(fetched[0] == 6);
    CHECK(fetched[1] == 3);
    CHECK(mb->cpu_count == 2);
    CHECK(mb->cpu_ids[8] == 1);
    CHECK(mb->cpu_ids[9] == 5);
    CHECK(mb->cpu_ids[2] == -1); // expert 6 fetched on GPU

    // Hit expert 0 preserved usage 2; fetched misses stamped with kPrefillUsage; decode credit untouched.
    const auto usage = download(dev.t.usage, n_slots, stream);
    const auto fslots = download(dev.fetch.slots, 2, stream);
    CHECK(usage[0] == 2);
    CHECK(usage[size_t(fslots[0])] == kernels::kPrefillUsage);
    CHECK(usage[size_t(fslots[1])] == kernels::kPrefillUsage);
    CHECK(download(static_cast<const uint32_t*>(d_credit.data()), 1, stream)[0] == init_credit);
}

TEST_CASE("expert_cache_classify: with capacity for every key, an all-resident call skips the LRU path") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int n_expert = 8, n_slots = 8, n_layers = 1;
    DeviceCache dev(n_layers, n_expert, n_slots, 16, stream);

    // Every key mapped to its own slot, as after enough traffic on a pool whose capacity covers all experts.
    std::vector<int32_t> slot_of(n_expert), owner(n_expert);
    for (int i = 0; i < n_expert; ++i)
        slot_of[size_t(i)] = owner[size_t(i)] = i;
    gpu::copy_async(dev.t.slot_of, slot_of.data(), slot_of.size() * 4, stream);
    gpu::copy_async(dev.t.owner, owner.data(), owner.size() * 4, stream);

    const std::vector<int32_t> ids{3, 0, 7, 3, -1, 5, 1, 2};
    gpu::DeviceBuffer d_ids = must(gpu::DeviceBuffer::create(0, ids.size() * 4));
    gpu::copy_async(d_ids.data(), ids.data(), ids.size() * 4, stream);

    kernels::expert_cache_classify(dev.t, 0, n_expert, static_cast<const int32_t*>(d_ids.data()), int(ids.size()),
                                   dev.slot_ids, dev.fetch, dev.stats, stream.get(), false, nullptr,
                                   n_layers * n_expert, int(ids.size()));
    std::vector<int32_t> want;
    for (int32_t e : ids)
        want.push_back(e < 0 ? -1 : e);
    CHECK(download(dev.slot_ids, ids.size(), stream) == want);
    CHECK(download(dev.fetch.count, 1, stream)[0] == 0);
    // The fast path leaves the LRU tables alone (nothing can be evicted while capacity covers every key).
    CHECK(download(dev.t.usage, n_slots, stream) == std::vector<uint64_t>(n_slots, 0));
    CHECK(download(dev.t.slot_of, n_expert, stream) == slot_of);
    CHECK(download(dev.t.owner, n_expert, stream) == owner);
    CHECK(download(dev.stats, 3, stream) == std::vector<uint64_t>{1, uint64_t(ids.size() - 1), 0});

    // One routed expert is not resident: the call takes the slow path and fetches it into the one empty slot.
    const int32_t empty = 7;
    gpu::copy_async(dev.t.owner + empty, &empty, sizeof(empty), stream);
    const int32_t missing = -1;
    gpu::copy_async(dev.t.slot_of + empty, &missing, sizeof(missing), stream);
    const std::vector<int32_t> miss_ids{empty};
    gpu::copy_async(d_ids.data(), miss_ids.data(), miss_ids.size() * 4, stream);
    kernels::expert_cache_classify(dev.t, 0, n_expert, static_cast<const int32_t*>(d_ids.data()), int(miss_ids.size()),
                                   dev.slot_ids, dev.fetch, dev.stats, stream.get(), false, nullptr,
                                   n_layers * n_expert, int(ids.size()));
    const int32_t victim = download(dev.fetch.slots, 1, stream)[0];
    CHECK(download(dev.slot_ids, 1, stream)[0] == victim);
    CHECK(download(dev.fetch.count, 1, stream)[0] == 1);
    CHECK(download(dev.fetch.experts, 1, stream)[0] == empty);
}

TEST_CASE("expert_cache_classify: the fast path is gated to decode-width route counts") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    constexpr int n_expert = 8, n_slots = 8, n_layers = 1;
    DeviceCache dev(n_layers, n_expert, n_slots, 16, stream);
    std::vector<int32_t> slot_of(n_expert), owner(n_expert);
    for (int i = 0; i < n_expert; ++i)
        slot_of[size_t(i)] = owner[size_t(i)] = i;
    gpu::copy_async(dev.t.slot_of, slot_of.data(), slot_of.size() * 4, stream);
    gpu::copy_async(dev.t.owner, owner.data(), owner.size() * 4, stream);

    const std::vector<int32_t> ids{0, 1};
    gpu::DeviceBuffer d_ids = must(gpu::DeviceBuffer::create(0, ids.size() * 4));
    gpu::copy_async(d_ids.data(), ids.data(), ids.size() * 4, stream);

    // Above the decode-width limit the original scan runs: it advances *step and stamps the hits' usage.
    kernels::expert_cache_classify(dev.t, 0, n_expert, static_cast<const int32_t*>(d_ids.data()), int(ids.size()),
                                   dev.slot_ids, dev.fetch, dev.stats, stream.get(), false, nullptr,
                                   n_layers * n_expert, /*decode_route_limit=*/1);
    CHECK(download(dev.t.step, 1, stream)[0] == 2);
    CHECK(download(dev.t.usage, n_slots, stream)[0] == 2);
    CHECK(download(dev.t.usage, n_slots, stream)[1] == 2);

    // At the limit the per-route fast path maps the ids and leaves the LRU tables alone.
    gpu::memset_async(dev.t.usage, 0, size_t(n_slots) * sizeof(uint64_t), stream);
    kernels::expert_cache_classify(dev.t, 0, n_expert, static_cast<const int32_t*>(d_ids.data()), int(ids.size()),
                                   dev.slot_ids, dev.fetch, dev.stats, stream.get(), false, nullptr,
                                   n_layers * n_expert, /*decode_route_limit=*/2);
    CHECK(download(dev.slot_ids, ids.size(), stream) == ids);
    CHECK(download(dev.fetch.count, 1, stream)[0] == 0);
    CHECK(download(dev.t.step, 1, stream)[0] == 2);
    CHECK(download(dev.t.usage, n_slots, stream) == std::vector<uint64_t>(n_slots, 0));
}
