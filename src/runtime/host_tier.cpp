#include "runtime/host_tier.h"

#include "base/host_memory.h"
#include "base/log.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "runtime/pool_internal.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace am {

namespace runtime_detail {

void HostUnits::attach(HostTier& t, size_t unit, const char* what) {
    if (tier != nullptr)
        fatal("{}::attach_host: already attached", what);
    if (unit == 0 || unit > t.block_bytes())
        fatal("{}::attach_host: a {} B unit doesn't fit the tier's {} B blocks", what, unit, t.block_bytes());
    tier = &t;
    unit_bytes = unit;
    per_block = int(t.block_bytes() / unit);
}

int HostUnits::allocate(const char* what) {
    if (tier == nullptr)
        fatal("{}::allocate_host: no RAM tier attached", what);
    int block = -1;
    for (const auto& [b, n] : blocks)
        if (n < per_block) {
            block = b;
            break;
        }
    if (block < 0) {
        block = tier->acquire();
        if (block < 0)
            return -1;
        blocks[block] = 0;
    }
    const size_t first = size_t(block) * size_t(per_block);
    if (used.size() < first + size_t(per_block))
        used.resize(first + size_t(per_block), 0);
    for (int i = 0; i < per_block; ++i)
        if (!used[first + size_t(i)]) {
            used[first + size_t(i)] = 1;
            ++blocks[block];
            ++n_used;
            return int(first) + i;
        }
    fatal("{}::allocate_host: block {} miscounted", what, block);
}

void HostUnits::release(int id, const char* what) {
    if (id < 0 || size_t(id) >= used.size() || !used[size_t(id)])
        fatal("{}::release_host: {} is not allocated", what, id);
    used[size_t(id)] = 0;
    --n_used;
    const int block = id / per_block;
    if (--blocks[block] == 0) {
        blocks.erase(block);
        tier->release(block);
    }
}

char* HostUnits::ptr(int id, const char* what) const {
    if (id < 0 || size_t(id) >= used.size() || !used[size_t(id)])
        fatal("{}: RAM unit {} is not allocated", what, id);
    return tier->block(id / per_block) + size_t(id % per_block) * unit_bytes;
}

void copy_units(const HostUnits& host, char* vram_base, std::span<const int32_t> vram,
                std::span<const int32_t> host_ids, bool to_host, const gpu::Stream& stream, const char* what) {
    if (vram.size() != host_ids.size())
        fatal("{}: {} VRAM ids for {} RAM ids", what, vram.size(), host_ids.size());
    size_t i = 0;
    while (i < vram.size()) {
        size_t n = 1;
        while (i + n < vram.size() && vram[i + n] == vram[i] + int32_t(n) &&
               host_ids[i + n] == host_ids[i] + int32_t(n) &&
               host_ids[i + n] / host.per_block == host_ids[i] / host.per_block)
            ++n;
        char* h = host.ptr(host_ids[i], what);
        char* d = vram_base + size_t(vram[i]) * host.unit_bytes;
        if (to_host)
            gpu::copy_async(h, d, n * host.unit_bytes, stream);
        else
            gpu::copy_async(d, h, n * host.unit_bytes, stream);
        i += n;
    }
}

Result<gpu::ChunkPool> create_private_pool(int device, size_t min_bytes) {
    AM_TRY(const auto devices, gpu::list_devices());
    if (device < 0 || device >= int(devices.size()))
        return make_error("invalid CUDA device {} ({} visible)", device, devices.size());
    const size_t gran = devices[size_t(device)].vram_granularity;
    if (gran == 0 || min_bytes > SIZE_MAX - gran)
        return make_error("ChunkPool size overflow ({} B, granularity {} B)", min_bytes, gran);
    const size_t pool_bytes = std::max(gran, (min_bytes + gran - 1) / gran * gran);
    return gpu::ChunkPool::create(device, pool_bytes);
}

} // namespace runtime_detail

using runtime_detail::pop_free;
using runtime_detail::push_free;

struct HostTier::Impl {
    uint64_t budget = 0;
    size_t block = 0;
    uint64_t keep_free_ram = 0;
    std::vector<gpu::PinnedBuffer> blocks;
    std::vector<uint8_t> in_use;
    int n_used = 0;
};

HostTier::HostTier(uint64_t budget_bytes, size_t block_bytes, uint64_t keep_free_ram_bytes)
    : impl_(std::make_unique<Impl>()) {
    if (block_bytes == 0)
        fatal("HostTier: zero block size");
    impl_->budget = budget_bytes;
    impl_->block = block_bytes;
    impl_->keep_free_ram = keep_free_ram_bytes;
}
HostTier::HostTier(HostTier&&) noexcept = default;
HostTier& HostTier::operator=(HostTier&&) noexcept = default;
HostTier::~HostTier() = default;

uint64_t HostTier::budget_bytes() const {
    return impl_->budget;
}

size_t HostTier::block_bytes() const {
    return impl_->block;
}

uint64_t HostTier::pinned_bytes() const {
    return uint64_t(impl_->blocks.size()) * impl_->block;
}

uint64_t HostTier::used_bytes() const {
    return uint64_t(impl_->n_used) * impl_->block;
}

int HostTier::acquire() {
    Impl& m = *impl_;
    int id = -1;
    for (size_t i = 0; i < m.in_use.size() && id < 0; ++i)
        if (!m.in_use[i])
            id = int(i);
    if (id < 0) {
        if (pinned_bytes() + m.block > m.budget)
            return -1;
        if (m.keep_free_ram > 0) {
            const Result<uint64_t> avail = available_ram_bytes();
            if (!avail || avail.value() < m.keep_free_ram || m.block > avail.value() - m.keep_free_ram)
                return -1;
        }
        Result<gpu::PinnedBuffer> b = gpu::PinnedBuffer::create(m.block);
        if (!b) {
            log_warn("RAM tier: pinning a {} MiB block failed: {}", m.block >> 20, b.error().message);
            return -1;
        }
        m.blocks.push_back(std::move(b).value());
        m.in_use.push_back(0);
        id = int(m.blocks.size()) - 1;
    }
    m.in_use[size_t(id)] = 1;
    ++m.n_used;
    return id;
}

void HostTier::release(int block) {
    if (block < 0 || size_t(block) >= impl_->in_use.size() || !impl_->in_use[size_t(block)])
        fatal("HostTier::release: block {} is not in use", block);
    impl_->in_use[size_t(block)] = 0;
    --impl_->n_used;
}

char* HostTier::block(int id) const {
    if (id < 0 || size_t(id) >= impl_->blocks.size())
        fatal("HostTier::block: {} out of range [0, {})", id, impl_->blocks.size());
    return static_cast<char*>(impl_->blocks[size_t(id)].host());
}

} // namespace am
