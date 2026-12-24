#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace am {

// Pinned host memory tier for KV pages and state snapshots moved out of VRAM. Blocks of one size
// are pinned on first use, up to a byte budget, and stay pinned (freeing pinned memory can synchronize the device).
// KvPool and StateSlots carve their RAM pages and slots from free blocks. Pinned, not pageable: copies are then
// asynchronous on the stream. It must outlive the pools attached to it.
class HostTier {
public:
    HostTier(uint64_t budget_bytes, size_t block_bytes, uint64_t keep_free_ram_bytes = 0);
    HostTier(HostTier&&) noexcept;
    HostTier& operator=(HostTier&&) noexcept;
    ~HostTier();

    uint64_t budget_bytes() const;
    size_t block_bytes() const;
    uint64_t pinned_bytes() const; // blocks pinned so far
    uint64_t used_bytes() const;   // blocks holding pages or slots

    // The lowest free block, pinning a new one within the budget; -1 when the budget is used up or pinning fails.
    int acquire();
    void release(int block);
    char* block(int id) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace am
