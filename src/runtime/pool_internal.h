#pragma once

#include "base/result.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "runtime/host_tier.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <vector>

namespace am::runtime_detail {

// Align every sub-buffer to 256 bytes (64 floats or 128 F16 values) so every slot, page, and layer base is
// 256-byte aligned.
inline constexpr int64_t kAlignBytes = 256;
inline constexpr int64_t kAlignFloats = 64;
inline constexpr int64_t kAlignHalves = 128;

inline bool checked_align_bytes(int64_t n, int64_t& out) {
    int64_t padded = 0;
    if (__builtin_add_overflow(n, kAlignBytes - 1, &padded))
        return false;
    out = (padded / kAlignBytes) * kAlignBytes;
    return true;
}

inline bool checked_align_floats(int64_t n, int64_t& out) {
    int64_t padded = 0;
    if (__builtin_add_overflow(n, kAlignFloats - 1, &padded))
        return false;
    out = (padded / kAlignFloats) * kAlignFloats;
    return true;
}

inline bool checked_align_halves(int64_t n, int64_t& out) {
    int64_t padded = 0;
    if (__builtin_add_overflow(n, kAlignHalves - 1, &padded))
        return false;
    out = (padded / kAlignHalves) * kAlignHalves;
    return true;
}

inline bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) {
    return !__builtin_mul_overflow(a, b, &out);
}

inline bool checked_add_i64(int64_t a, int64_t b, int64_t& out) {
    return !__builtin_add_overflow(a, b, &out);
}

inline bool checked_mul_size(size_t a, size_t b, size_t& out) {
    return !__builtin_mul_overflow(a, b, &out);
}

// Free lists are min-heaps (std::greater<>), so allocate() pops the lowest free id in O(log n): held ids pack low and
// an idle shrink can stop just above the highest one.
inline void push_free(std::vector<int>& free_list, int id) {
    free_list.push_back(id);
    std::ranges::push_heap(free_list, std::greater<>());
}

inline int pop_free(std::vector<int>& free_list) {
    std::ranges::pop_heap(free_list, std::greater<>());
    const int id = free_list.back();
    free_list.pop_back();
    return id;
}

// Fixed-size units (KV pages or state slots) in HostTier blocks: unit id = block * per_block + index in the block.
struct HostUnits {
    HostTier* tier = nullptr;
    size_t unit_bytes = 0;
    int per_block = 0;
    int n_used = 0;
    std::vector<uint8_t> used; // by unit id
    std::map<int, int> blocks; // block -> units in use

    void attach(HostTier& t, size_t unit, const char* what);
    int allocate(const char* what);
    void release(int id, const char* what);
    char* ptr(int id, const char* what) const;
};

// Pairwise copies of units between VRAM (base + id * unit) and the RAM tier, merging runs that are consecutive on
// both sides within one block.
void copy_units(const HostUnits& host, char* vram_base, std::span<const int32_t> vram,
                std::span<const int32_t> host_ids, bool to_host, const gpu::Stream& stream, const char* what);

Result<gpu::ChunkPool> create_private_pool(int device, size_t min_bytes);

} // namespace am::runtime_detail
