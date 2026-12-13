#pragma once

#include "base/result.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "runtime/host_tier.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace am {

// One typed contiguous fp32 region inside a recurrent-state slot (n_layers layers x elems_per_layer floats each).
struct StateRegionSpec {
    int n_layers = 0;
    int64_t elems_per_layer = 0;

    bool operator==(const StateRegionSpec&) const = default;
};

// Model-agnostic geometry of a single recurrent-state slot (all buffers are fp32).
// Empty for pure-attention models (StateSlots and VerifyScratch act as 0-byte no-ops).
struct StateLayout {
    std::vector<StateRegionSpec> regions;

    bool empty() const { return regions.empty(); }
    bool operator==(const StateLayout&) const = default;
};

// Stashed per-token states for non-mutating speculative verify of up to max_seqs x max_width tokens.
// Uses the same per-entry layout as StateSlots so StateSlots::commit() is a single device copy.
class VerifyScratch {
public:
    static Result<VerifyScratch> create(int device, const StateLayout& layout, int max_seqs, int max_width);
    VerifyScratch(VerifyScratch&&) noexcept;
    VerifyScratch& operator=(VerifyScratch&&) noexcept;
    ~VerifyScratch();

    const StateLayout& layout() const;
    int max_seqs() const;
    int max_width() const;
    int64_t entry_stride() const; // floats between consecutive (seq, w) entries

    // Per-region, per-layer base pointers; entry (seq, w) is at region_base(r, l) + (seq * max_width + w) *
    // entry_stride().
    float* region_base(int region, int layer) const;
    const float* raw_base() const;

private:
    struct Impl;
    explicit VerifyScratch(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Recurrent state pool per sequence in VRAM across all model-defined state regions.
// A slot is a sequence's state; a snapshot is a saved copy of one.
class StateSlots {
public:
    // Fixed-size standalone pool (owns a private ChunkPool).
    static Result<StateSlots> create(int device, const StateLayout& layout, int n_slots);
    // Elastic pool backed by `pool`: reserves VA for `max_slots` and maps `initial_slots`. `pool` must outlive it.
    static Result<StateSlots> create(gpu::ChunkPool& pool, const StateLayout& layout, int max_slots, int initial_slots);
    StateSlots(StateSlots&&) noexcept;
    StateSlots& operator=(StateSlots&&) noexcept;
    ~StateSlots();

    const StateLayout& layout() const;
    int n_slots() const;
    int max_slots() const;
    int used_slots() const;
    size_t bytes_per_slot() const;
    size_t mapped_bytes() const;

    // Grows or shrinks the mapped prefix within [0, max_slots()]. Shrinking fails without mutating if any slot
    // >= n_slots is currently allocated.
    Status resize(int n_slots);

    int allocate(); // the lowest free slot, -1 when full
    void release(int slot);

    // Per-region, per-layer base pointers; slot s is at region_base(r, l) + s * region_slot_stride(r).
    float* region_base(int region, int layer) const;
    int64_t region_slot_stride(int region) const;

    void reset(int slot, const gpu::Stream& stream) const;
    void copy(int dst_slot, int src_slot, const gpu::Stream& stream) const;

    // RAM tier (as KvPool's): slots in `tier`'s blocks, with ids of their own.
    void attach_host(HostTier& tier);
    int allocate_host(); // -1 when the tier is full
    void release_host(int host_slot);
    int used_host_slots() const;
    void copy_to_host(int slot, int host_slot, const gpu::Stream& stream) const;
    void copy_to_vram(int host_slot, int slot, const gpu::Stream& stream) const;

    // On-device commit: for each seq in [0, n_seqs), when L = n_accepted_dev[seq] > 0, copies the
    // (L - 1)-th stashed entry from `scratch` into slot_ids_dev[seq] across all state regions.
    // No-op when L == 0 or bytes_per_slot() == 0. CUDA-graph capturable.
    void commit(const int32_t* slot_ids_dev, const int32_t* n_accepted_dev, int n_seqs, int max_width,
                const VerifyScratch& scratch, const gpu::Stream& stream) const;

private:
    struct Impl;
    explicit StateSlots(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
