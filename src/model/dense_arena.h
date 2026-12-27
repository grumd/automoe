#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace am {

// One dense tensor bound to a role: its GGUF source and, once uploaded, its place in a DenseArena.
struct DenseWeight {
    const TensorInfo* tensor = nullptr; // nullptr for roles a layer doesn't have
    const TensorInfo* second = nullptr; // optional second tensor concatenated along ne[1] (unfused Qwen4 pairs)
    const void* data = nullptr;         // device pointer into the dense arena
    int64_t n_in = 0;                   // device columns (0 -> tensor->ne[0]; set when TP-sharded)
    int64_t n_out = 0;                  // device rows (0 -> tensor->ne[1]; set when TP-sharded)
    float scale = 1.0f;                 // optional per-tensor output scale (NVFP4 .scale)
    float input_scale = 0.0f;           // optional calibrated input scale (NVFP4 .input_scale)

    // A matmul weight in GGUF layout: n_in inputs per row, n_out rows.
    kernels::WeightView view() const;
    // An F32 vector (norm gammas, biases, ...); binding checks the type.
    const float* f32() const { return static_cast<const float*>(data); }
};

// One VRAM buffer holding a model's dense weights in a fixed order. Every weight starts kAlign-aligned and is followed
// by the zeroed bytes the matmuls may read past it (kernels::matmul_tail_bytes), so the arena meets the zero-tail
// contract whatever the row lengths. Laid out first (offsets are known before any allocation), then allocated, then
// filled weight by weight.
class DenseArena {
public:
    static constexpr uint64_t kAlign = 256;

    // A weight's device bytes and the zeroed tail after them.
    struct Item {
        uint64_t bytes = 0;
        uint64_t tail = 0;
    };
    // The item of a matmul weight or vector of the given device shape.
    static Item matrix(QuantType type, int64_t n_in, int64_t n_out);
    // The item of a weight uploaded whole, in its device shape (n_in / n_out, 0 for the tensor's).
    static Item whole(const DenseWeight& w);

    // Lays the items out in order; nothing is allocated yet.
    static DenseArena plan(std::span<const Item> items);
    // Allocates the planned bytes on `device`.
    Status allocate(int device);

    size_t size() const { return offsets_.size(); }
    uint64_t offset(size_t i) const { return offsets_[i]; }
    uint64_t item_bytes(size_t i) const { return items_[i].bytes; }
    uint64_t total_bytes() const { return total_; } // padding and tails included
    // Item i's place in the allocated buffer.
    std::byte* at(size_t i) const;
    // Copies item i's bytes from `src` (host or device memory) and zeroes its tail.
    void upload(size_t i, const void* src, cudaStream_t stream) const;
    // Zeroes item i's matmul tail (used by DenseUploader after chunked streaming).
    void zero_tail(size_t i, cudaStream_t stream) const;

private:
    std::vector<Item> items_;
    std::vector<uint64_t> offsets_;
    uint64_t total_ = 0;
    std::optional<gpu::DeviceBuffer> buf_;
};

// Streams tensors into a DenseArena through a small double-buffered pinned staging pair so dense uploads neither
// build up OS page cache nor stage multi-GiB pageable buffers on the heap.
class DenseUploader {
public:
    static constexpr size_t kMaxStageBytes = size_t(32) << 20;

    static Result<DenseUploader> create(int device, const DenseArena& arena, cudaStream_t stream);

    // Streams `arena.item_bytes(i)` bytes of `tensor` starting at `offset` directly from disk into VRAM, then drops
    // the read range from the OS page cache when `drop_cache` is true.
    Status upload_range(const DenseArena& arena, size_t i, const TensorInfo& tensor, uint64_t offset = 0,
                        bool drop_cache = true);
    // Streams `arena.item_bytes(i)` bytes from a caller host buffer through the pinned staging buffers into VRAM.
    void upload_bytes(const DenseArena& arena, size_t i, const void* src);
    // Waits for every in-flight staged copy to complete on the stream.
    void finish();

private:
    DenseUploader(int device, cudaStream_t stream, size_t stage_bytes, gpu::PinnedBuffer b0, gpu::PinnedBuffer b1,
                  gpu::Event e0, gpu::Event e1)
        : device_(device), stream_(stream), stage_bytes_(stage_bytes), bufs_{std::move(b0), std::move(b1)},
          done_{std::move(e0), std::move(e1)} {}

    int device_ = 0;
    cudaStream_t stream_ = nullptr;
    size_t stage_bytes_ = 0;
    std::array<gpu::PinnedBuffer, 2> bufs_;
    std::array<gpu::Event, 2> done_;
    std::array<bool, 2> in_flight_{false, false};
    int cur_ = 0;
};

} // namespace am
