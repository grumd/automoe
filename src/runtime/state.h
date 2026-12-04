#pragma once

#include "base/result.h"
#include "gguf/gguf.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace am {

// Paged KV storage for attention layers. A page holds `page_tokens` positions of every attention layer,
// so one page id serves all layers. Pages carry a location so a RAM tier can be added later without
// changing callers.
struct KvGeometry {
    int n_attn_layers = 0;
    int page_tokens = 0;          // a multiple of the QSA compress ratio
    size_t bytes_per_token = 0;   // per layer: K, V and indexer key rows
};

enum class PageLocation : uint8_t { Vram, Host };

class KvPool {
public:
    static Result<KvPool> create(int device, const KvGeometry& geometry, int n_pages);
    KvPool(KvPool&&) noexcept;
    KvPool& operator=(KvPool&&) noexcept;
    ~KvPool();

    const KvGeometry& geometry() const;
    void* layer_base(int attn_layer) const; // device pointer: page p of this layer at base + p * page_bytes
    size_t page_bytes() const;              // per layer

    int allocate(); // -1 when full
    void release(int page);
    PageLocation location(int page) const;

private:
    struct Impl;
    explicit KvPool(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Fixed-size recurrent state per sequence: the GDN states and conv tails of every linear-attention layer,
// plus the PLE conv tail and n-gram context. A slot is a sequence's state, a snapshot is a saved copy of one.
class StateSlots {
public:
    static Result<StateSlots> create(int device, size_t bytes_per_slot, int n_slots);
    StateSlots(StateSlots&&) noexcept;
    StateSlots& operator=(StateSlots&&) noexcept;
    ~StateSlots();

    size_t bytes_per_slot() const;
    void* slot(int index) const; // device pointer
    int allocate();               // -1 when full
    void release(int index);

private:
    struct Impl;
    explicit StateSlots(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Reads rows of a large GGUF tensor that stays on disk (the PLE table) into pinned memory.
class RowStore {
public:
    static Result<RowStore> open(const TensorInfo& tensor, const std::string& path, int io_threads);
    RowStore(RowStore&&) noexcept;
    RowStore& operator=(RowStore&&) noexcept;
    ~RowStore();

    uint64_t row_bytes() const;
    // Blocking gather of rows[i] into dst + i * row_bytes(). Run on an I/O thread, overlapped with GPU work.
    Status gather(std::span<const int64_t> rows, void* dst) const;

private:
    struct Impl;
    explicit RowStore(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
