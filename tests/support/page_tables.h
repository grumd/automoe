#pragma once

#include "model/model.h"

#include <cstdint>
#include <span>

namespace am::test {

// The KvPageTables of a one-table model (Qwen4 has one KV page table). It owns the inner span, so it must outlive the
// step plans that point at it.
struct OneTable {
    std::span<const int32_t> table[1];

    OneTable(std::span<const int32_t> pages) : table{pages} {} // NOLINT(google-explicit-constructor)
    operator KvPageTables() const { return table; }             // NOLINT(google-explicit-constructor)
};

} // namespace am::test
