#pragma once

#include "base/host_memory.h"

#include <algorithm>
#include <cstdint>

namespace am::test {

// The RAM budget tests and tools pin experts under: total RAM minus the default reserve of 2048 MiB.
inline uint64_t default_ram_budget() {
    constexpr uint64_t kDefaultReserve = uint64_t(2048) << 20;
    const Result<uint64_t> total = total_ram_bytes();
    return total ? total.value() - std::min(total.value(), kDefaultReserve) : 0;
}

} // namespace am::test
