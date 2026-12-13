#pragma once

#include "base/result.h"

#include <cstdint>

namespace am {

// MemTotal from /proc/meminfo: the RAM the --keep-free-ram-mib reserve is subtracted from.
Result<uint64_t> total_ram_bytes();

// MemAvailable from /proc/meminfo: RAM the kernel can hand out without swapping, reclaimable page cache included.
Result<uint64_t> available_ram_bytes();

} // namespace am
