#pragma once

#include "base/result.h"

#include <cstdint>

namespace am {

// MemAvailable from /proc/meminfo: RAM the kernel can hand out without swapping, reclaimable page cache included.
Result<uint64_t> available_ram_bytes();

} // namespace am
