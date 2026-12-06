#include "base/host_memory.h"

#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace am {

namespace {

Result<uint64_t> meminfo_bytes(std::string_view field) {
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t kib = 0;
        if (fields >> key >> kib >> unit && key == field && unit == "kB")
            return kib << 10;
    }
    return make_error("/proc/meminfo has no {} line", field);
}

} // namespace

Result<uint64_t> total_ram_bytes() {
    return meminfo_bytes("MemTotal:");
}

Result<uint64_t> available_ram_bytes() {
    return meminfo_bytes("MemAvailable:");
}

} // namespace am
