#include "base/host_memory.h"

#include <fstream>
#include <sstream>
#include <string>

namespace am {

Result<uint64_t> available_ram_bytes() {
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t kib = 0;
        if (fields >> key >> kib >> unit && key == "MemAvailable:" && unit == "kB")
            return kib << 10;
    }
    return make_error("/proc/meminfo has no MemAvailable line");
}

} // namespace am
