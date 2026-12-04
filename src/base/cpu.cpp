#include "base/cpu.h"

#include <cerrno>
#include <charconv>
#include <cpuid.h>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sched.h>
#include <set>

namespace am {

namespace {

// XCR0: which register states the OS saves on context switch.
constexpr uint64_t xcr0_avx = 0x6;     // SSE and AVX (ymm upper halves)
constexpr uint64_t xcr0_avx512 = 0xe6; // the above plus opmask, zmm upper halves and zmm16-31

uint64_t read_xcr0() {
    uint32_t lo = 0;
    uint32_t hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (uint64_t(hi) << 32) | lo;
}

CpuIsa detect_isa() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d))
        return CpuIsa::Scalar;
    // xgetbv faults unless the OS enabled it, so check OSXSAVE first.
    if (!(c & bit_OSXSAVE) || !(c & bit_AVX))
        return CpuIsa::Scalar;
    const bool fma_f16c = (c & bit_FMA) && (c & bit_F16C);
    const uint64_t xcr0 = read_xcr0();
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d))
        return CpuIsa::Scalar;

    if (!((xcr0 & xcr0_avx) == xcr0_avx && (b & bit_AVX2) && fma_f16c))
        return CpuIsa::Scalar;
    const unsigned avx512 = bit_AVX512F | bit_AVX512BW | bit_AVX512VL | bit_AVX512DQ;
    if (!((xcr0 & xcr0_avx512) == xcr0_avx512 && (b & avx512) == avx512))
        return CpuIsa::Avx2;
    if (!(c & bit_AVX512VNNI))
        return CpuIsa::Avx512;
    return CpuIsa::Avx512Vnni;
}

std::string detect_name() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(0x80000000, &a, &b, &c, &d) || a < 0x80000004)
        return {};
    char brand[49] = {};
    for (unsigned i = 0; i < 3; ++i) {
        __get_cpuid(0x80000002 + i, &a, &b, &c, &d);
        const unsigned regs[4] = {a, b, c, d};
        std::memcpy(brand + 16 * i, regs, sizeof(regs));
    }
    std::string name = brand;
    const size_t first = name.find_first_not_of(' ');
    if (first == std::string::npos)
        return {};
    return name.substr(first, name.find_last_not_of(' ') - first + 1);
}

// Contents of a sysfs file without the trailing newline; empty if unreadable.
std::string read_line(const std::string& path) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    return line;
}

// Parses a non-negative sysfs integer, with the optional K or M suffix of cache sizes. -1 if malformed.
int64_t parse_number(const std::string& s) {
    int64_t v = 0;
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc{} || v < 0)
        return -1;
    const std::string_view suffix(end, size_t(s.data() + s.size() - end));
    if (suffix.empty())
        return v;
    if (suffix == "K")
        return v << 10;
    if (suffix == "M")
        return v << 20;
    return -1;
}

std::string cpu_dir(int cpu) {
    return "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
}

} // namespace

std::string_view cpu_isa_name(CpuIsa isa) {
    switch (isa) {
    case CpuIsa::Scalar:
        return "scalar";
    case CpuIsa::Avx2:
        return "avx2";
    case CpuIsa::Avx512:
        return "avx512";
    case CpuIsa::Avx512Vnni:
        return "avx512-vnni";
    }
    return "?";
}

CpuInfo detect_cpu() {
    CpuInfo info;
    info.name = detect_name();
    info.isa = detect_isa();

    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0)
        return info;
    info.logical_cpus = CPU_COUNT(&mask);

    // A core is named by its sibling set (core_cpus_list), which stays unique across packages and dies.
    // Ascending CPU order keeps the lowest allowed CPU of each core and leaves the list sorted.
    std::set<std::string> cores_seen;
    std::set<std::string> l3_seen; // by shared_cpu_list
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &mask))
            continue;
        const std::string dir = cpu_dir(cpu);

        const std::string core = read_line(dir + "/topology/core_cpus_list");
        if (!core.empty() && cores_seen.insert(core).second)
            info.physical_core_cpus.push_back(cpu);

        for (int index = 0;; ++index) {
            const std::string cache = dir + "/cache/index" + std::to_string(index);
            const std::string level = read_line(cache + "/level");
            if (level.empty())
                break;
            if (level != "3")
                continue;
            const int64_t size = parse_number(read_line(cache + "/size"));
            if (size > 0 && l3_seen.insert(read_line(cache + "/shared_cpu_list")).second)
                info.l3_bytes += size_t(size);
        }
    }
    return info;
}

Status pin_current_thread(int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE)
        return make_error("pin_current_thread: cpu {} out of range", cpu);
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) != 0)
        return make_error("pin_current_thread: cpu {}: {}", cpu, std::strerror(errno));
    return {};
}

} // namespace am
