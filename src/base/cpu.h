#pragma once

#include "base/result.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace am {

// Ordered: a level implies every level below it.
enum class CpuIsa { Scalar, Avx2, Avx512, Avx512Vnni };

std::string_view cpu_isa_name(CpuIsa isa);

struct CpuInfo {
    std::string name;
    CpuIsa isa = CpuIsa::Scalar;
    // Only CPUs in the calling thread's affinity mask count, so taskset and cgroup limits are respected.
    int logical_cpus = 0;
    // One logical CPU id per physical core, for pinning workers without SMT siblings.
    std::vector<int> physical_core_cpus;
    // Sum over the distinct L3 instances of the allowed CPUs: every CCD, not one slice.
    size_t l3_bytes = 0;
};

// Reads cpuid and /sys/devices/system/cpu. Never fails: unknown fields stay at their defaults.
CpuInfo detect_cpu();

Status pin_current_thread(int cpu);

} // namespace am
