#pragma once

#include <cstddef>
#include <vector>

namespace am {

// Ordered: a level implies every level below it.
enum class CpuIsa { Scalar, Avx2, Avx512, Avx512Vnni };

struct CpuInfo {
    CpuIsa isa = CpuIsa::Scalar;
    int logical_cpus = 0;
    // One logical CPU id per physical core, for pinning workers without SMT siblings.
    std::vector<int> physical_core_cpus;
    size_t l3_bytes = 0;
};

// Reads cpuid and /sys/devices/system/cpu. Never fails: unknown fields stay at their defaults.
CpuInfo detect_cpu();

void pin_current_thread(int cpu);

// Thin futex wrappers for the CPU expert workers' sleep between steps.
void futex_wait(const unsigned* addr, unsigned expected);
void futex_wake_all(const unsigned* addr);

} // namespace am
