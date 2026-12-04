#include "base/cpu.h"

#include <algorithm>
#include <cstdlib>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <sched.h>
#include <set>
#include <string>
#include <sys/sysinfo.h>
#include <thread>

namespace {

cpu_set_t affinity_mask() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    REQUIRE(sched_getaffinity(0, sizeof(mask), &mask) == 0);
    return mask;
}

std::string cpu_dir(int cpu) {
    return "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
}

int first_allowed(const cpu_set_t& mask) {
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &mask))
            return cpu;
    return -1;
}

} // namespace

TEST_CASE("detect_cpu ISA agrees with __builtin_cpu_supports") {
    const am::CpuInfo info = am::detect_cpu();
    const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
    const bool avx512 = avx2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq");
    const bool vnni = avx512 && __builtin_cpu_supports("avx512vnni");
    CHECK((info.isa >= am::CpuIsa::Avx2) == avx2);
    CHECK((info.isa >= am::CpuIsa::Avx512) == avx512);
    CHECK((info.isa >= am::CpuIsa::Avx512Vnni) == vnni);
    CHECK_FALSE(info.name.empty());
}

TEST_CASE("detect_cpu counts only CPUs in the affinity mask") {
    const am::CpuInfo info = am::detect_cpu();
    const cpu_set_t mask = affinity_mask();
    CHECK(info.logical_cpus == CPU_COUNT(&mask));
    // Set by the ctest entry that runs these tests under taskset.
    if (const char* expected = std::getenv("AUTOMOE_TEST_EXPECT_CPUS"))
        CHECK(info.logical_cpus == std::atoi(expected));

    REQUIRE_FALSE(info.physical_core_cpus.empty());
    CHECK(int(info.physical_core_cpus.size()) <= info.logical_cpus);
    CHECK(std::is_sorted(info.physical_core_cpus.begin(), info.physical_core_cpus.end()));
    std::set<std::string> cores;
    for (int cpu : info.physical_core_cpus) {
        CAPTURE(cpu);
        CHECK(CPU_ISSET(cpu, &mask));
        // core_cpus_list names a core by its sibling set, independently of the ids detect_cpu reads.
        std::ifstream in(cpu_dir(cpu) + "/topology/core_cpus_list");
        std::string siblings;
        REQUIRE(std::getline(in, siblings));
        CHECK(cores.insert(siblings).second);
    }
}

TEST_CASE("detect_cpu finds the L3 when sysfs describes it") {
    const am::CpuInfo info = am::detect_cpu();
    const int cpu = first_allowed(affinity_mask());
    REQUIRE(cpu >= 0);
    std::ifstream level(cpu_dir(cpu) + "/cache/index3/level");
    std::string line;
    if (std::getline(level, line) && line == "3")
        CHECK(info.l3_bytes > 0);
}

TEST_CASE("pin_current_thread") {
    const cpu_set_t mask = affinity_mask();
    int allowed = -1;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &mask))
            allowed = cpu; // the last allowed CPU, so a pin to anything other than cpu 0 is exercised
    REQUIRE(allowed >= 0);
    // The kernel lets a thread widen a taskset mask to any CPU in its cpuset, so "outside" has to be a CPU id
    // that doesn't exist on this machine.
    const int outside = get_nprocs_conf();
    REQUIRE(outside < CPU_SETSIZE);
    REQUIRE_FALSE(CPU_ISSET(outside, &mask));

    // A separate thread, so the pin doesn't narrow the mask seen by the other tests.
    bool pinned_ok = false;
    int pinned_on = -1;
    bool outside_failed = false;
    std::thread([&] {
        pinned_ok = am::pin_current_thread(allowed).ok();
        pinned_on = sched_getcpu();
        outside_failed = !am::pin_current_thread(outside).ok();
    }).join();
    CHECK(pinned_ok);
    CHECK(pinned_on == allowed);
    CHECK(outside_failed);
    CHECK_FALSE(am::pin_current_thread(-1).ok());
}
