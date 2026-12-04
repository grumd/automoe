#include "base/cpu.h"

#include <algorithm>
#include <cstdlib>
#include <doctest.h>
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

std::string read_line(const std::string& path) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    return line;
}

// A core named by its (package, die, core) ids: a different sysfs view than the sibling lists detect_cpu reads.
// die_id is absent on older kernels.
std::string core_key(int cpu) {
    const std::string topo = cpu_dir(cpu) + "/topology/";
    return read_line(topo + "physical_package_id") + "/" + read_line(topo + "die_id") + "/" +
           read_line(topo + "core_id");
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

    std::set<std::string> allowed_cores;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &mask))
            allowed_cores.insert(core_key(cpu));

    REQUIRE_FALSE(info.physical_core_cpus.empty());
    CHECK(int(info.physical_core_cpus.size()) <= info.logical_cpus);
    // One entry for every allowed core, not just some of them.
    CHECK(info.physical_core_cpus.size() == allowed_cores.size());
    CHECK(std::is_sorted(info.physical_core_cpus.begin(), info.physical_core_cpus.end()));
    std::set<std::string> cores;
    for (int cpu : info.physical_core_cpus) {
        CAPTURE(cpu);
        CHECK(CPU_ISSET(cpu, &mask));
        CHECK(cores.insert(core_key(cpu)).second);
    }
}

TEST_CASE("detect_cpu finds the L3 when sysfs describes it") {
    const am::CpuInfo info = am::detect_cpu();
    const int cpu = first_allowed(affinity_mask());
    REQUIRE(cpu >= 0);
    const std::string index3 = cpu_dir(cpu) + "/cache/index3/";
    if (read_line(index3 + "level") != "3")
        return;
    // sysfs prints cache sizes in KiB, e.g. "32768K".
    const std::string size = read_line(index3 + "size");
    REQUIRE(size.ends_with('K'));
    CHECK(info.l3_bytes >= size_t(std::stoull(size)) * 1024);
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
