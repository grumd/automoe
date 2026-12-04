#include "base/cpu.h"
#include "base/log.h"

int main() {
    am::log_info("automoe {}", AUTOMOE_VERSION);
    const am::CpuInfo cpu = am::detect_cpu();
    am::log_info("cpu: {}, isa {}, {} logical cpus, {} physical cores, L3 {} MiB", cpu.name, am::cpu_isa_name(cpu.isa),
                 cpu.logical_cpus, cpu.physical_core_cpus.size(), cpu.l3_bytes >> 20);
    return 0;
}
