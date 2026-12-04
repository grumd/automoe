#include "base/cpu.h"
#include "base/log.h"

#include <string_view>

namespace {

std::string_view isa_name(am::CpuIsa isa) {
    switch (isa) {
    case am::CpuIsa::Scalar:
        return "scalar";
    case am::CpuIsa::Avx2:
        return "avx2";
    case am::CpuIsa::Avx512:
        return "avx512";
    case am::CpuIsa::Avx512Vnni:
        return "avx512-vnni";
    }
    return "?";
}

} // namespace

int main() {
    am::log_info("automoe {}", AUTOMOE_VERSION);
    const am::CpuInfo cpu = am::detect_cpu();
    am::log_info("cpu: {}, isa {}, {} logical cpus, {} physical cores, L3 {} MiB", cpu.name, isa_name(cpu.isa),
                 cpu.logical_cpus, cpu.physical_core_cpus.size(), cpu.l3_bytes >> 20);
    return 0;
}
