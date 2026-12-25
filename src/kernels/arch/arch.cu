#include "base/log.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/dsa.h"
#include "kernels/arch/gdp.h"
#include "kernels/arch/gdn.h"
#include "kernels/arch/mla.h"
#include "kernels/arch/pixtral_vision.h"
#include "kernels/arch/qsa.h"
#include "kernels/arch/vision.h"

#include <mutex>

namespace am::kernels {

Status arch_init() {
    AM_CHECK(gdn_init());
    AM_CHECK(gdp_init());
    AM_CHECK(qsa_init());
    AM_CHECK(dsa_init());
    AM_CHECK(mla_init());
    AM_CHECK(vision_init());
    AM_CHECK(pixtral_vision_init());
    static std::once_flag logged;
    std::call_once(logged,
                   [] { log_info("kernels: QSA attention tensor cores from {} tokens", kQsaAttendTcMinTokens); });
    return {};
}

} // namespace am::kernels
