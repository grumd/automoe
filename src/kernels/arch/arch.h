#pragma once

// One-time setup of the model-architecture kernels (GDN, GDP, QSA, DSA, MLA, vision, Pixtral vision). The model
// family calls it at load, with the device it loads on current. Idempotent: the per-kernel inits only log, once per
// process.

#include "base/result.h"

namespace am::kernels {

Status arch_init();

} // namespace am::kernels
