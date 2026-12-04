// Compiles every public header on its own, so interfaces stay self-contained while implementations land.
#include "base/cpu.h"
#include "base/log.h"
#include "base/result.h"
#include "base/time.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"
#include "gpu/device.h"
#include "gpu/doorbell.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/qwen4.h"
#include "model/qwen4_config.h"
#include "runtime/moe.h"
#include "runtime/state.h"

namespace {
am::Result<int> parse(int x) {
    if (x < 0)
        return am::make_error("negative: {}", x);
    return x * 2;
}
am::Result<int> twice(int x) {
    AM_TRY(int y, parse(x));
    return y * 2;
}
} // namespace

int main() { return twice(1).value() == 4 ? 0 : 1; }
