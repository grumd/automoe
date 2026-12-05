// Compiles every public header on its own, so interfaces stay self-contained while implementations land.
#include "base/cpu.h"
#include "base/host_memory.h"
#include "base/log.h"
#include "base/parallel.h"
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
#include "model/qwen4_weights.h"
#include "runtime/moe.h"
#include "runtime/state.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

int main() {
    return 0;
}
