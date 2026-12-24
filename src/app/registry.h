#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/loader.h"

namespace am {

// Returns the registered family loader for `gguf`'s general.architecture, or an error if none matches.
Result<const ModelLoader*> find_model_loader(const GgufModel& gguf);

// True when `arch` names a standalone draft-model architecture that can be passed alongside the target via --model.
bool is_draft_arch(std::string_view arch);

} // namespace am
