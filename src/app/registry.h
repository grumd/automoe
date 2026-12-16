#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/loader.h"

namespace am {

// Returns the registered family loader for `gguf`'s general.architecture, or an error if none matches.
Result<const ModelLoader*> find_model_loader(const GgufModel& gguf);

} // namespace am
