#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/model.h"

#include <memory>

namespace am {

struct ModelLoadOptions {
    bool load_mtp = false;
    int page_tokens = 64;
    KvType kv_type = KvType::F16;
};

// Dispatches on `general.architecture` in `model` and returns the loaded Model instance for `device` / TP shard.
Result<std::unique_ptr<Model>> load_model(const GgufModel& model, int device, int tp_rank = 0, int tp_size = 1,
                                          const ModelLoadOptions& opts = {});

} // namespace am
