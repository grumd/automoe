#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/model.h"

#include <memory>
#include <string_view>

namespace am {

// What the engine asks of a family when loading one device / TP shard.
struct LoadRequest {
    int device = 0;
    int tp_rank = 0;
    int tp_size = 1;
    bool load_mtp = false;
    int page_tokens = 64;
    KvType kv_type = KvType::F16;
};

// One model family's entry point. The app registry picks the loader whose arch() matches the GGUF.
class ModelLoader {
public:
    virtual ~ModelLoader() = default;
    // The general.architecture value this loader handles.
    virtual std::string_view arch() const = 0;
    virtual Result<std::unique_ptr<Model>> load(const GgufModel& gguf, const LoadRequest& req) const = 0;
};

} // namespace am
