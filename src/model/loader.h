#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "model/drafter.h"
#include "model/model.h"

#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace am {

// What the engine asks of a family: the model, sharded over one CUDA device per TP rank.
struct LoadRequest {
    std::span<const int> devices; // one per TP rank, rank order
    int page_tokens = 64;
    KvType kv_type = KvType::F16;
    std::span<const DraftConfig> drafts; // the family's drafters (the engine keeps "ngram"); unknown kinds fail
};

// What a family returns: one model per TP rank, in `devices` order, and the drafters it built for `drafts`, in
// cascade order (asked for a round after the engine's own).
struct LoadedModel {
    std::vector<std::unique_ptr<Model>> ranks;
    std::vector<std::unique_ptr<Drafter>> drafters;
};

// One model family's entry point. The app registry picks the loader whose arch() matches the GGUF.
class ModelLoader {
public:
    virtual ~ModelLoader() = default;
    // The general.architecture value this loader handles.
    virtual std::string_view arch() const = 0;
    virtual Result<LoadedModel> load(const GgufModel& gguf, const LoadRequest& req) const = 0;
};

} // namespace am
