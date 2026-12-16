#include "app/registry.h"

#include "model/qwen4/qwen4_loader.h"

#include <array>

namespace am {

Result<const ModelLoader*> find_model_loader(const GgufModel& gguf) {
    // The only place that lists model families; add new families here.
    const std::array<const ModelLoader*, 1> loaders = {&qwen4_loader()};
    for (const ModelLoader* l : loaders)
        if (l->arch() == gguf.arch())
            return l;
    return make_error("{}: unsupported architecture '{}'", gguf.files().front(), gguf.arch());
}

} // namespace am
