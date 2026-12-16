#pragma once

#include "gguf/gguf.h"

#include <string>

namespace am {

// One drafter the user asked for (--spec). The engine builds kind "ngram"; the model family's loader builds every
// other kind and rejects kinds it does not provide.
struct DraftConfig {
    std::string kind;
    int n_max = 0;                    // drafts per round
    float p_min = 0.0f;               // drop a draft whose proposal probability is below this (0 = off)
    const GgufModel* model = nullptr; // the drafter's own weights, when it has them; must outlive the Engine
};

} // namespace am
