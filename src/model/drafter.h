#pragma once

#include "gguf/gguf.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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

// The engine's pinned verify staging. A proposal writes its rows [0, n) here; the verify step uploads them.
struct DraftStaging {
    int32_t* tokens = nullptr;   // [max drafts]
    int32_t* cand_ids = nullptr; // [max drafts][n_cand], -1 pads
    float* cand_q = nullptr;     // [max drafts][n_cand]
    int n_cand = 0;
};

// Stages draft `j`: its token and the first min(src_cand, n_cand) proposal candidates, then -1 / 0 pads.
inline void stage_draft(const DraftStaging& st, int j, int32_t token, const int32_t* ids, const float* q,
                        int src_cand) {
    const size_t row = size_t(j) * size_t(st.n_cand);
    const int n = std::min(src_cand, st.n_cand);
    st.tokens[j] = token;
    std::copy_n(ids, n, st.cand_ids + row);
    std::copy_n(q, n, st.cand_q + row);
    std::fill(st.cand_ids + row + size_t(n), st.cand_ids + row + size_t(st.n_cand), -1);
    std::fill(st.cand_q + row + size_t(n), st.cand_q + row + size_t(st.n_cand), 0.0f);
}

// Stages a point-mass draft: q is one-hot on its token.
inline void stage_one_hot(const DraftStaging& st, int j, int32_t token) {
    const float one = 1.0f;
    stage_draft(st, j, token, &token, &one, 1);
}

} // namespace am
