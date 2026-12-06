#pragma once

#include "base/result.h"

#include <cstdint>
#include <span>

namespace am {

// Configuration for PLE n-gram hashing (model-agnostic; Qwen4Config populates these spans directly).
struct PleHashConfig {
    int ngram_size = 0;      // >= 2 (hashes n-grams of length 2..ngram_size)
    int heads_per_ngram = 0; // >= 1
    uint32_t eos_token_id = 0;
    std::span<const uint64_t> multipliers;      // ngram_size entries
    std::span<const uint32_t> head_vocab_sizes; // (ngram_size - 1) * heads_per_ngram entries
    std::span<const uint32_t> head_offsets;     // (ngram_size - 1) * heads_per_ngram entries

    int n_heads() const { return ngram_size >= 2 ? (ngram_size - 1) * heads_per_ngram : 0; }
};

// Pure host function computing PLE table row indices for a contiguous sequence of tokens.
// - predecessors: oldest-first (ngram_size - 1) token ids before tokens[0] (< 0 means missing / sequence start).
//   May be empty to indicate all predecessors are missing.
// - An eos_token_id or < 0 predecessor cuts everything at or before it to eos_token_id; the token itself being
//   eos_token_id does not cut its own predecessors (matching llama.cpp qwen4exp.cpp).
// - rows_out: must have size tokens.size() * cfg.n_heads(); written token-major [n_tokens, n_heads].
Status ple_hash_tokens(const PleHashConfig& cfg, std::span<const int32_t> tokens, std::span<const int32_t> predecessors,
                       std::span<int64_t> rows_out);

} // namespace am
