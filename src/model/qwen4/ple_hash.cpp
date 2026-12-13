#include "model/qwen4/ple_hash.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace am {

Status ple_hash_tokens(const PleHashConfig& cfg, std::span<const int32_t> tokens, std::span<const int32_t> predecessors,
                       std::span<int64_t> rows_out) {
    if (cfg.ngram_size < 2)
        return make_error("ple_hash_tokens: ngram_size ({}) must be >= 2", cfg.ngram_size);
    if (cfg.heads_per_ngram < 1)
        return make_error("ple_hash_tokens: heads_per_ngram ({}) must be >= 1", cfg.heads_per_ngram);

    size_t n_heads = 0;
    if (__builtin_mul_overflow(size_t(cfg.ngram_size - 1), size_t(cfg.heads_per_ngram), &n_heads))
        return make_error("ple_hash_tokens: n_heads overflow");

    if (cfg.multipliers.size() != size_t(cfg.ngram_size))
        return make_error("ple_hash_tokens: multipliers has {} entries, expected {}", cfg.multipliers.size(),
                          cfg.ngram_size);
    if (cfg.head_vocab_sizes.size() != n_heads || cfg.head_offsets.size() != n_heads)
        return make_error("ple_hash_tokens: head_vocab_sizes ({}) and head_offsets ({}) must both have {} entries",
                          cfg.head_vocab_sizes.size(), cfg.head_offsets.size(), n_heads);
    for (size_t h = 0; h < n_heads; ++h) {
        if (cfg.head_vocab_sizes[h] == 0)
            return make_error("ple_hash_tokens: head_vocab_sizes[{}] is 0", h);
    }

    const size_t n_prev = size_t(cfg.ngram_size - 1);
    if (!predecessors.empty() && predecessors.size() != n_prev)
        return make_error("ple_hash_tokens: predecessors has {} entries, expected 0 or {}", predecessors.size(),
                          n_prev);

    size_t expected_out = 0;
    if (__builtin_mul_overflow(tokens.size(), n_heads, &expected_out))
        return make_error("ple_hash_tokens: output size overflow");
    if (rows_out.size() != expected_out)
        return make_error("ple_hash_tokens: rows_out has {} entries, expected {}", rows_out.size(), expected_out);

    if (tokens.empty())
        return {};

    const int64_t eos = int64_t(cfg.eos_token_id);
    const size_t n_gram = size_t(cfg.ngram_size);
    const size_t per_gram = size_t(cfg.heads_per_ngram);
    std::vector<int64_t> ctx(n_gram);

    for (size_t i = 0; i < tokens.size(); ++i) {
        ctx[0] = int64_t(tokens[i]);
        bool cut = false;
        for (size_t s = 1; s < n_gram; ++s) {
            int64_t t = -1;
            if (!cut) {
                if (i >= s)
                    t = int64_t(tokens[i - s]);
                else if (!predecessors.empty())
                    t = int64_t(predecessors[n_prev - (s - i)]);
            }
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        uint64_t mixed = uint64_t(ctx[0]) * cfg.multipliers[0];
        for (size_t n = 2; n <= n_gram; ++n) {
            mixed ^= uint64_t(ctx[n - 1]) * cfg.multipliers[n - 1];
            const size_t base = (n - 2) * per_gram;
            for (size_t g = 0; g < per_gram; ++g) {
                const size_t h = base + g;
                const uint64_t row = (mixed % uint64_t(cfg.head_vocab_sizes[h])) + uint64_t(cfg.head_offsets[h]);
                rows_out[i * n_heads + h] = int64_t(row);
            }
        }
    }

    return {};
}

} // namespace am
