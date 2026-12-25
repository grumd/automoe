#include "model/hy_v4_flash/engram_hash.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace am {

Status engram_hash_tokens(const HyV4FlashConfig& cfg, int module_idx, std::span<const int32_t> tokens,
                          std::span<const int32_t> predecessors, std::span<const int64_t> positions,
                          std::span<int32_t> ids_out, std::span<float> valid_out, std::span<const uint8_t> is_embd) {
    if (module_idx < 0 || module_idx >= cfg.n_engram_modules())
        return make_error("engram_hash_tokens: module_idx {} out of range [0, {})", module_idx, cfg.n_engram_modules());
    if (cfg.ple_ngram_size < 2)
        return make_error("engram_hash_tokens: ple_ngram_size ({}) must be >= 2", cfg.ple_ngram_size);
    if (cfg.ple_heads_per_ngram < 1)
        return make_error("engram_hash_tokens: ple_heads_per_ngram ({}) must be >= 1", cfg.ple_heads_per_ngram);
    if (cfg.engram_pad_id >= cfg.engram_token_map.size())
        return make_error("engram_hash_tokens: engram_pad_id {} >= token_map size {}", cfg.engram_pad_id,
                          cfg.engram_token_map.size());

    const size_t n_gram = size_t(cfg.ple_ngram_size);
    const size_t n_prev = n_gram - 1;
    const size_t n_head = size_t(cfg.ple_heads_per_ngram);
    const size_t n_cols = size_t(cfg.engram_n_heads());

    if (!predecessors.empty() && predecessors.size() != n_prev)
        return make_error("engram_hash_tokens: predecessors has {} entries, expected 0 or {}", predecessors.size(),
                          n_prev);
    if (!positions.empty() && positions.size() != tokens.size())
        return make_error("engram_hash_tokens: positions has {} entries, expected 0 or {}", positions.size(),
                          tokens.size());
    if (!is_embd.empty() && is_embd.size() != tokens.size())
        return make_error("engram_hash_tokens: is_embd has {} entries, expected 0 or {}", is_embd.size(),
                          tokens.size());

    size_t expected_out = 0;
    if (__builtin_mul_overflow(tokens.size(), n_cols, &expected_out))
        return make_error("engram_hash_tokens: output size overflow");
    if (ids_out.size() != expected_out || valid_out.size() != expected_out)
        return make_error("engram_hash_tokens: ids_out ({}) and valid_out ({}) must both have {} entries",
                          ids_out.size(), valid_out.size(), expected_out);

    if (tokens.empty())
        return {};

    const uint64_t* mult = cfg.engram_multipliers.data() + size_t(module_idx) * n_gram;
    const uint32_t* primes = cfg.engram_head_vocab_sizes.data() + size_t(module_idx) * n_cols;
    const uint32_t* offs = cfg.engram_head_offsets.data() + size_t(module_idx) * n_cols;
    const int64_t pad = cfg.engram_token_map[cfg.engram_pad_id];
    const auto cid = [&](int32_t t) -> int64_t {
        if (t < 0 || size_t(t) >= cfg.engram_token_map.size())
            return kHyV4FlashEngramDeadToken;
        return cfg.engram_token_map[size_t(t)];
    };

    std::vector<uint64_t> toks(n_gram);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int64_t pos_i = positions.empty() ? int64_t(i) : positions[i];
        const bool embd = !is_embd.empty() && is_embd[i] != 0;
        int64_t c = embd ? kHyV4FlashEngramDeadToken : cid(tokens[i]);
        const bool dead = (c == kHyV4FlashEngramDeadToken);
        toks[0] = uint64_t(dead ? pad : c);

        for (size_t s = 1; s < n_gram; ++s) {
            if (pos_i - int64_t(s) < 0) {
                c = kHyV4FlashEngramDeadToken;
            } else if (i >= s) {
                c = cid(tokens[i - s]);
            } else if (!predecessors.empty()) {
                c = cid(predecessors[n_prev - (s - i)]);
            } else {
                c = kHyV4FlashEngramDeadToken;
            }
            toks[s] = uint64_t(c == kHyV4FlashEngramDeadToken ? pad : c);
        }

        uint64_t rolling = toks[0] * mult[0];
        for (size_t o = 1; o < n_gram; ++o) {
            rolling ^= toks[o] * mult[o];
            for (size_t h = 0; h < n_head; ++h) {
                const size_t col = (o - 1) * n_head + h;
                ids_out[i * n_cols + col] = int32_t((rolling % uint64_t(primes[col])) + uint64_t(offs[col]));
                valid_out[i * n_cols + col] = dead ? 0.0f : 1.0f;
            }
        }
    }
    return {};
}

} // namespace am
