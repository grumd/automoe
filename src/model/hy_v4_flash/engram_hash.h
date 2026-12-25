#pragma once

#include "base/result.h"
#include "model/hy_v4_flash/hy_v4_flash_config.h"

#include <cstdint>
#include <span>

namespace am {

inline constexpr int64_t kHyV4FlashEngramDeadToken = -1;

// Pure host function computing Engram table row indices and validity flags for a contiguous sequence of tokens,
// matching llama.cpp's llama_model_hy_v4_flash::engram_hash (src/models/hy-v4-flash.cpp:348-391).
//
// - module_idx: Engram module index in [0, cfg.n_engram_modules()).
// - tokens: token ids for the step.
// - predecessors: oldest-first (ple_ngram_size - 1) token ids before tokens[0]; empty means all missing (< 0).
// - positions: per-token position; empty means sequential positions [0, tokens.size()).
// - is_embd: optional per-token flag (non-zero = image/embedding token, marked dead with valid=0 and pad in hash).
// - ids_out, valid_out: must have size tokens.size() * cfg.engram_n_heads(); written token-major [n_tokens, n_cols].
Status engram_hash_tokens(const HyV4FlashConfig& cfg, int module_idx, std::span<const int32_t> tokens,
                          std::span<const int32_t> predecessors, std::span<const int64_t> positions,
                          std::span<int32_t> ids_out, std::span<float> valid_out,
                          std::span<const uint8_t> is_embd = {});

} // namespace am
