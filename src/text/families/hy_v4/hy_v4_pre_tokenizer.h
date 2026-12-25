#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace am {

// The Hy4.1-flash pre-tokenizer split (llama.cpp's LLAMA_VOCAB_PRE_TYPE_HY_V4):
// three sequential passes matching {num3, cjk_run, deepseek3}. Appends one length per pre-token.
void split_hy_v4(std::span<const uint32_t> cpts, std::vector<size_t>& lengths);

} // namespace am
