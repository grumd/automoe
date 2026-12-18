#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace am {

// The Tekken num3 pre-tokenizer split (llama.cpp's TEKKEN_NUM3 pre type): Mistral's
// case-aware word split (with combining marks), right-aligned groups of three digits, punctuation runs with
// trailing CR/LF/slashes, and newline/whitespace runs. Appends one length per pre-token.
void split_tekken_num3(std::span<const uint32_t> cpts, std::vector<size_t>& lengths);

} // namespace am
