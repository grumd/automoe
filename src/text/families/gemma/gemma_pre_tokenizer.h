#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace am {

// The Gemma 4 pre-tokenizer split (llama.cpp's GEMMA4 pre type): [^\n]+|[\n]+. Appends one length per pre-token.
void split_gemma4(std::span<const uint32_t> cpts, std::vector<size_t>& lengths);

} // namespace am
