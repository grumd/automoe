#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace am {

// The qwen4 pre-tokenizer split (llama.cpp's QWEN35 pre type): appends one length per pre-token.
void split_qwen35(std::span<const uint32_t> cpts, std::vector<size_t>& lengths);

} // namespace am
