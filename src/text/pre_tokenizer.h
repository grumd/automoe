#pragma once

// The pre-tokenizer of a text family (TextFamily::pre).
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace am {

struct PreTokenizer {
    std::string_view name;
    void (*split)(std::span<const uint32_t> cpts, std::vector<size_t>& lengths);
    bool ignore_merges; // a pre-token that is already a vocab entry skips the merges
};

} // namespace am
