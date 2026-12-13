#pragma once

// Pre-tokenizer registry keyed by tokenizer.ggml.pre.
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace am {

struct PreTokenizer {
    std::string_view name;
    void (*split)(std::span<const uint32_t> cpts, std::vector<size_t>& lengths);
    bool ignore_merges; // a pre-token that is already a vocab entry skips the merges
};

// Looks up a pre-tokenizer by tokenizer.ggml.pre name; returns nullptr when unknown.
const PreTokenizer* find_pre_tokenizer(std::string_view kind);

// Decodes UTF-8 and splits text into pre-tokens using the named pre-tokenizer (empty if kind is unknown).
std::vector<std::string> pre_tokenize(std::string_view kind, std::string_view text);

} // namespace am
