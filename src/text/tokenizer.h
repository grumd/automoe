#pragma once

#include "base/result.h"
#include "gguf/gguf.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace am {

struct TextFamily;

// The BPE tokenizer stored in the GGUF (tokenizer.ggml.*), in the family's vocab style: GPT-2 byte alphabet, or
// SPM style (raw UTF-8, U+2581 for spaces, <0xXX> byte tokens). It matches llama.cpp's tokenizer for the same
// file token for token.
class Tokenizer {
public:
    // The family comes from tokenizer.ggml.pre, or from tokenizer.ggml.model when the GGUF has no pre-tokenizer
    // name. Fails on a tokenizer it doesn't support, naming it.
    static Result<Tokenizer> from_gguf(const GgufModel& model);
    // With the family chosen by the caller; fails when the GGUF's tokenizer.ggml.model isn't the family's.
    static Result<Tokenizer> from_gguf(const GgufModel& model, const TextFamily& family);

    Tokenizer(Tokenizer&&) noexcept;
    Tokenizer& operator=(Tokenizer&&) noexcept;
    ~Tokenizer();

    // With parse_special, special-token text such as "<|im_start|>" becomes that token; without it, it is
    // tokenized as plain text. BOS and EOS are added when the vocab asks for them and add_special is true; pass
    // false to encode one segment of a larger prompt that adds its own BOS/EOS once. Invalid UTF-8 is read as
    // U+FFFD, one per bad byte.
    std::vector<int32_t> encode(std::string_view text, bool parse_special, bool add_special = true) const;

    // The raw bytes of a token, possibly part of a UTF-8 character. Special tokens give their text, unused
    // tokens and ids out of range give nothing.
    std::string_view token_to_piece(int32_t id) const;

    const TextFamily& family() const;
    bool adds_bos() const; // encode() prepends BOS
    bool adds_eos() const;
    int32_t vocab_size() const;
    int32_t eos() const;
    std::optional<int32_t> bos() const;
    // The tokens that end a reply, as llama.cpp sets them for this vocab: EOS, EOT and EOM where the GGUF names them,
    // <|im_end|>, <|endoftext|> and the FIM pad, repo and file-separator tokens. Sorted.
    const std::vector<int32_t>& end_of_generation() const;
    // Control, user-defined and unknown tokens: the ones encode() matches as text when parse_special is set.
    bool is_special(int32_t id) const;
    std::optional<int32_t> id_of(std::string_view special_text) const; // nullopt unless it names a special token

private:
    struct Impl;
    explicit Tokenizer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Turns a stream of tokens into text, holding back the bytes of an incomplete UTF-8 character until the token
// that completes it. Invalid bytes come out as U+FFFD, so the output is always valid UTF-8.
class Detokenizer {
public:
    explicit Detokenizer(const Tokenizer& tokenizer) : tokenizer_(&tokenizer) {}

    std::string push(int32_t id); // the text that is complete after this token, possibly empty
    std::string flush();          // at the end of the stream: a held-back incomplete character, as U+FFFD

private:
    std::string take(bool at_end);

    const Tokenizer* tokenizer_;
    std::string pending_;
};

} // namespace am
