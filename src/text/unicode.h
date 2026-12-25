#pragma once

// UTF-8, Unicode categories, and the GPT-2 byte alphabet. Internal to the text module.
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace am::unicode {

// The categories of one codepoint, with llama.cpp's unicode_cpt_flags bit values.
struct Flags {
    enum : uint16_t {
        Undefined = 0x0001,
        Number = 0x0002,      // \p{N}
        Letter = 0x0004,      // \p{L}
        Separator = 0x0008,   // \p{Z}
        Mark = 0x0010,        // \p{M}
        Punctuation = 0x0020, // \p{P}
        Symbol = 0x0040,      // \p{S}
        Control = 0x0080,     // \p{C}
        Whitespace = 0x0100,  // \s
    };
    uint16_t bits = 0; // 0 only for a position outside the text

    bool number() const { return bits & Number; }
    bool letter() const { return bits & Letter; }
    bool mark() const { return bits & Mark; }
    bool punctuation() const { return bits & Punctuation; }
    bool symbol() const { return bits & Symbol; }
    bool whitespace() const { return bits & Whitespace; }
};

Flags flags(uint32_t cpt);

// Appends the codepoints of s. Each byte that doesn't start a valid sequence becomes U+FFFD, as in llama.cpp,
// which accepts encoded surrogates.
void decode_utf8(std::string_view s, std::vector<uint32_t>& out);
void append_utf8(uint32_t cpt, std::string& out);
// Bytes in the UTF-8 sequence that starts with this lead byte (1 for a continuation or invalid byte).
size_t utf8_len(char lead);

// GPT-2 byte-level BPE: every byte is spelled as one printable codepoint.
std::string_view byte_to_char(uint8_t byte); // the UTF-8 of that codepoint
int char_to_byte(uint32_t cpt);              // -1 when cpt spells no byte

} // namespace am::unicode
