// Derived from llama.cpp src/unicode.cpp, commit c59af87cb, https://github.com/ggml-org/llama.cpp,
// MIT licence, Copyright (c) 2023-2026 The ggml authors. Kept: UTF-8 decoding with U+FFFD replacement,
// the category table, the GPT-2 byte alphabet and the Qwen3.5 regex split (unicode_regex_split_custom_qwen35),
// rewritten without exceptions.
#include "text/unicode.h"

#include "text/unicode_data.h"

#include <array>

namespace am::unicode {

namespace {

constexpr uint32_t max_codepoints = 0x110000;

const std::vector<uint16_t>& flag_table() {
    static const std::vector<uint16_t> table = [] {
        std::vector<uint16_t> t(max_codepoints, Flags::Undefined);
        for (size_t i = 1; i < range_flags_count; ++i)
            for (uint32_t cpt = range_flags[i - 1].first; cpt < range_flags[i].first; ++cpt)
                t[cpt] = range_flags[i - 1].second;
        for (size_t i = 0; i < whitespace_count; ++i)
            t[whitespace[i]] |= Flags::Whitespace;
        return t;
    }();
    return table;
}

// Printable Latin-1 bytes spell themselves; the others take the codepoints from 256 on, in byte order.
struct ByteAlphabet {
    std::array<std::string, 256> chars;
    std::vector<int> bytes; // codepoint -> byte, -1 for none

    ByteAlphabet() {
        auto printable = [](int b) { return (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || (b >= 0xae); };
        uint32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cpt = printable(b) ? uint32_t(b) : next++;
            append_utf8(cpt, chars[b]);
            if (cpt >= bytes.size())
                bytes.resize(cpt + 1, -1);
            bytes[cpt] = b;
        }
    }
};

const ByteAlphabet& byte_alphabet() {
    static const ByteAlphabet alphabet;
    return alphabet;
}

// Only ASCII letters lowercase to the letters the contraction rule looks for.
uint32_t ascii_lower(uint32_t cpt) {
    return cpt >= 'A' && cpt <= 'Z' ? cpt + 32 : cpt;
}

} // namespace

Flags flags(uint32_t cpt) {
    const std::vector<uint16_t>& t = flag_table();
    return Flags{cpt < t.size() ? t[cpt] : uint16_t(Flags::Undefined)};
}

size_t utf8_len(char lead) {
    static constexpr size_t lookup[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4};
    return lookup[uint8_t(lead) >> 4];
}

void decode_utf8(std::string_view s, std::vector<uint32_t>& out) {
    out.reserve(out.size() + s.size());
    const size_t n = s.size();
    auto byte = [&](size_t i) { return uint32_t(uint8_t(s[i])); };
    auto cont = [&](size_t i) { return (byte(i) & 0xc0) == 0x80; };
    for (size_t i = 0; i < n;) {
        const uint32_t b0 = byte(i);
        if (!(b0 & 0x80)) {
            out.push_back(b0);
            ++i;
            continue;
        }
        uint32_t cpt = 0;
        size_t len = 0;
        if (!(b0 & 0x40)) {
            // a stray continuation byte
        } else if (!(b0 & 0x20)) {
            if (i + 1 < n && cont(i + 1)) {
                cpt = ((b0 & 0x1f) << 6) | (byte(i + 1) & 0x3f);
                len = cpt >= 0x80 ? 2 : 0;
            }
        } else if (!(b0 & 0x10)) {
            if (i + 2 < n && cont(i + 1) && cont(i + 2)) {
                cpt = ((b0 & 0x0f) << 12) | ((byte(i + 1) & 0x3f) << 6) | (byte(i + 2) & 0x3f);
                len = cpt >= 0x800 ? 3 : 0;
            }
        } else if (!(b0 & 0x08)) {
            if (i + 3 < n && cont(i + 1) && cont(i + 2) && cont(i + 3)) {
                cpt = ((b0 & 0x07) << 18) | ((byte(i + 1) & 0x3f) << 12) | ((byte(i + 2) & 0x3f) << 6) |
                      (byte(i + 3) & 0x3f);
                len = cpt >= 0x10000 && cpt <= 0x10ffff ? 4 : 0;
            }
        }
        if (len == 0) {
            out.push_back(0xfffd);
            ++i;
        } else {
            out.push_back(cpt);
            i += len;
        }
    }
}

void append_utf8(uint32_t cpt, std::string& out) {
    if (cpt <= 0x7f) {
        out.push_back(char(cpt));
    } else if (cpt <= 0x7ff) {
        out.push_back(char(0xc0 | ((cpt >> 6) & 0x1f)));
        out.push_back(char(0x80 | (cpt & 0x3f)));
    } else if (cpt <= 0xffff) {
        out.push_back(char(0xe0 | ((cpt >> 12) & 0x0f)));
        out.push_back(char(0x80 | ((cpt >> 6) & 0x3f)));
        out.push_back(char(0x80 | (cpt & 0x3f)));
    } else {
        out.push_back(char(0xf0 | ((cpt >> 18) & 0x07)));
        out.push_back(char(0x80 | ((cpt >> 12) & 0x3f)));
        out.push_back(char(0x80 | ((cpt >> 6) & 0x3f)));
        out.push_back(char(0x80 | (cpt & 0x3f)));
    }
}

std::string_view byte_to_char(uint8_t byte) {
    return byte_alphabet().chars[byte];
}

int char_to_byte(uint32_t cpt) {
    const std::vector<int>& bytes = byte_alphabet().bytes;
    return cpt < bytes.size() ? bytes[cpt] : -1;
}

void split_qwen35(std::span<const uint32_t> cpts, std::vector<size_t>& lengths) {
    constexpr uint32_t out_of_range = 0xffffffff;
    const size_t end = cpts.size();
    auto cpt_at = [&](size_t pos) { return pos < end ? cpts[pos] : out_of_range; };
    auto flags_at = [&](size_t pos) { return pos < end ? flags(cpts[pos]) : Flags{}; };
    // Neither \s, \p{L}, \p{M} nor \p{N}, and inside the text.
    auto other = [](Flags f) { return !(f.whitespace() || f.letter() || f.mark() || f.number()) && f.bits != 0; };

    size_t prev_end = 0;
    auto add = [&](size_t token_end) {
        const size_t len = token_end - prev_end;
        if (len > 0)
            lengths.push_back(len);
        prev_end = token_end;
        return len;
    };

    for (size_t pos = 0; pos < end;) {
        const uint32_t cpt = cpt_at(pos);
        const Flags f = flags_at(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cpt == '\'' && pos + 1 < end) {
            const uint32_t next = ascii_lower(cpt_at(pos + 1));
            if (next == 's' || next == 't' || next == 'm' || next == 'd') {
                pos += add(pos + 2);
                continue;
            }
            if (pos + 2 < end) {
                const uint32_t next2 = ascii_lower(cpt_at(pos + 2));
                if ((next == 'r' && next2 == 'e') || (next == 'v' && next2 == 'e') || (next == 'l' && next2 == 'l')) {
                    pos += add(pos + 3);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (!(cpt == '\r' || cpt == '\n' || f.number())) {
            if (f.letter() || f.mark() || flags_at(pos + 1).mark() || flags_at(pos + 1).letter()) {
                ++pos;
                while (flags_at(pos).letter() || flags_at(pos).mark())
                    ++pos;
                add(pos);
                continue;
            }
        }

        // \p{N}
        if (f.number()) {
            add(++pos);
            continue;
        }

        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        Flags f2 = cpt == ' ' ? flags_at(pos + 1) : f;
        if (!(f2.whitespace() || f2.letter() || f2.mark() || f2.number()) && f.bits != 0) {
            pos += cpt == ' ';
            while (other(f2))
                f2 = flags_at(++pos);
            uint32_t c2 = cpt_at(pos);
            while (c2 == '\r' || c2 == '\n')
                c2 = cpt_at(++pos);
            add(pos);
            continue;
        }

        size_t num_whitespaces = 0;
        size_t last_end_r_or_n = 0;
        while (flags_at(pos + num_whitespaces).whitespace()) {
            const uint32_t c2 = cpt_at(pos + num_whitespaces);
            if (c2 == '\r' || c2 == '\n')
                last_end_r_or_n = pos + num_whitespaces + 1;
            ++num_whitespaces;
        }

        // \s*[\r\n]+
        if (last_end_r_or_n > 0) {
            pos = last_end_r_or_n;
            add(pos);
            continue;
        }
        // \s+(?!\S)
        if (num_whitespaces > 1 && cpt_at(pos + num_whitespaces) != out_of_range) {
            pos += num_whitespaces - 1;
            add(pos);
            continue;
        }
        // \s+
        if (num_whitespaces > 0) {
            pos += num_whitespaces;
            add(pos);
            continue;
        }
        // no match
        add(++pos);
    }
}

} // namespace am::unicode
