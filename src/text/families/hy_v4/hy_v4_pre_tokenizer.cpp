// Derived from llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_HY_V4, deepseek3) and src/unicode.cpp
// (unicode_split_digits, unicode_split_cjk), https://github.com/ggml-org/llama.cpp, MIT licence,
// Copyright (c) 2023-2026 The ggml authors.
// Matched directly over codepoints in 3 sequential chunk-preserving passes:
//   Pass 1 (num3):      \p{N}{1,3} left-grouped digit runs
//   Pass 2 (cjk_run):   [0x4E00..0x9FA5, 0x3040..0x309F, 0x30A0..0x30FF]+
//   Pass 3 (deepseek3): [ascii_punct][A-Za-z]+
//                       | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//                       |  ?[\p{P}\p{S}]+[\r\n]*
//                       | \s*[\r\n]+|\s+(?!\S)|\s+
#include "text/families/hy_v4/hy_v4_pre_tokenizer.h"

#include "text/unicode.h"

#include <algorithm>

namespace am {

namespace {

bool is_crlf(uint32_t cpt) {
    return cpt == '\r' || cpt == '\n';
}

bool is_ascii_alpha(uint32_t cpt) {
    return (cpt >= 'A' && cpt <= 'Z') || (cpt >= 'a' && cpt <= 'z');
}

bool is_ascii_punct(uint32_t cpt) {
    return (cpt >= '!' && cpt <= '/') || (cpt >= ':' && cpt <= '@') || (cpt >= '[' && cpt <= '`') ||
           (cpt >= '{' && cpt <= '~');
}

bool is_cjk(uint32_t cpt) {
    return (cpt >= 0x4E00 && cpt <= 0x9FA5) || (cpt >= 0x3040 && cpt <= 0x309F) || (cpt >= 0x30A0 && cpt <= 0x30FF);
}

// Pass 1: isolate \p{N}+ runs and split into groups of up to 3 from the left.
void split_num3(std::span<const uint32_t> cpts, std::vector<size_t>& out) {
    const size_t end = cpts.size();
    size_t prev_end = 0;
    auto add = [&](size_t token_end) {
        if (token_end > prev_end)
            out.push_back(token_end - prev_end);
        prev_end = token_end;
    };

    size_t pos = 0;
    while (pos < end) {
        if (!unicode::flags(cpts[pos]).number()) {
            ++pos;
            continue;
        }
        add(pos);
        size_t run_end = pos;
        while (run_end < end && unicode::flags(cpts[run_end]).number())
            ++run_end;
        while (pos < run_end) {
            pos = std::min(pos + 3, run_end);
            add(pos);
        }
    }
    add(end);
}

// Pass 2: isolate maximal CJK/Hiragana/Katakana runs within each chunk.
void split_cjk(std::span<const uint32_t> cpts, std::span<const size_t> in, std::vector<size_t>& out) {
    out.reserve(in.size());
    size_t start = 0;
    for (size_t offset : in) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        start = offset_end;

        size_t prev_end = offset_ini;
        auto add = [&](size_t token_end) {
            if (token_end > prev_end)
                out.push_back(token_end - prev_end);
            prev_end = token_end;
        };

        size_t pos = offset_ini;
        while (pos < offset_end) {
            if (!is_cjk(cpts[pos])) {
                ++pos;
                continue;
            }
            add(pos);
            while (pos < offset_end && is_cjk(cpts[pos]))
                ++pos;
            add(pos);
        }
        add(offset_end);
    }
}

// Pass 3: apply deepseek3 alternatives in order within each chunk.
void split_deepseek3(std::span<const uint32_t> cpts, std::span<const size_t> in, std::vector<size_t>& out) {
    using unicode::Flags;
    out.reserve(out.size() + in.size());
    size_t start = 0;
    for (size_t offset : in) {
        const size_t offset_ini = start;
        const size_t offset_end = start + offset;
        start = offset_end;

        auto flags_at = [&](size_t pos) -> Flags { return pos < offset_end ? unicode::flags(cpts[pos]) : Flags{}; };
        auto letter_or_mark = [&](size_t pos) {
            const Flags f = flags_at(pos);
            return f.letter() || f.mark();
        };
        auto punct_or_symbol = [&](size_t pos) {
            const Flags f = flags_at(pos);
            return f.punctuation() || f.symbol();
        };
        auto alt2_prefix = [&](size_t pos) {
            if (pos >= offset_end)
                return false;
            const Flags f = unicode::flags(cpts[pos]);
            return !is_crlf(cpts[pos]) && !f.letter() && !f.punctuation() && !f.symbol();
        };

        size_t prev_end = offset_ini;
        auto add = [&](size_t token_end) {
            if (token_end > prev_end)
                out.push_back(token_end - prev_end);
            prev_end = token_end;
        };

        for (size_t pos = offset_ini; pos < offset_end;) {
            // Alt 1: [ascii_punct][A-Za-z]+
            if (is_ascii_punct(cpts[pos]) && pos + 1 < offset_end && is_ascii_alpha(cpts[pos + 1])) {
                size_t q = pos + 2;
                while (q < offset_end && is_ascii_alpha(cpts[q]))
                    ++q;
                add(pos);
                add(q);
                pos = q;
                continue;
            }

            // Alt 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
            size_t word_start = offset_end;
            if (letter_or_mark(pos)) {
                word_start = pos;
            } else if (alt2_prefix(pos) && letter_or_mark(pos + 1)) {
                word_start = pos + 1;
            }
            if (word_start != offset_end) {
                size_t q = word_start + 1;
                while (q < offset_end && letter_or_mark(q))
                    ++q;
                add(pos);
                add(q);
                pos = q;
                continue;
            }

            // Alt 3: " ?[\p{P}\p{S}]+[\r\n]*"
            {
                size_t q = pos;
                if (cpts[q] == ' ' && punct_or_symbol(q + 1))
                    ++q;
                if (punct_or_symbol(q)) {
                    while (q < offset_end && punct_or_symbol(q))
                        ++q;
                    while (q < offset_end && is_crlf(cpts[q]))
                        ++q;
                    add(pos);
                    add(q);
                    pos = q;
                    continue;
                }
            }

            // Alt 4: \s*[\r\n]+|\s+(?!\S)|\s+
            if (flags_at(pos).whitespace()) {
                size_t q = pos;
                size_t last_newline = offset_end;
                while (q < offset_end && flags_at(q).whitespace()) {
                    if (is_crlf(cpts[q]))
                        last_newline = q;
                    ++q;
                }
                add(pos);
                if (last_newline != offset_end) {
                    add(last_newline + 1);
                    pos = last_newline + 1;
                    continue;
                }
                if (q - pos > 1 && q < offset_end) {
                    add(q - 1);
                    pos = q - 1;
                    continue;
                }
                add(q);
                pos = q;
                continue;
            }

            // No alternative matches: keep accumulating the unmatched span (e.g. num3 digit chunks).
            pos += 1;
        }
        add(offset_end);
    }
}

} // namespace

void split_hy_v4(std::span<const uint32_t> cpts, std::vector<size_t>& lengths) {
    if (cpts.empty())
        return;
    std::vector<size_t> pass1;
    split_num3(cpts, pass1);
    std::vector<size_t> pass2;
    split_cjk(cpts, pass1, pass2);
    split_deepseek3(cpts, pass2, lengths);
}

} // namespace am
