// Derived from llama.cpp src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 regex), commit c59af87cb,
// https://github.com/ggml-org/llama.cpp, MIT licence, Copyright (c) 2023-2026 The ggml authors.
// The regex is matched directly over codepoints instead of std::regex over llama.cpp's collapsed text:
// [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+
// |[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*
// |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
#include "text/families/nemochonk/nemochonk_pre_tokenizer.h"

#include "text/unicode.h"

#include <algorithm>

namespace am {

namespace {

bool is_crlf(uint32_t cpt) {
    return cpt == '\r' || cpt == '\n';
}

} // namespace

void split_tekken_num3(std::span<const uint32_t> cpts, std::vector<size_t>& lengths) {
    using unicode::Flags;
    const size_t end = cpts.size();
    auto flags_at = [&](size_t pos) -> Flags { return pos < end ? unicode::flags(cpts[pos]) : Flags{}; };
    auto letter_or_mark = [&](size_t pos) {
        const Flags f = flags_at(pos);
        return pos < end && (f.letter() || f.mark());
    };
    // The two letter classes: \p{L}\p{M} followed by [^a-z] / [^A-Z] (on collapsed non-ASCII text those
    // codepoints are all outside the ASCII ranges, so they belong to both classes).
    auto upperish = [&](size_t pos) {
        if (!letter_or_mark(pos))
            return false;
        const uint32_t c = cpts[pos];
        return !(c >= 'a' && c <= 'z');
    };
    auto lowerish = [&](size_t pos) {
        if (!letter_or_mark(pos))
            return false;
        const uint32_t c = cpts[pos];
        return !(c >= 'A' && c <= 'Z');
    };
    // [^\s\p{L}\p{N}]
    auto other = [&](size_t pos) {
        if (pos >= end)
            return false;
        const Flags f = flags_at(pos);
        return f.bits != 0 && !(f.whitespace() || f.letter() || f.number());
    };

    size_t prev_end = 0;
    auto add = [&](size_t token_end) {
        if (token_end > prev_end)
            lengths.push_back(token_end - prev_end);
        prev_end = token_end;
    };

    for (size_t pos = 0; pos < end;) {
        // Word alternatives, with an optional leading [^\r\n\p{L}\p{N}].
        size_t word_start = end;
        if (letter_or_mark(pos)) {
            word_start = pos;
        } else if (!is_crlf(cpts[pos]) && !flags_at(pos).letter() && !flags_at(pos).number() &&
                   letter_or_mark(pos + 1)) {
            word_start = pos + 1;
        }
        if (word_start != end) {
            // Alt 1: U* L+. U* greedily consumes upperish letters, then backtracks until L+ can match one
            // lowerish letter; L+ then consumes the maximal lowerish run. If no such start exists (an
            // all-ASCII-uppercase word), alt 2 matches U+ L*.
            size_t u_end = word_start;
            while (u_end < end && upperish(u_end))
                ++u_end;
            size_t l_start = end;
            for (size_t k = std::min(u_end, end - 1) + 1; k-- > word_start;) {
                if (lowerish(k)) {
                    l_start = k;
                    break;
                }
            }
            size_t match_end;
            if (l_start != end) {
                match_end = l_start + 1;
                while (match_end < end && lowerish(match_end))
                    ++match_end;
            } else {
                match_end = u_end;
            }
            add(match_end);
            pos = match_end;
            continue;
        }

        // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}: right-aligned groups of three digits.
        if (flags_at(pos).number()) {
            size_t q = pos + 1;
            while (q < end && flags_at(q).number())
                ++q;
            const size_t remaining = q - pos;
            const size_t take = remaining % 3 == 0 ? 3 : remaining % 3;
            add(pos + take);
            pos += take;
            continue;
        }

        // " ?[^\s\p{L}\p{N}]+[\r\n/]*"
        {
            size_t q = pos;
            if (cpts[q] == ' ' && q + 1 < end && other(q + 1))
                ++q;
            if (other(q)) {
                while (q < end && other(q))
                    ++q;
                while (q < end && (is_crlf(cpts[q]) || cpts[q] == '/'))
                    ++q;
                add(q);
                pos = q;
                continue;
            }
        }

        // \s*[\r\n]+, \s+(?!\S), \s+
        if (flags_at(pos).whitespace()) {
            size_t q = pos;
            size_t last_newline = end;
            while (q < end && flags_at(q).whitespace()) {
                if (is_crlf(cpts[q]))
                    last_newline = q;
                ++q;
            }
            if (last_newline != end) {
                add(last_newline + 1);
                pos = last_newline + 1;
                continue;
            }
            if (q - pos > 1 && q < end) {
                add(q - 1);
                pos = q - 1;
                continue;
            }
            add(q);
            pos = q;
            continue;
        }

        // No alternative matches: the regex engine advances one codepoint.
        add(pos + 1);
        pos += 1;
    }
}

} // namespace am
