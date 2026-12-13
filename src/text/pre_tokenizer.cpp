// Derived from llama.cpp src/unicode.cpp (unicode_regex_split_custom_qwen35), commit c59af87cb,
// https://github.com/ggml-org/llama.cpp, MIT licence, Copyright (c) 2023-2026 The ggml authors.
#include "text/pre_tokenizer.h"

#include "text/unicode.h"

namespace am {

namespace {

// Only ASCII letters lowercase to the letters the contraction rule looks for.
uint32_t ascii_lower(uint32_t cpt) {
    return cpt >= 'A' && cpt <= 'Z' ? cpt + 32 : cpt;
}

// Qwen3.5/qwen4: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|
// \s*[\r\n]+|\s+(?!\S)|\s+
void split_qwen35(std::span<const uint32_t> cpts, std::vector<size_t>& lengths) {
    using unicode::Flags;
    constexpr uint32_t out_of_range = 0xffffffff;
    const size_t end = cpts.size();
    auto cpt_at = [&](size_t pos) { return pos < end ? cpts[pos] : out_of_range; };
    auto flags_at = [&](size_t pos) { return pos < end ? unicode::flags(cpts[pos]) : Flags{}; };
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

// Pre-tokenizers by tokenizer.ggml.pre name (llama.cpp maps "qwen4" to LLAMA_VOCAB_PRE_TYPE_QWEN35).
constexpr PreTokenizer kPreTokenizers[] = {
    {"qwen4", split_qwen35, true},
};

} // namespace

const PreTokenizer* find_pre_tokenizer(std::string_view kind) {
    for (const PreTokenizer& p : kPreTokenizers)
        if (p.name == kind)
            return &p;
    return nullptr;
}

std::vector<std::string> pre_tokenize(std::string_view kind, std::string_view text) {
    const PreTokenizer* pre = find_pre_tokenizer(kind);
    if (pre == nullptr)
        return {};
    std::vector<uint32_t> cpts;
    std::vector<size_t> lengths;
    unicode::decode_utf8(text, cpts);
    pre->split(cpts, lengths);
    std::vector<std::string> out;
    out.reserve(lengths.size());
    size_t start = 0;
    for (size_t len : lengths) {
        std::string piece;
        for (size_t i = start; i < start + len; ++i)
            unicode::append_utf8(cpts[i], piece);
        start += len;
        out.push_back(std::move(piece));
    }
    return out;
}

} // namespace am
