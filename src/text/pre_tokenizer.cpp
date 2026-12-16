#include "text/pre_tokenizer.h"

#include "text/families/registry.h"
#include "text/unicode.h"

namespace am {

const PreTokenizer* find_pre_tokenizer(std::string_view kind) {
    const TextFamily* family = find_text_family_by_pre(kind);
    return family == nullptr ? nullptr : &family->pre;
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
