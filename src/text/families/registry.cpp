#include "text/families/registry.h"

#include "text/families/qwen/qwen_output.h"
#include "text/families/qwen/qwen_pre_tokenizer.h"
#include "text/families/qwen/qwen_vocab.h"

#include <array>

namespace am {

namespace {

// llama.cpp maps tokenizer.ggml.pre "qwen4" to LLAMA_VOCAB_PRE_TYPE_QWEN35.
const std::array<TextFamily, 1> kFamilies = {{
    {.pre = {"qwen4", split_qwen35, true},
     .tokenizer_model = "gpt2",
     .bpe_kind = BpeKind::Bytes,
     .eog_texts = kQwenEogTexts,
     .matches_arch = [](std::string_view arch) { return arch.starts_with("qwen"); },
     .make_parser = make_qwen_output_parser},
}};

} // namespace

std::span<const TextFamily> text_families() {
    return kFamilies;
}

const TextFamily* find_text_family_by_pre(std::string_view pre_name) {
    if (pre_name.empty())
        return nullptr;
    for (const TextFamily& f : kFamilies)
        if (f.pre.name == pre_name)
            return &f;
    return nullptr;
}

const TextFamily* find_text_family(std::string_view pre_name, std::string_view tokenizer_model) {
    if (!pre_name.empty())
        return find_text_family_by_pre(pre_name);
    for (const TextFamily& f : kFamilies)
        if (f.pre.name.empty() && f.tokenizer_model == tokenizer_model)
            return &f;
    return nullptr;
}

const TextFamily* find_text_family_by_arch(std::string_view arch) {
    for (const TextFamily& f : kFamilies)
        if (f.matches_arch(arch))
            return &f;
    return nullptr;
}

std::string supported_tokenizer_names() {
    std::string out;
    for (const TextFamily& f : kFamilies) {
        if (!out.empty())
            out += ", ";
        out += f.pre.name.empty() ? f.tokenizer_model : f.pre.name;
    }
    return out;
}

} // namespace am
