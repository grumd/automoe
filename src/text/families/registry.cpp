#include "text/families/registry.h"

#include "text/families/gemma/gemma_output.h"
#include "text/families/gemma/gemma_pre_tokenizer.h"
#include "text/families/gemma/gemma_vocab.h"
#include "text/families/hy_v4/hy_v4_output.h"
#include "text/families/hy_v4/hy_v4_pre_tokenizer.h"
#include "text/families/hy_v4/hy_v4_request.h"
#include "text/families/hy_v4/hy_v4_vocab.h"
#include "text/families/nemochonk/nemochonk_output.h"
#include "text/families/nemochonk/nemochonk_pre_tokenizer.h"
#include "text/families/nemochonk/nemochonk_request.h"
#include "text/families/nemochonk/nemochonk_vocab.h"
#include "text/families/qwen/qwen_output.h"
#include "text/families/qwen/qwen_pre_tokenizer.h"
#include "text/families/qwen/qwen_vocab.h"
#include "text/request_policy.h"

#include <array>

namespace am {

namespace {

// llama.cpp maps tokenizer.ggml.pre "qwen4" (ignore_merges=true) and "qwen35" (ignore_merges=false, used by
// Agnes 3.1 Pro) to LLAMA_VOCAB_PRE_TYPE_QWEN35.
// Gemma 4 has no tokenizer.ggml.pre: its tokenizer.ggml.model "gemma4" names the family (llama.cpp's GEMMA4 pre
// type), and a BOS is always added.
// NemoChonk's Tekken v15 tokenizer uses pre "tekken-num3" (llama.cpp's TEKKEN_NUM3: ignore_merges, BOS forced).
// Hy4.1-flash uses pre "hy_v4" (llama.cpp's HY_V4: num3, cjk_run, deepseek3).
const std::array<TextFamily, 5> kFamilies = {{
    {.pre = {"qwen4", split_qwen35, true},
     .tokenizer_model = "gpt2",
     .bpe_kind = BpeKind::Bytes,
     .newline_run_lookup = false,
     .force_bos = false,
     .closed_turn = {},
     .model_turn = {},
     .eog_texts = kQwenEogTexts,
     .matches_arch = [](std::string_view arch) { return arch.starts_with("qwen"); },
     .make_parser = make_qwen_output_parser,
     .request_policy = apply_enable_thinking_request_policy},
    {.pre = {"qwen35", split_qwen35, false},
     .tokenizer_model = "gpt2",
     .bpe_kind = BpeKind::Bytes,
     .newline_run_lookup = false,
     .force_bos = false,
     .closed_turn = {},
     .model_turn = {},
     .eog_texts = kQwenEogTexts,
     .matches_arch = [](std::string_view) { return false; },
     .make_parser = make_qwen_output_parser,
     .request_policy = apply_enable_thinking_request_policy},
    {.pre = {"", split_gemma4, false},
     .tokenizer_model = "gemma4",
     .bpe_kind = BpeKind::Spm,
     .newline_run_lookup = true,
     .force_bos = true,
     .closed_turn = "<turn|>\n",
     .model_turn = "<|turn>model\n",
     .eog_texts = kGemma4EogTexts,
     .matches_arch = [](std::string_view arch) { return arch.starts_with("gemma4"); },
     .make_parser = make_gemma_output_parser,
     .request_policy = apply_enable_thinking_request_policy},
    {.pre = {"tekken-num3", split_tekken_num3, true},
     .tokenizer_model = "gpt2",
     .bpe_kind = BpeKind::Bytes,
     .newline_run_lookup = false,
     .force_bos = true,
     .closed_turn = {},
     .model_turn = {},
     .eog_texts = kNemochonkEogTexts,
     .matches_arch = [](std::string_view arch) { return arch == "nemochonk"; },
     .make_parser = make_nemochonk_output_parser,
     .request_policy = apply_nemochonk_request_policy},
    {.pre = {"hy_v4", split_hy_v4, false},
     .tokenizer_model = "gpt2",
     .bpe_kind = BpeKind::Bytes,
     .newline_run_lookup = false,
     .force_bos = false,
     .closed_turn = {},
     .model_turn = {},
     .eog_texts = kHyV4EogTexts,
     .matches_arch = [](std::string_view arch) { return arch.starts_with("hy_v4"); },
     .make_parser = make_hy_v4_output_parser,
     .request_policy = apply_hy_v4_request_policy},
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
