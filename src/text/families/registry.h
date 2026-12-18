#pragma once

#include "base/result.h"
#include "text/output_parser.h"
#include "text/pre_tokenizer.h"

#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace am {

// How a BPE vocab spells text. Bytes: GPT-2 byte alphabet, one printable codepoint per byte. Spm: raw UTF-8 with
// spaces escaped as U+2581 and unknown bytes as <0xXX> tokens (llama.cpp's gemma4 style BPE).
enum class BpeKind { Bytes, Spm };

// One model family's optional request policy: normalizes and validates the template body before rendering.
using RequestPolicy = Result<void> (*)(nlohmann::ordered_json& template_body);

// One model family's text behaviour. The registry table is the only place that lists families.
struct TextFamily {
    PreTokenizer pre;                 // pre.name is the tokenizer.ggml.pre value; empty when the GGUF has none
    std::string_view tokenizer_model; // the tokenizer.ggml.model value
    BpeKind bpe_kind;
    bool newline_run_lookup = false; // Spm: a newline-only pre-token that is a vocab entry is that one token
    bool force_bos = false;          // a BOS is added whatever the GGUF's add_bos_token says (needs a BOS token)
    // The chat template's own ending: a prompt rendered with the generation prompt that still ends with
    // `closed_turn` gets `model_turn` appended (llama.cpp does this for gemma4, whose template adds none after a
    // tool response that closed its turn). Both empty: the prompt is kept as rendered.
    std::string_view closed_turn;
    std::string_view model_turn;
    std::span<const std::string_view> eog_texts; // end-of-generation token texts beyond EOS/EOT/EOM
    bool (*matches_arch)(std::string_view arch);
    std::unique_ptr<OutputParser> (*make_parser)();
    RequestPolicy request_policy = nullptr; // run before rendering the chat template; null: no policy
};

std::span<const TextFamily> text_families();

// The family whose pre-tokenizer is `pre_name` (non-empty), or nullptr.
const TextFamily* find_text_family_by_pre(std::string_view pre_name);

// The family for a model architecture (general.architecture), or nullptr.
const TextFamily* find_text_family_by_arch(std::string_view arch);

// The family of a tokenizer: by tokenizer.ggml.pre when the GGUF has one (`pre_name` non-empty), else by
// tokenizer.ggml.model among the families that name no pre-tokenizer. nullptr when none matches.
const TextFamily* find_text_family(std::string_view pre_name, std::string_view tokenizer_model);

// The registered tokenizers, comma separated, for error messages: pre names, or models for families without one.
std::string supported_tokenizer_names();

} // namespace am
