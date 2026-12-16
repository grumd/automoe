#pragma once

#include "text/output_parser.h"
#include "text/pre_tokenizer.h"

#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace am {

// One model family's text behaviour. The registry table is the only place that lists families.
struct TextFamily {
    PreTokenizer pre;                           // pre.name is the tokenizer.ggml.pre value
    std::span<const std::string_view> eog_texts; // end-of-generation token texts beyond EOS/EOT/EOM
    bool (*matches_arch)(std::string_view arch);
    std::unique_ptr<OutputParser> (*make_parser)();
};

std::span<const TextFamily> text_families();

// The family whose pre-tokenizer is `pre_name`, or nullptr.
const TextFamily* find_text_family_by_pre(std::string_view pre_name);

// The family for a model architecture (general.architecture), or nullptr.
const TextFamily* find_text_family_by_arch(std::string_view arch);

// The registered tokenizer.ggml.pre names, comma separated, for error messages.
std::string supported_pre_tokenizer_names();

} // namespace am
