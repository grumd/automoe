#pragma once

#include <array>
#include <string_view>

namespace am {

// End-of-generation token texts beyond EOS/EOT/EOM, as llama.cpp's llama_vocab sets them for this family: the ChatML
// ends and the FIM pad, repo and file separator tokens.
inline constexpr std::array<std::string_view, 6> kQwenEogTexts = {"<|im_end|>",   "<|endoftext|>", "<|fim_pad|>",
                                                                  "<|fim_repo|>", "<|repo_name|>", "<|file_sep|>"};

} // namespace am
