#pragma once

#include <array>
#include <string_view>

namespace am {

// End-of-generation token texts beyond EOS/EOT/EOM, as llama.cpp's llama_vocab sets them for this family: the
// GGUF's EOS is <turn|>; <eos> and the tool response opener also end a reply.
inline constexpr std::array<std::string_view, 3> kGemma4EogTexts = {"<eos>", "<turn|>", "<|tool_response>"};

} // namespace am
