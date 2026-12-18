#pragma once

#include <array>
#include <string_view>

namespace am {

// End-of-generation token texts beyond EOS/EOT/EOM. Tekken v15's EOS is "</s>" (also named explicitly by
// llama.cpp's EOG list); the GGUF has no EOT/EOM ids.
inline constexpr std::array<std::string_view, 1> kNemochonkEogTexts = {"</s>"};

} // namespace am
