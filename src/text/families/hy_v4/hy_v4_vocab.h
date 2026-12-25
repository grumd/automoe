#pragma once

#include <array>
#include <string_view>

namespace am {

// End-of-generation token texts beyond EOS/EOT/EOM. Hy4.1-flash uses full-width vertical bars (U+FF5C), with
// checkpoint-specific HYTK suffixes (:opensource in HF/Xylolabs, :6124c78e in AngelSlim).
inline constexpr std::array<std::string_view, 2> kHyV4EogTexts = {
    "<\xef\xbd\x9c"
    "hy_end:opensource\xef\xbd\x9c>",
    "<\xef\xbd\x9c"
    "hy_end:6124c78e\xef\xbd\x9c>",
};

} // namespace am
