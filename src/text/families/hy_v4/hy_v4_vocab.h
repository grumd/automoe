#pragma once

#include <array>
#include <string_view>

namespace am {

// End-of-generation token texts beyond EOS/EOT/EOM. Hy4.1-flash uses full-width vertical bars (U+FF5C).
inline constexpr std::array<std::string_view, 1> kHyV4EogTexts = {"<\xef\xbd\x9c"
                                                                  "hy_end:opensource\xef\xbd\x9c>"};

} // namespace am
