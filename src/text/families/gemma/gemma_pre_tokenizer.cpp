#include "text/families/gemma/gemma_pre_tokenizer.h"

namespace am {

void split_gemma4(std::span<const uint32_t> cpts, std::vector<size_t>& lengths) {
    for (size_t i = 0; i < cpts.size();) {
        const bool newline = cpts[i] == '\n';
        size_t j = i;
        while (j < cpts.size() && (cpts[j] == '\n') == newline)
            ++j;
        lengths.push_back(j - i);
        i = j;
    }
}

} // namespace am
