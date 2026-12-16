#pragma once

#include "model/sequence_view.h"

#include <cstdint>
#include <span>

namespace am::test {

// A text sequence's history for SeqSlice::seq: tokens[c] is cell c's token, and every cell's position is c.
inline SequenceView text_view(std::span<const int32_t> tokens) {
    return {.tokens = tokens};
}

} // namespace am::test
