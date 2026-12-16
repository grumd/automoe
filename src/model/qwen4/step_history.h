#pragma once

// The step inputs Qwen4 derives from a sequence's history: the indexer's block-first positions and the PLE n-gram
// predecessors.

#include "model/sequence_view.h"

#include <array>
#include <cstdint>
#include <span>

namespace am {

// The 4-tuple qsa_pool_keys rotates a completed indexer block with: the position of the block's first cell.
inline std::array<int32_t, 4> block_first_pos4(const SequenceView& seq, int64_t cell, int compress_ratio) {
    return seq.pos4((cell / compress_ratio) * compress_ratio);
}

// The out.size() tokens before first_cell, oldest first, -1 before the sequence start. Empty at cell 0 and without
// history, which hashes the same as every predecessor missing.
inline std::span<const int32_t> ple_predecessors(const SequenceView* seq, int64_t first_cell, std::span<int32_t> out) {
    if (seq == nullptr || first_cell == 0 || out.empty())
        return {};
    const int64_t n = int64_t(out.size());
    for (int64_t k = 0; k < n; ++k)
        out[size_t(k)] = seq->token(first_cell - n + k);
    return out;
}

} // namespace am
