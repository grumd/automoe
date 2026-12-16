#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace am {

// Read-only history of one sequence for one step. Spans point into engine storage and are valid only during the
// prepare()/forward() call that receives them (and the synchronous drafter hooks of the same step). Never retain it.
struct SequenceView {
    uint64_t id = 0;                   // unique per admission, never reused
    std::span<const int32_t> tokens{}; // tokens[c] = token of cell c; every cell before the step
    std::span<const std::array<int32_t, 4>> prompt_positions{}; // (t, y, x, z) per prompt cell; empty = text
    int64_t n_prompt = 0;
    int64_t gen_pos0 = 0; // position of cell n_prompt

    // -1 = missing (before the start, or past the history).
    int32_t token(int64_t cell) const { return cell < 0 || cell >= int64_t(tokens.size()) ? -1 : tokens[size_t(cell)]; }

    // The one place that knows a sequence's positions: text is (cell, cell, cell, cell); a table prompt cell reads its
    // table; a generated (text) cell advances from gen_pos0.
    std::array<int32_t, 4> pos4(int64_t cell) const {
        if (prompt_positions.empty())
            return {int32_t(cell), int32_t(cell), int32_t(cell), int32_t(cell)};
        if (cell < int64_t(prompt_positions.size()))
            return prompt_positions[size_t(cell)];
        const int64_t t = gen_pos0 + cell - n_prompt;
        return {int32_t(t), int32_t(t), int32_t(t), int32_t(t)};
    }
};

} // namespace am
