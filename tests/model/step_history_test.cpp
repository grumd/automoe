// The step inputs Qwen4 derives from a SequenceView, against the per-step values the engine used to compute itself.
#include "model/qwen4/step_history.h"
#include "model/sequence_view.h"

#include <array>
#include <cstdint>
#include <doctest.h>
#include <span>
#include <vector>

namespace {

constexpr int kRatio = 4;
constexpr int kPrev = 2;

// A prompt of 6 text cells, a 3x4 image (12 cells sharing t = 6), then 5 text cells, plus 4 generated tokens.
struct History {
    std::vector<int32_t> tokens;
    std::vector<std::array<int32_t, 4>> prompt_positions;
    int64_t n_prompt = 0;
    int64_t gen_pos0 = 0;

    History() {
        for (int i = 0; i < 6; ++i)
            prompt_positions.push_back({i, i, i, 0});
        for (int i = 0; i < 12; ++i)
            prompt_positions.push_back({6, 6 + i / 4, 6 + i % 4, 0});
        for (int i = 0; i < 5; ++i)
            prompt_positions.push_back({10 + i, 10 + i, 10 + i, 0});
        n_prompt = int64_t(prompt_positions.size());
        gen_pos0 = 15;
        for (int64_t c = 0; c < n_prompt + 4; ++c)
            tokens.push_back(int32_t(100 + c));
    }
    am::SequenceView view() const {
        return {.id = 7,
                .tokens = tokens,
                .prompt_positions = prompt_positions,
                .n_prompt = n_prompt,
                .gen_pos0 = gen_pos0};
    }
    // The engine's former Sequence::pos4_of_cell.
    std::array<int32_t, 4> explicit_pos4(int64_t cell) const {
        if (prompt_positions.empty())
            return {int32_t(cell), int32_t(cell), int32_t(cell), int32_t(cell)};
        if (cell < int64_t(prompt_positions.size()))
            return prompt_positions[size_t(cell)];
        const int64_t t = gen_pos0 + cell - n_prompt;
        return {int32_t(t), int32_t(t), int32_t(t), int32_t(t)};
    }
    // The engine's former predecessors(): empty at cell 0, else kPrev tokens with -1 before the start.
    std::vector<int32_t> explicit_prev(int64_t cell) const {
        std::vector<int32_t> out;
        if (cell == 0)
            return out;
        for (int k = 0; k < kPrev; ++k) {
            const int64_t c = cell - kPrev + k;
            out.push_back(c < 0 ? -1 : tokens[size_t(c)]);
        }
        return out;
    }
};

void check_cells(const History& h, const am::SequenceView& v, int64_t first, int n) {
    for (int64_t cell = first; cell < first + n; ++cell) {
        CAPTURE(cell);
        CHECK(v.pos4(cell) == h.explicit_pos4(cell));
        CHECK(am::block_first_pos4(v, cell, kRatio) == h.explicit_pos4((cell / kRatio) * kRatio));
    }
    std::array<int32_t, kPrev> buf{};
    const std::span<const int32_t> prev = am::ple_predecessors(&v, first, buf);
    const std::vector<int32_t> want = h.explicit_prev(first);
    CHECK(std::vector<int32_t>(prev.begin(), prev.end()) == want);
}

} // namespace

TEST_CASE("SequenceView: a table prefill in chunks matches the engine's explicit values") {
    const History h;
    const am::SequenceView v = h.view();
    // The engine staged prompt_pos[((start + j) / ratio) * ratio] for a table chunk.
    for (const auto& [start, n] : {std::pair{0, 5}, std::pair{5, 9}, std::pair{14, 9}}) {
        CAPTURE(start);
        check_cells(h, v, start, n);
        for (int j = 0; j < n; ++j)
            CHECK(am::block_first_pos4(v, start + j, kRatio) ==
                  h.prompt_positions[size_t(((start + j) / kRatio) * kRatio)]);
    }
}

TEST_CASE("SequenceView: decode past n_prompt and a W=5 verify window") {
    const History h;
    const am::SequenceView v = h.view();
    for (int64_t cell = h.n_prompt; cell < h.n_prompt + 4; ++cell)
        check_cells(h, v, cell, 1);
    check_cells(h, v, h.n_prompt - 2, 5); // crosses n_prompt and an indexer block edge
    CHECK(v.pos4(h.n_prompt) == std::array<int32_t, 4>{15, 15, 15, 15});
}

TEST_CASE("SequenceView: a text slice in a mixed table batch and the first cell") {
    const History h;
    History text;
    text.prompt_positions.clear();
    text.gen_pos0 = text.n_prompt;
    const am::SequenceView tv = text.view();
    check_cells(text, tv, 9, 1);
    CHECK(am::block_first_pos4(tv, 9, kRatio) == std::array<int32_t, 4>{8, 8, 8, 8});

    const am::SequenceView v = h.view();
    std::array<int32_t, kPrev> buf{};
    CHECK(am::ple_predecessors(&v, 0, buf).empty());
    const std::span<const int32_t> at1 = am::ple_predecessors(&v, 1, buf);
    REQUIRE(at1.size() == size_t(kPrev));
    CHECK(at1[0] == -1);
    CHECK(at1[1] == h.tokens[0]);
    CHECK(am::ple_predecessors(nullptr, 5, buf).empty());
    CHECK(v.token(-1) == -1);
    CHECK(v.token(int64_t(h.tokens.size())) == -1);
}
