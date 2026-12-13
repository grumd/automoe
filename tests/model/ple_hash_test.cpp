// Unit tests for PLE n-gram hashing (no GPU required).

#include "model/qwen4/ple_hash.h"

#include <array>
#include <cstdint>
#include <doctest.h>
#include <vector>

using namespace am;

namespace {

struct TestPleSetup {
    static constexpr uint32_t kEos = 248044;
    std::array<uint64_t, 3> mult{23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    std::array<uint32_t, 4> vocab{10000019U, 10000079U, 10000223U, 10000229U};
    std::array<uint32_t, 4> offsets{0U, 10000019U, 20000098U, 30000321U};

    PleHashConfig config() const {
        return PleHashConfig{
            .ngram_size = 3,
            .heads_per_ngram = 2,
            .eos_token_id = kEos,
            .multipliers = mult,
            .head_vocab_sizes = vocab,
            .head_offsets = offsets,
        };
    }

    std::array<int64_t, 4> expected_row(int64_t c0, int64_t c1, int64_t c2) const {
        const uint64_t bi = uint64_t(c0) * mult[0] ^ uint64_t(c1) * mult[1];
        const uint64_t tri = bi ^ uint64_t(c2) * mult[2];
        return {
            int64_t(bi % vocab[0] + offsets[0]),
            int64_t(bi % vocab[1] + offsets[1]),
            int64_t(tri % vocab[2] + offsets[2]),
            int64_t(tri % vocab[3] + offsets[3]),
        };
    }
};

} // namespace

TEST_CASE("ple_hash_tokens: empty, short prefixes, and EOS cut rule") {
    const TestPleSetup s;
    const PleHashConfig cfg = s.config();
    const int64_t eos = int64_t(TestPleSetup::kEos);

    // Empty token sequence succeeds.
    {
        std::vector<int64_t> out;
        CHECK(ple_hash_tokens(cfg, {}, {}, out).ok());
    }

    // Single token at sequence start (empty predecessors -> both missing -> EOS).
    {
        const std::vector<int32_t> toks{42};
        std::vector<int64_t> out(4);
        REQUIRE(ple_hash_tokens(cfg, toks, {}, out).ok());
        const auto exp = s.expected_row(42, eos, eos);
        for (size_t h = 0; h < 4; ++h)
            CHECK(out[h] == exp[h]);
    }

    // Short sequence [10, 20, 30] with empty predecessors.
    {
        const std::vector<int32_t> toks{10, 20, 30};
        std::vector<int64_t> out(3 * 4);
        REQUIRE(ple_hash_tokens(cfg, toks, {}, out).ok());

        const auto e0 = s.expected_row(10, eos, eos);
        const auto e1 = s.expected_row(20, 10, eos);
        const auto e2 = s.expected_row(30, 20, 10);
        for (size_t h = 0; h < 4; ++h) {
            CHECK(out[0 * 4 + h] == e0[h]);
            CHECK(out[1 * 4 + h] == e1[h]);
            CHECK(out[2 * 4 + h] == e2[h]);
        }
    }

    // EOS as current token does NOT cut its own predecessors; next token sees EOS at s=1 which cuts s=1 and s=2.
    {
        const std::vector<int32_t> toks{10, 20, int32_t(TestPleSetup::kEos), 30, 40};
        std::vector<int64_t> out(toks.size() * 4);
        REQUIRE(ple_hash_tokens(cfg, toks, {}, out).ok());

        const auto e2 = s.expected_row(eos, 20, 10);  // current == EOS keeps predecessors (20, 10)
        const auto e3 = s.expected_row(30, eos, eos); // s=1 is EOS -> cuts s=2 (20) to EOS too
        const auto e4 = s.expected_row(40, 30, eos);  // s=1 is 30, s=2 is EOS -> keeps 30, cuts s=2 to EOS
        for (size_t h = 0; h < 4; ++h) {
            CHECK(out[2 * 4 + h] == e2[h]);
            CHECK(out[3 * 4 + h] == e3[h]);
            CHECK(out[4 * 4 + h] == e4[h]);
        }
    }

    // Negative predecessor cuts itself and older predecessors to EOS.
    {
        const std::vector<int32_t> toks{99};
        const std::vector<int32_t> prev{77, -1}; // oldest=77, newest=-1 -> both cut to EOS
        std::vector<int64_t> out(4);
        REQUIRE(ple_hash_tokens(cfg, toks, prev, out).ok());
        const auto exp = s.expected_row(99, eos, eos);
        for (size_t h = 0; h < 4; ++h)
            CHECK(out[h] == exp[h]);
    }
}

TEST_CASE("ple_hash_tokens: multi-token chunk matches token-by-token with predecessors") {
    const TestPleSetup s;
    const PleHashConfig cfg = s.config();

    const std::vector<int32_t> seq{101,
                                   202,
                                   int32_t(TestPleSetup::kEos),
                                   303,
                                   404,
                                   505,
                                   606,
                                   int32_t(TestPleSetup::kEos),
                                   int32_t(TestPleSetup::kEos),
                                   707};
    const size_t n_heads = size_t(cfg.n_heads());

    std::vector<int64_t> bulk(seq.size() * n_heads);
    REQUIRE(ple_hash_tokens(cfg, seq, {}, bulk).ok());

    std::vector<int64_t> step_by_step(seq.size() * n_heads);
    for (size_t i = 0; i < seq.size(); ++i) {
        const std::array<int32_t, 2> prev{i >= 2 ? seq[i - 2] : -1, i >= 1 ? seq[i - 1] : -1};
        const std::span<const int32_t> one(&seq[i], 1);
        const std::span<int64_t> out_slice(&step_by_step[i * n_heads], n_heads);
        REQUIRE(ple_hash_tokens(cfg, one, prev, out_slice).ok());
    }
    CHECK(bulk == step_by_step);

    // Also test splitting into two chunks [0..4) and [4..end).
    std::vector<int64_t> chunked(seq.size() * n_heads);
    REQUIRE(ple_hash_tokens(cfg, std::span(seq).subspan(0, 4), {}, std::span(chunked).subspan(0, 4 * n_heads)).ok());
    const std::array<int32_t, 2> mid_prev{seq[2], seq[3]};
    REQUIRE(ple_hash_tokens(cfg, std::span(seq).subspan(4), mid_prev, std::span(chunked).subspan(4 * n_heads)).ok());
    CHECK(bulk == chunked);
}

TEST_CASE("ple_hash_tokens: invalid arguments return errors") {
    const TestPleSetup s;
    PleHashConfig bad = s.config();
    const std::vector<int32_t> toks{1, 2};
    std::vector<int64_t> out(8);

    bad.ngram_size = 1;
    CHECK(!ple_hash_tokens(bad, toks, {}, out).ok());

    bad = s.config();
    bad.heads_per_ngram = 0;
    CHECK(!ple_hash_tokens(bad, toks, {}, out).ok());

    std::array<uint32_t, 4> zero_vocab{10, 0, 10, 10};
    bad = s.config();
    bad.head_vocab_sizes = zero_vocab;
    CHECK(!ple_hash_tokens(bad, toks, {}, out).ok());

    // Wrong predecessor count.
    const std::array<int32_t, 1> short_prev{5};
    CHECK(!ple_hash_tokens(s.config(), toks, short_prev, out).ok());

    // Wrong output size.
    std::vector<int64_t> short_out(4);
    CHECK(!ple_hash_tokens(s.config(), toks, {}, short_out).ok());
}
