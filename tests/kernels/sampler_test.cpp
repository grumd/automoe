// GPU sampler unit tests: greedy argmax (ties, negatives, full 248320 vocab, batch sizes),
// stochastic filtering (temperature, min_p, top_k, top_p vs CPU fp64 reference distribution),
// determinism, mapped-pinned output, and CUDA graph capture/replay.

#include "../gpu/gpu_test.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <doctest.h>
#include <numeric>
#include <random>
#include <set>
#include <vector>

using namespace am;
using am::test::must;

namespace {

template <class T>
gpu::DeviceBuffer upload(const std::vector<T>& v, const gpu::Stream& stream) {
    auto buf = must(gpu::DeviceBuffer::create(0, std::max<size_t>(v.size(), 1) * sizeof(T)));
    if (!v.empty())
        gpu::copy_async(buf.data(), v.data(), v.size() * sizeof(T), stream);
    return buf;
}

template <class T>
std::vector<T> download(const gpu::DeviceBuffer& buf, size_t n, const gpu::Stream& stream) {
    std::vector<T> v(n);
    if (n > 0)
        gpu::copy_async(v.data(), buf.data(), n * sizeof(T), stream);
    stream.sync();
    return v;
}

// Reference fp64 categorical distribution matching sample_tokens semantics.
std::vector<double> cpu_ref_probs(const std::vector<float>& logits, const kernels::SamplingParams& p) {
    const int64_t n = int64_t(logits.size());
    std::vector<double> out(size_t(n), 0.0);

    int32_t argmax_id = 0;
    float max_logit = logits[0];
    for (int64_t i = 1; i < n; ++i) {
        if (logits[size_t(i)] > max_logit) {
            max_logit = logits[size_t(i)];
            argmax_id = int32_t(i);
        }
    }
    if (p.temperature <= 0.0f || p.top_k == 1 || p.top_p <= 0.0f) {
        out[size_t(argmax_id)] = 1.0;
        return out;
    }

    const double inv_t = 1.0 / double(p.temperature);
    struct Cand {
        int32_t id;
        float logit;
        double prob;
    };
    std::vector<Cand> cands;
    cands.reserve(size_t(n));
    for (int64_t i = 0; i < n; ++i) {
        const double pr = std::exp((double(logits[size_t(i)]) - double(max_logit)) * inv_t);
        if (p.min_p <= 0.0f || int32_t(i) == argmax_id || pr >= double(p.min_p))
            cands.push_back({int32_t(i), logits[size_t(i)], pr});
    }
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.logit != b.logit)
            return a.logit > b.logit;
        return a.id < b.id;
    });
    if (p.top_k > 0 && size_t(p.top_k) < cands.size())
        cands.resize(size_t(p.top_k));

    double sum = 0.0;
    for (const Cand& c : cands)
        sum += c.prob;

    if (p.top_p < 1.0f) {
        const double target = double(p.top_p) * sum;
        double acc = 0.0;
        size_t cut = cands.size();
        for (size_t i = 0; i < cands.size(); ++i) {
            acc += cands[i].prob;
            if (acc >= target) {
                cut = i + 1;
                break;
            }
        }
        cands.resize(std::max<size_t>(cut, 1));
        sum = 0.0;
        for (const Cand& c : cands)
            sum += c.prob;
    }

    for (const Cand& c : cands)
        out[size_t(c.id)] = c.prob / sum;
    return out;
}

} // namespace

TEST_CASE("sample_tokens greedy argmax: ties, negatives, n_vocab=248320, n_seqs=0,1,8") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // n_seqs = 0 is a clean no-op.
    CHECK(kernels::sample_workspace_bytes(0, 248320) == 0);
    kernels::sample_tokens(nullptr, 0, 248320, nullptr, nullptr, nullptr, 0, stream.get());
    kernels::sample_greedy(nullptr, 0, 248320, nullptr, stream.get());
    stream.sync();

    SUBCASE("single sequence with full Qwen4 vocab (248320) and ties") {
        constexpr int64_t n_vocab = 248320;
        std::vector<float> logits(size_t(n_vocab), -100.0f);
        // Tie at -5.25f across scattered indices: lowest id must win.
        logits[248319] = -5.25f;
        logits[123456] = -5.25f;
        logits[4219] = -5.25f;
        logits[50000] = -5.25f;

        auto d_logits = upload(logits, stream);
        std::vector<kernels::SamplingParams> params(1);
        params[0].temperature = 0.0f;
        auto d_params = upload(params, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
        const size_t ws_bytes = kernels::sample_workspace_bytes(1, n_vocab);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));

        kernels::sample_tokens(static_cast<const float*>(d_logits.data()), 1, n_vocab,
                               static_cast<const kernels::SamplingParams*>(d_params.data()),
                               static_cast<int32_t*>(d_out.data()), d_ws.data(), ws_bytes, stream.get());
        CHECK(download<int32_t>(d_out, 1, stream)[0] == 4219);

        kernels::sample_greedy(static_cast<const float*>(d_logits.data()), 1, n_vocab,
                               static_cast<int32_t*>(d_out.data()), stream.get());
        CHECK(download<int32_t>(d_out, 1, stream)[0] == 4219);
    }

    SUBCASE("batch of 8 sequences with negative logits, ties, and mapped pinned output") {
        constexpr int64_t n_seqs = 8;
        constexpr int64_t n_vocab = 4096;
        std::vector<float> logits(static_cast<size_t>(n_seqs * n_vocab), -1000.0f);
        std::vector<int32_t> expected(static_cast<size_t>(n_seqs));
        for (int64_t s = 0; s < n_seqs; ++s) {
            float* row = logits.data() + s * n_vocab;
            if (s == 0) {
                // All equal negative logits -> id 0
                std::fill(row, row + n_vocab, -42.0f);
                expected[size_t(s)] = 0;
            } else if (s == 1) {
                // Tie at +0.0f and -0.0f -> lowest id
                std::fill(row, row + n_vocab, -1.0f);
                row[3000] = +0.0f;
                row[100] = -0.0f;
                expected[size_t(s)] = 100;
            } else {
                const int32_t win = int32_t((s * 503 + 17) % n_vocab);
                row[win] = -10.0f + float(s);
                expected[size_t(s)] = win;
            }
        }

        auto d_logits = upload(logits, stream);
        std::vector<kernels::SamplingParams> params(static_cast<size_t>(n_seqs));
        for (auto& p : params)
            p.temperature = -1.0f;
        auto d_params = upload(params, stream);
        auto pinned_out = must(gpu::PinnedBuffer::create(size_t(n_seqs) * sizeof(int32_t)));
        const size_t ws_bytes = kernels::sample_workspace_bytes(n_seqs, n_vocab);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));

        kernels::sample_tokens(static_cast<const float*>(d_logits.data()), n_seqs, n_vocab,
                               static_cast<const kernels::SamplingParams*>(d_params.data()),
                               static_cast<int32_t*>(pinned_out.device_ptr()), d_ws.data(), ws_bytes, stream.get());
        stream.sync();

        const auto* got = static_cast<const int32_t*>(pinned_out.host());
        for (int64_t s = 0; s < n_seqs; ++s)
            CHECK(got[s] == expected[size_t(s)]);
    }
}

TEST_CASE("sample_tokens stochastic: top_k=1, filtering vs CPU fp64, determinism, and CUDA graph") {
    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    SUBCASE("top_k=1 matches greedy regardless of temperature and seed") {
        constexpr int64_t n_vocab = 2048;
        std::mt19937 rng(12345);
        std::normal_distribution<float> dist(0.0f, 3.0f);
        std::vector<float> logits(static_cast<size_t>(n_vocab));
        for (float& v : logits)
            v = dist(rng);
        const int32_t greedy_id = int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());

        auto d_logits = upload(logits, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
        const size_t ws_bytes = kernels::sample_workspace_bytes(1, n_vocab);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));

        for (uint64_t seed : {0ULL, 1ULL, 42ULL, 999999ULL}) {
            kernels::SamplingParams p;
            p.temperature = 1.5f;
            p.top_k = 1;
            p.seed = seed;
            p.step = 7;
            auto d_params = upload(std::vector<kernels::SamplingParams>{p}, stream);
            kernels::sample_tokens(static_cast<const float*>(d_logits.data()), 1, n_vocab,
                                   static_cast<const kernels::SamplingParams*>(d_params.data()),
                                   static_cast<int32_t*>(d_out.data()), d_ws.data(), ws_bytes, stream.get());
            CHECK(download<int32_t>(d_out, 1, stream)[0] == greedy_id);
        }
    }

    SUBCASE("empirical distribution matches CPU fp64 for temperature, min_p, top_k, top_p") {
        // 64 tokens with structured logits so every filter exercises a distinct non-trivial support.
        constexpr int64_t n_vocab = 64;
        std::vector<float> logits(size_t(n_vocab), -8.0f);
        logits[5] = 4.0f;
        logits[19] = 3.6f;
        logits[31] = 3.2f;
        logits[2] = 2.7f;
        logits[44] = 2.0f;
        logits[60] = 1.1f;
        logits[11] = 0.5f;

        struct Case {
            const char* name;
            kernels::SamplingParams p;
        };
        const std::vector<Case> cases = {
            {"temp_only", {.temperature = 0.9f, .top_k = 0, .top_p = 1.0f, .min_p = 0.0f}},
            {"min_p_only", {.temperature = 1.0f, .top_k = 0, .top_p = 1.0f, .min_p = 0.25f}},
            {"top_k_only", {.temperature = 1.0f, .top_k = 4, .top_p = 1.0f, .min_p = 0.0f}},
            {"top_p_only", {.temperature = 1.0f, .top_k = 0, .top_p = 0.80f, .min_p = 0.0f}},
            {"combined", {.temperature = 0.8f, .top_k = 5, .top_p = 0.85f, .min_p = 0.10f}},
        };

        // Sample 2000 draws in parallel (as 2000 sequences) per case for tight chi-squared verification.
        constexpr int64_t n_draws = 2000;
        std::vector<float> batch_logits(size_t(n_draws * n_vocab));
        for (int64_t d = 0; d < n_draws; ++d)
            std::copy(logits.begin(), logits.end(), batch_logits.begin() + d * n_vocab);
        auto d_logits = upload(batch_logits, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_draws) * sizeof(int32_t)));
        const size_t ws_bytes = kernels::sample_workspace_bytes(n_draws, n_vocab);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));

        for (const Case& tc : cases) {
            CAPTURE(tc.name);
            const std::vector<double> ref = cpu_ref_probs(logits, tc.p);
            std::vector<kernels::SamplingParams> params(size_t(n_draws), tc.p);
            for (int64_t d = 0; d < n_draws; ++d) {
                params[size_t(d)].seed = 1337;
                params[size_t(d)].step = uint64_t(d);
            }
            auto d_params = upload(params, stream);
            kernels::sample_tokens(static_cast<const float*>(d_logits.data()), n_draws, n_vocab,
                                   static_cast<const kernels::SamplingParams*>(d_params.data()),
                                   static_cast<int32_t*>(d_out.data()), d_ws.data(), ws_bytes, stream.get());
            const std::vector<int32_t> draws = download<int32_t>(d_out, size_t(n_draws), stream);

            std::vector<int> counts(size_t(n_vocab), 0);
            for (int32_t id : draws) {
                REQUIRE(id >= 0);
                REQUIRE(id < n_vocab);
                // Zero-probability tokens outside the filtered support must never be drawn.
                CHECK(ref[size_t(id)] > 0.0);
                counts[size_t(id)]++;
            }

            // Check empirical frequencies against reference probabilities (max abs error < 0.035).
            double max_err = 0.0;
            for (int64_t i = 0; i < n_vocab; ++i) {
                const double emp = double(counts[size_t(i)]) / double(n_draws);
                max_err = std::max(max_err, std::abs(emp - ref[size_t(i)]));
            }
            CHECK(max_err < 0.035);
        }
    }

    SUBCASE("determinism and CUDA graph capture/replay") {
        constexpr int64_t n_seqs = 4;
        constexpr int64_t n_vocab = 1024;
        std::mt19937 rng(777);
        std::normal_distribution<float> dist(0.0f, 2.0f);
        std::vector<float> logits(size_t(n_seqs * n_vocab));
        for (float& v : logits)
            v = dist(rng);

        std::vector<kernels::SamplingParams> params(static_cast<size_t>(n_seqs));
        params[0] = {.temperature = 0.0f, .seed = 1, .step = 0};
        params[1] = {.temperature = 1.0f, .top_k = 20, .top_p = 0.95f, .min_p = 0.0f, .seed = 42, .step = 3};
        params[2] = {.temperature = 0.8f, .top_k = 0, .top_p = 0.9f, .min_p = 0.05f, .seed = 42, .step = 3};
        params[3] = {.temperature = 1.2f, .top_k = 0, .top_p = 1.0f, .min_p = 0.0f, .seed = 99, .step = 10};

        auto d_logits = upload(logits, stream);
        auto d_params = upload(params, stream);
        auto d_out_eager = must(gpu::DeviceBuffer::create(0, size_t(n_seqs) * sizeof(int32_t)));
        auto d_out_graph = must(gpu::DeviceBuffer::create(0, size_t(n_seqs) * sizeof(int32_t)));
        const size_t ws_bytes = kernels::sample_workspace_bytes(n_seqs, n_vocab);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));

        // Eager run 1 & 2 -> must be bit-identical.
        kernels::sample_tokens(static_cast<const float*>(d_logits.data()), n_seqs, n_vocab,
                               static_cast<const kernels::SamplingParams*>(d_params.data()),
                               static_cast<int32_t*>(d_out_eager.data()), d_ws.data(), ws_bytes, stream.get());
        const auto run1 = download<int32_t>(d_out_eager, size_t(n_seqs), stream);

        kernels::sample_tokens(static_cast<const float*>(d_logits.data()), n_seqs, n_vocab,
                               static_cast<const kernels::SamplingParams*>(d_params.data()),
                               static_cast<int32_t*>(d_out_eager.data()), d_ws.data(), ws_bytes, stream.get());
        const auto run2 = download<int32_t>(d_out_eager, size_t(n_seqs), stream);
        CHECK(run1 == run2);

        // Capture into CUDA graph and replay twice.
        gpu::Graph::begin_capture(stream);
        kernels::sample_tokens(static_cast<const float*>(d_logits.data()), n_seqs, n_vocab,
                               static_cast<const kernels::SamplingParams*>(d_params.data()),
                               static_cast<int32_t*>(d_out_graph.data()), d_ws.data(), ws_bytes, stream.get());
        gpu::Graph graph = must(gpu::Graph::end_capture(stream));

        graph.launch(stream, 1);
        CHECK(download<int32_t>(d_out_graph, size_t(n_seqs), stream) == run1);

        // Update step in device params and replay without re-capture.
        for (auto& p : params)
            p.step = 100;
        gpu::copy_async(d_params.data(), params.data(), params.size() * sizeof(kernels::SamplingParams), stream);
        graph.launch(stream, 2);
        const auto graph_step100 = download<int32_t>(d_out_graph, size_t(n_seqs), stream);

        kernels::sample_tokens(static_cast<const float*>(d_logits.data()), n_seqs, n_vocab,
                               static_cast<const kernels::SamplingParams*>(d_params.data()),
                               static_cast<int32_t*>(d_out_eager.data()), d_ws.data(), ws_bytes, stream.get());
        CHECK(graph_step100 == download<int32_t>(d_out_eager, size_t(n_seqs), stream));
    }

    SUBCASE("a (seed, step) draws the same token in any batch row") {
        // The engine batches whichever sequences are running, so a request's tokens must not depend on its row.
        constexpr int64_t n_seqs = 8;
        constexpr int64_t n_vocab = 1024;
        std::mt19937 rng(4242);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> row(static_cast<size_t>(n_vocab));
        for (float& v : row)
            v = dist(rng);
        std::vector<float> logits;
        for (int64_t s = 0; s < n_seqs; ++s)
            logits.insert(logits.end(), row.begin(), row.end());
        auto d_logits = upload(logits, stream);
        auto d_out = must(gpu::DeviceBuffer::create(0, size_t(n_seqs) * sizeof(int32_t)));
        const size_t ws_bytes = kernels::sample_workspace_bytes(n_seqs, n_vocab);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));

        std::set<int32_t> distinct_steps;
        for (uint64_t step = 0; step < 16; ++step) {
            CAPTURE(step);
            for (const kernels::SamplingParams& base : {kernels::SamplingParams{.temperature = 1.5f},
                                                        kernels::SamplingParams{.temperature = 1.0f, .top_p = 0.9f}}) {
                std::vector<kernels::SamplingParams> params(size_t(n_seqs), base);
                for (auto& p : params) {
                    p.seed = 7;
                    p.step = step;
                }
                auto d_params = upload(params, stream);
                kernels::sample_tokens(static_cast<const float*>(d_logits.data()), n_seqs, n_vocab,
                                       static_cast<const kernels::SamplingParams*>(d_params.data()),
                                       static_cast<int32_t*>(d_out.data()), d_ws.data(), ws_bytes, stream.get());
                const auto out = download<int32_t>(d_out, size_t(n_seqs), stream);
                for (int64_t s = 1; s < n_seqs; ++s)
                    CHECK(out[size_t(s)] == out[0]);
                distinct_steps.insert(out[0]);
            }
        }
        // Different steps still draw different tokens.
        CHECK(distinct_steps.size() > 4);
    }
}

TEST_CASE("speculative_accept: greedy exact acceptance, bonus token, and W=1") {
    auto stream = must(gpu::Stream::create(0));
    constexpr int64_t n_vocab = 16;
    constexpr int64_t n_seqs = 1;

    // Rows are one verify window: row j is the model's distribution at position step+j.
    // argmax of each row is picked so a draft either matches (accepted) or misses (bonus there).
    const auto run = [&](int64_t W, const std::vector<int32_t>& draft_ids, const std::vector<int32_t>& argmax_rows) {
        REQUIRE(argmax_rows.size() == size_t(W));
        std::vector<float> logits;
        for (int64_t j = 0; j < W; ++j) {
            for (int64_t v = 0; v < n_vocab; ++v)
                logits.push_back(v == argmax_rows[size_t(j)] ? 4.0f : 0.0f - 0.1f * float(v));
        }
        auto d_logits = upload(logits, stream);
        auto d_drafts = upload(draft_ids, stream);
        const kernels::SamplingParams p{.temperature = 0.0f};
        auto d_params = upload(std::vector<kernels::SamplingParams>{p}, stream);
        auto d_tokens = must(gpu::DeviceBuffer::create(0, size_t(n_seqs) * size_t(W) * sizeof(int32_t)));
        auto d_nacc = must(gpu::DeviceBuffer::create(0, size_t(n_seqs) * sizeof(int32_t)));
        const size_t ws_bytes = kernels::speculative_accept_workspace_bytes(n_seqs, W, n_vocab);
        auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));
        kernels::speculative_accept(static_cast<const float*>(d_logits.data()), n_seqs, W, n_vocab,
                                    static_cast<const kernels::SamplingParams*>(d_params.data()),
                                    W > 1 ? static_cast<const int32_t*>(d_drafts.data()) : nullptr,
                                    static_cast<int32_t*>(d_tokens.data()),
                                    static_cast<int32_t*>(d_nacc.data()), d_ws.data(), ws_bytes, stream.get());
        const int32_t L = download<int32_t>(d_nacc, 1, stream)[0];
        const auto tokens = download<int32_t>(d_tokens, size_t(W), stream);
        return std::pair{L, tokens};
    };

    SUBCASE("every draft matches: L = W, bonus is the last row's argmax") {
        const auto [L, tok] = run(3, {2, 5}, {2, 5, 7});
        CHECK(L == 3);
        CHECK(tok[0] == 2);
        CHECK(tok[1] == 5);
        CHECK(tok[2] == 7);
    }
    SUBCASE("second draft misses: stop at the miss and take its argmax as the bonus") {
        const auto [L, tok] = run(3, {2, 5}, {2, 9, 7});
        CHECK(L == 2);
        CHECK(tok[0] == 2);
        CHECK(tok[1] == 9);
    }
    SUBCASE("first draft misses: L = 1, only the bonus") {
        const auto [L, tok] = run(3, {3, 5}, {2, 9, 7});
        CHECK(L == 1);
        CHECK(tok[0] == 2);
    }
    SUBCASE("W = 1 has no drafts and commits one token") {
        const auto [L, tok] = run(1, {}, {6});
        CHECK(L == 1);
        CHECK(tok[0] == 6);
    }
}
