#pragma once

// The model-level parity metrics against llama.cpp references: relative RMS and max-abs error, top-1 agreement,
// KL divergence of the full softmax, and the router's top-k sets with near-tie accounting.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <doctest.h>
#include <set>
#include <vector>

namespace am::test {

struct Metrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

inline Metrics compare_f32(const float* got, const float* ref, size_t n) {
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(got[i]) - double(ref[i]);
        sum_diff2 += d * d;
        sum_ref2 += double(ref[i]) * double(ref[i]);
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double denom = std::sqrt(sum_ref2);
    return {denom > 0.0 ? std::sqrt(sum_diff2) / denom : std::sqrt(sum_diff2), max_abs};
}

inline Metrics compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    REQUIRE(got.size() == ref.size());
    return compare_f32(got.data(), ref.data(), got.size());
}

inline int argmax_row(const float* row, int64_t n) {
    int best = 0;
    float best_v = row[0];
    for (int64_t i = 1; i < n; ++i) {
        if (row[i] > best_v) {
            best_v = row[i];
            best = int(i);
        }
    }
    return best;
}

inline int top1_matches(const std::vector<float>& a, const std::vector<float>& b, int64_t T, int64_t n_vocab) {
    REQUIRE(a.size() == size_t(T * n_vocab));
    REQUIRE(b.size() == size_t(T * n_vocab));
    int match = 0;
    for (int64_t t = 0; t < T; ++t) {
        if (argmax_row(a.data() + t * n_vocab, n_vocab) == argmax_row(b.data() + t * n_vocab, n_vocab))
            ++match;
    }
    return match;
}

struct KldStats {
    double mean = 0.0;
    double median = 0.0;
    double max = 0.0;
};

// KL(ref || got) per position over full softmax.
inline KldStats compute_kld(const std::vector<float>& got, const std::vector<float>& ref, int64_t T, int64_t n_vocab) {
    REQUIRE(got.size() == size_t(T * n_vocab));
    REQUIRE(ref.size() == size_t(T * n_vocab));
    std::vector<double> per_tok(static_cast<size_t>(T), 0.0);
    for (int64_t t = 0; t < T; ++t) {
        const float* g = got.data() + t * n_vocab;
        const float* r = ref.data() + t * n_vocab;
        double mg = g[0], mr = r[0];
        for (int64_t i = 1; i < n_vocab; ++i) {
            mg = std::max(mg, double(g[i]));
            mr = std::max(mr, double(r[i]));
        }
        double zg = 0.0, zr = 0.0;
        for (int64_t i = 0; i < n_vocab; ++i) {
            zg += std::exp(double(g[i]) - mg);
            zr += std::exp(double(r[i]) - mr);
        }
        const double lzg = mg + std::log(zg);
        const double lzr = mr + std::log(zr);
        double kl = 0.0;
        for (int64_t i = 0; i < n_vocab; ++i) {
            const double log_pr = double(r[i]) - lzr;
            const double pr = std::exp(log_pr);
            const double log_pg = double(g[i]) - lzg;
            if (pr > 0.0)
                kl += pr * (log_pr - log_pg);
        }
        per_tok[size_t(t)] = std::max(0.0, kl);
    }
    double sum = 0.0, mx = 0.0;
    for (double v : per_tok) {
        sum += v;
        mx = std::max(mx, v);
    }
    std::sort(per_tok.begin(), per_tok.end());
    const double med =
        (T % 2 == 1) ? per_tok[size_t(T / 2)] : 0.5 * (per_tok[size_t(T / 2 - 1)] + per_tok[size_t(T / 2)]);
    return {sum / double(T), med, mx};
}

struct RouterCompare {
    int exact_tokens = 0;
    int near_tie_tokens = 0;
    int non_tie_mismatches = 0;
};

inline RouterCompare compare_router(const std::vector<int32_t>& got_ids, const std::vector<int32_t>& ref_ids,
                                    const std::vector<float>& ref_logits, int64_t T, int n_expert, int top_k) {
    RouterCompare rc;
    for (int64_t t = 0; t < T; ++t) {
        std::set<int32_t> got_set(got_ids.begin() + std::ptrdiff_t(t * top_k),
                                  got_ids.begin() + std::ptrdiff_t((t + 1) * top_k));
        std::set<int32_t> ref_set(ref_ids.begin() + std::ptrdiff_t(t * top_k),
                                  ref_ids.begin() + std::ptrdiff_t((t + 1) * top_k));
        if (got_set == ref_set) {
            ++rc.exact_tokens;
            continue;
        }
        // Check logit gap at the top-k boundary in reference logits.
        float min_ref = 1e30f;
        float max_got_only = -1e30f;
        for (int32_t e : ref_set)
            min_ref = std::min(min_ref, ref_logits[size_t(t * n_expert + e)]);
        for (int32_t e : got_set)
            if (!ref_set.count(e))
                max_got_only = std::max(max_got_only, ref_logits[size_t(t * n_expert + e)]);
        if (std::abs(min_ref - max_got_only) < 1e-2f)
            ++rc.near_tie_tokens;
        else
            ++rc.non_tie_mismatches;
    }
    return rc;
}

} // namespace am::test
