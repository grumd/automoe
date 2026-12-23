#include "doctest.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kld_score.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {

bool all_finite(const float* l, int n) {
    for (int j = 0; j < n; ++j)
        if (!std::isfinite(l[j]))
            return false;
    return true;
}

// Exact reference math copied from automoe_kld.cpp.
am::kld::TokenScore cpu_score_one(const float* l, int n_vocab, int k, const uint8_t* rec) {
    int32_t next = 0;
    std::memcpy(&next, rec, 4);
    const auto* ids = reinterpret_cast<const int32_t*>(rec + 4);
    const auto* lp = reinterpret_cast<const float*>(rec + 4 + 4 * size_t(k));
    if (!all_finite(l, n_vocab))
        return {.bad_logits = 1};

    float mx = l[0];
    int32_t top = 0;
    for (int j = 1; j < n_vocab; ++j) {
        if (l[j] > mx) {
            mx = l[j];
            top = j;
        }
    }
    std::vector<uint8_t> mk(size_t(n_vocab), 0);
    for (int i = 0; i < k; ++i)
        mk[size_t(ids[i])] = 1;
    double sum = 0.0, q_rest = 0.0;
    for (int j = 0; j < n_vocab; ++j) {
        const double e = std::exp(double(l[j] - mx));
        sum += e;
        q_rest += mk[size_t(j)] ? 0.0 : e;
    }
    const double lse = double(mx) + std::log(sum);
    q_rest = std::max(q_rest / sum, std::numeric_limits<double>::min());
    const double p_rest = std::exp(double(lp[k]));
    double kld = 0.0;
    for (int i = 0; i < k; ++i) {
        const double logp = double(lp[i]);
        const double logq = double(l[ids[i]]) - lse;
        kld += std::exp(logp) * (logp - logq);
    }
    if (p_rest > 0.0)
        kld += p_rest * (std::log(p_rest) - std::log(q_rest));
    return {
        .kld = kld,
        .nll = lse - double(l[next]),
        .same_top = uint8_t(top == ids[0] ? 1 : 0),
        .bad_logits = 0,
    };
}

std::vector<uint8_t> make_record(const std::vector<float>& ref_logits, int k, int32_t next, bool zero_rest = false) {
    const int n_vocab = int(ref_logits.size());
    float mx = ref_logits[0];
    for (int j = 1; j < n_vocab; ++j)
        mx = std::max(mx, ref_logits[j]);
    double sum = 0.0;
    for (int j = 0; j < n_vocab; ++j)
        sum += std::exp(double(ref_logits[j] - mx));
    std::vector<int32_t> ix(static_cast<size_t>(n_vocab));
    std::iota(ix.begin(), ix.end(), 0);
    const auto before = [&](int32_t a, int32_t b) {
        return ref_logits[size_t(a)] > ref_logits[size_t(b)] || (ref_logits[size_t(a)] == ref_logits[size_t(b)] && a < b);
    };
    if (k < n_vocab)
        std::nth_element(ix.begin(), ix.begin() + k, ix.end(), before);
    std::sort(ix.begin(), ix.begin() + k, before);
    double rest = 0.0;
    for (int j = k; j < n_vocab; ++j)
        rest += std::exp(double(ref_logits[size_t(ix[size_t(j)])] - mx));
    const double lse = double(mx) + std::log(sum);

    const size_t rec_bytes = 8 + 8 * size_t(k);
    std::vector<uint8_t> rec(rec_bytes, 0);
    std::memcpy(rec.data(), &next, 4);
    std::memcpy(rec.data() + 4, ix.data(), 4 * size_t(k));
    auto* lp = reinterpret_cast<float*>(rec.data() + 4 + 4 * size_t(k));
    for (int j = 0; j < k; ++j)
        lp[j] = float(double(ref_logits[size_t(ix[size_t(j)])]) - lse);
    lp[k] = (zero_rest || rest <= 0.0) ? -std::numeric_limits<float>::infinity() : float(std::log(rest / sum));
    return rec;
}

void check_batch(int n_vocab, int k, const std::vector<std::vector<float>>& logits_rows,
                 const std::vector<std::vector<uint8_t>>& recs_rows, double tol = 1e-10) {
    const int n_score = int(logits_rows.size());
    REQUIRE(n_score == int(recs_rows.size()));
    const size_t rec_bytes = 8 + 8 * size_t(k);

    std::vector<float> flat_logits(size_t(n_score) * size_t(n_vocab));
    std::vector<uint8_t> flat_recs(size_t(n_score) * rec_bytes);
    for (int i = 0; i < n_score; ++i) {
        std::memcpy(flat_logits.data() + size_t(i) * size_t(n_vocab), logits_rows[size_t(i)].data(),
                    size_t(n_vocab) * sizeof(float));
        std::memcpy(flat_recs.data() + size_t(i) * rec_bytes, recs_rows[size_t(i)].data(), rec_bytes);
    }

    const int device = 0;
    am::gpu::set_device(device);
    auto stream_r = am::gpu::Stream::create(device);
    REQUIRE(stream_r.ok());
    const am::gpu::Stream& stream = stream_r.value();
    auto d_buf_r = am::gpu::DeviceBuffer::create(device, flat_logits.size() * sizeof(float));
    REQUIRE(d_buf_r.ok());
    am::gpu::copy_async(d_buf_r.value().data(), flat_logits.data(), flat_logits.size() * sizeof(float), stream);

    auto scorer_r = am::kld::GpuKldScorer::create(device, n_score, n_vocab, k);
    REQUIRE(scorer_r.ok());
    std::vector<am::kld::TokenScore> got;
    auto st = scorer_r.value().score(static_cast<const float*>(d_buf_r.value().data()), n_score, flat_recs.data(), got,
                                     stream.get());
    REQUIRE(st.ok());
    REQUIRE(got.size() == size_t(n_score));

    for (int i = 0; i < n_score; ++i) {
        const am::kld::TokenScore exp = cpu_score_one(logits_rows[size_t(i)].data(), n_vocab, k,
                                                      recs_rows[size_t(i)].data());
        INFO("row=" << i << " n_vocab=" << n_vocab << " k=" << k);
        CHECK(got[size_t(i)].bad_logits == exp.bad_logits);
        if (!exp.bad_logits) {
            CHECK(got[size_t(i)].same_top == exp.same_top);
            CHECK(got[size_t(i)].kld == doctest::Approx(exp.kld).epsilon(tol));
            CHECK(got[size_t(i)].nll == doctest::Approx(exp.nll).epsilon(tol));
        }
    }
}

} // namespace

TEST_CASE("kld_score small vocab, uniform, ties, p_rest==0, non-finite") {
    const int n_vocab = 128;
    const int k = 16;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    std::vector<float> rand_a(static_cast<size_t>(n_vocab)), rand_b(static_cast<size_t>(n_vocab));
    for (int j = 0; j < n_vocab; ++j) {
        rand_a[size_t(j)] = dist(rng);
        rand_b[size_t(j)] = rand_a[size_t(j)] + 0.1f * dist(rng);
    }

    // Uniform logits
    std::vector<float> unif(size_t(n_vocab), 1.5f);

    // Exact tie: tokens 7 and 42 share the max logit; lower id (7) must win.
    std::vector<float> tie(size_t(n_vocab), 0.0f);
    tie[7] = 10.0f;
    tie[42] = 10.0f;

    // Non-finite logits: NaN and +inf
    std::vector<float> nan_row = rand_a;
    nan_row[13] = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> inf_row = rand_a;
    inf_row[99] = std::numeric_limits<float>::infinity();

    std::vector<std::vector<float>> logits = {rand_b, unif, tie, rand_b, nan_row, inf_row};
    std::vector<std::vector<uint8_t>> recs = {
        make_record(rand_a, k, 5),
        make_record(unif, k, 0),
        make_record(tie, k, 42),
        make_record(rand_a, k, 5, /*zero_rest=*/true),
        make_record(rand_a, k, 5),
        make_record(rand_a, k, 5),
    };
    check_batch(n_vocab, k, logits, recs);
}

TEST_CASE("kld_score large vocab 262144 k=512 and k=2048 including peaked distributions") {
    const int n_vocab = 262144;
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 2.5f);

    std::vector<float> base(static_cast<size_t>(n_vocab));
    std::vector<float> shifted(static_cast<size_t>(n_vocab));
    for (int j = 0; j < n_vocab; ++j) {
        base[size_t(j)] = dist(rng);
        shifted[size_t(j)] = base[size_t(j)] + 0.05f * dist(rng);
    }

    // Sharply peaked distribution: q_rest is tiny (~1e-12).
    std::vector<float> peaked_ref(size_t(n_vocab), -20.0f);
    std::vector<float> peaked_cur(size_t(n_vocab), -20.0f);
    for (int j = 0; j < 10; ++j) {
        peaked_ref[size_t(j * 1000)] = 15.0f - float(j) * 0.5f;
        peaked_cur[size_t(j * 1000)] = 15.0f - float(j) * 0.5f + (j == 0 ? 0.02f : -0.03f);
    }

    for (int k : {512, 2048}) {
        std::vector<std::vector<float>> logits = {shifted, peaked_cur};
        std::vector<std::vector<uint8_t>> recs = {
            make_record(base, k, 1234),
            make_record(peaked_ref, k, 0),
        };
        check_batch(n_vocab, k, logits, recs, /*tol=*/1e-10);
    }
}
