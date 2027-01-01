#include "runtime/tuner.h"

#include <cmath>
#include <doctest.h>
#include <optional>

namespace {

// Feeds `n_steps` synthetic decode steps to `tuner` using `latency_ms(arm)`.
void run_share_steps(am::ShareTuner& tuner, int n_steps, auto&& latency_ms) {
    for (int i = 0; i < n_steps; ++i)
        tuner.observe_step(latency_ms(tuner.arm()));
}

} // namespace

TEST_CASE("tuner: derive_initial_params picks plain at high residency and hybrid at low residency") {
    const am::HostProfile host{
        .h2d_gb_s = 13.0,
        .fetch_us = 150.0,
        .cpu_gb_s = 48.0,
        .cpu_us = 42.0,
        .cpu_token_us = 12.0,
        .concurrent_h2d_gb_s = 12.0,
        .concurrent_cpu_gb_s = 44.0,
        .mean_expert_bytes = 2'000'000,
        .physical_cores = 8,
        .cpu_workers = 7,
        .cpu_isa = am::CpuIsa::Avx512,
        .pcie = {.gen = 4, .width = 8},
    };

    // High residency (90%, above the 0.85 knee): plain decode and GPU-only routed prefill.
    const am::TunedParams high = am::derive_initial_params(host, 0.90, 128, 4);
    CHECK(high.cpu_workers == 7);
    CHECK(!high.decode_share.has_value());
    CHECK(!high.routed_share.has_value());
    CHECK(high.stream_cutoff >= 512);
    CHECK(high.stream_cutoff <= 4096);

    // Just below the knee (80%): hybrid is seeded and ShareTuner can still fall back to plain. The old 70%
    // cutoff seeded this plain, which left a non-fitting ~72% config (2x 10 GB) unprobed forever.
    const am::TunedParams knee = am::derive_initial_params(host, 0.80, 128, 4);
    CHECK(knee.decode_share.has_value());
    CHECK(knee.routed_share.has_value());

    // Low residency (25%): hybrid decode and hybrid routed prefill.
    const am::TunedParams low = am::derive_initial_params(host, 0.25, 128, 4);
    CHECK(low.cpu_workers == 7);
    REQUIRE(low.decode_share.has_value());
    CHECK(*low.decode_share >= 0.06f);
    CHECK(*low.decode_share <= 0.50f);
    REQUIRE(low.routed_share.has_value());
    CHECK(*low.routed_share >= 0.15f);
    CHECK(*low.routed_share <= 0.50f);

    // Zero CPU bandwidth: stays plain / GPU-only even at low residency.
    am::HostProfile no_cpu = host;
    no_cpu.cpu_gb_s = 0.0;
    no_cpu.cpu_us = 0.0;
    no_cpu.concurrent_cpu_gb_s = 0.0;
    const am::TunedParams fallback = am::derive_initial_params(no_cpu, 0.25, 128, 4);
    CHECK(!fallback.decode_share.has_value());
    CHECK(!fallback.routed_share.has_value());
}

TEST_CASE("tuner: ShareTuner converges to optimal CPU split share") {
    // True optimum is at share = 0.12 (9.0 ms); plain is 13.5 ms; others are slower.
    auto latency = [](std::optional<float> arm) -> double {
        if (!arm.has_value())
            return 13.5;
        const double d = double(*arm) - 0.12;
        return 9.0 + 40.0 * d * d;
    };

    // Starting from plain: should find 0.12.
    am::ShareTuner from_plain(am::ShareTuner::kPlainIndex);
    run_share_steps(from_plain, 400, latency);
    REQUIRE(from_plain.current().has_value());
    CHECK(*from_plain.current() == doctest::Approx(0.12f));

    // Starting from 0.25: should walk down to 0.12.
    am::ShareTuner from_high(am::ShareTuner::snap(0.25f));
    run_share_steps(from_high, 400, latency);
    REQUIRE(from_high.current().has_value());
    CHECK(*from_high.current() == doctest::Approx(0.12f));
}

TEST_CASE("tuner: ShareTuner converges to plain when GPU-only is fastest") {
    auto latency = [](std::optional<float> arm) -> double {
        if (!arm.has_value())
            return 7.6;
        return 8.4 + 2.0 * double(*arm);
    };

    am::ShareTuner tuner(am::ShareTuner::snap(0.12f));
    run_share_steps(tuner, 300, latency);
    CHECK(!tuner.current().has_value());
}

TEST_CASE("tuner: ShareTuner fast-fails a much slower candidate on block 1") {
    am::ShareTuner tuner(am::ShareTuner::snap(0.12f));
    const std::optional<float> first_cand = [&] {
        // Block 0 is cur (8 steps); block 1 is cand.
        for (int i = 0; i < 8; ++i)
            tuner.observe_step(10.0);
        return tuner.arm();
    }();
    REQUIRE(first_cand.has_value());
    REQUIRE(*first_cand != doctest::Approx(0.12f));

    // Feed 15.0 ms (> 1.2 * 10.0 ms) for the candidate's first block.
    for (int i = 0; i < 8; ++i)
        tuner.observe_step(15.0);

    // Fast-fail should have moved on to the next candidate (block 0 of next candidate is cur = 0.12).
    CHECK(tuner.arm().has_value());
    CHECK(*tuner.arm() == doctest::Approx(0.12f));
    for (int i = 0; i < 8; ++i)
        tuner.observe_step(10.0);
    CHECK(tuner.arm() != first_cand);
}

TEST_CASE("tuner: ShareTuner on_cache_resized re-triggers search after settling") {
    bool low_residency = false;
    auto latency = [&](std::optional<float> arm) -> double {
        if (!low_residency)
            return !arm.has_value() ? 7.5 : 9.0;
        if (!arm.has_value())
            return 14.0;
        const double d = double(*arm) - 0.12;
        return 9.5 + 30.0 * d * d;
    };

    am::ShareTuner tuner(am::ShareTuner::kPlainIndex);
    run_share_steps(tuner, 200, latency);
    CHECK(!tuner.current().has_value());

    // Simulate cache shrink making hybrid faster, then notify tuner.
    low_residency = true;
    tuner.on_cache_resized();
    run_share_steps(tuner, 200, latency);
    REQUIRE(tuner.current().has_value());
    CHECK(*tuner.current() == doctest::Approx(0.12f));
}

TEST_CASE("tuner: CutoffTuner converges to linear crossover and respects warmup and bounds") {
    // Routed: 2.0 + 0.015 * n; Streamed: 12.0 + 0.005 * n -> crossover at n = 1000.
    auto routed_ms = [](int n) { return 2.0 + 0.015 * double(n); };
    auto streamed_ms = [](int n) { return 12.0 + 0.005 * double(n); };

    am::CutoffTuner tuner(512, 256, 4096);

    // First routed observation is cold-cache warmup and must not change cutoff.
    CHECK(!tuner.observe_chunk(256, true, 999.0));
    CHECK(tuner.cutoff() == 512);

    // Feed routed points spanning >= 1.5x width.
    tuner.observe_chunk(256, true, routed_ms(256));
    tuner.observe_chunk(512, true, routed_ms(512));
    // First streamed point uses flat streamed estimate and steps by at most 1.5x (512 -> 768).
    const bool moved1 = tuner.observe_chunk(1024, false, streamed_ms(1024));
    CHECK(moved1);
    CHECK(tuner.cutoff() == 768);

    // Second streamed point gives full 2-point linear fit and converges to the crossover (1000 -> 1024).
    const bool moved2 = tuner.observe_chunk(2048, false, streamed_ms(2048));
    CHECK(moved2);
    CHECK(std::abs(tuner.cutoff() - 1000) <= 64);

    // Subsequent observation at the same lines hits the 5% deadband -> no churn.
    CHECK(!tuner.observe_chunk(512, true, routed_ms(512)));

    // Large streamed chunks (> hi_, e.g. 16384) must be accepted for fitting while cutoff stays clamped to [lo, hi].
    am::CutoffTuner large(2048, 512, 4096);
    large.observe_chunk(4096, false, streamed_ms(4096));
    large.observe_chunk(16384, false, streamed_ms(16384));
    // Below cutoff_/2 is always routed (never probes streamed).
    CHECK(large.use_routed(573));
}

TEST_CASE("tuner: CutoffTuner does not oscillate on repeated same-size prompts and probes large chunks") {
    am::CutoffTuner tuner(4992, 512, 16384);

    // Repeated 512-class prompts (well below cutoff/2) always stay routed with zero streamed probes.
    for (int i = 0; i < 6; ++i) {
        CHECK(tuner.use_routed(573));
        tuner.observe_chunk(573, true, 480.0);
    }

    // 4k-class prompts (in (cutoff/2, cutoff]): probes streamed once, then locks routed once routed wins.
    CHECK(!tuner.use_routed(4158)); // 1st 4k: probes streamed once
    tuner.observe_chunk(4158, false, 1900.0);
    CHECK(tuner.use_routed(4158)); // 2nd 4k: runs routed
    tuner.observe_chunk(4158, true, 1300.0);
    CHECK(tuner.cutoff() >= 4992);
    // A single positive OS jitter spike (2500 ms) must not poison the 4k routed estimate or flip cutoff below 4158.
    tuner.observe_chunk(4156, true, 2500.0);
    CHECK(tuner.cutoff() >= 4992);
    for (int i = 0; i < 4; ++i) {
        CHECK(tuner.use_routed(4158)); // never flips back to streamed
        tuner.observe_chunk(4158, true, 1300.0);
    }

    // 8k-class chunks (within 2x of cutoff_): first runs streamed, second probes routed once; routed wins -> promotes
    // cutoff toward 8k, and then 16k (within 2x of new cutoff) can also probe and promote to 16384.
    CHECK(!tuner.use_routed(8192));
    tuner.observe_chunk(8192, false, 2800.0);
    CHECK(tuner.use_routed(8192));
    CHECK(tuner.observe_chunk(8192, true, 2400.0));
    CHECK(tuner.cutoff() >= 8192);

    CHECK(!tuner.use_routed(16384));
    const bool promoted_s = tuner.observe_chunk(16384, false, 4800.0);
    CHECK(tuner.use_routed(16384));
    const bool promoted_r = tuner.observe_chunk(16384, true, 4400.0);
    CHECK((promoted_s || promoted_r));
    CHECK(tuner.cutoff() == 16384);
    for (int i = 0; i < 4; ++i)
        CHECK(tuner.use_routed(16384));

    // Conversely, when streamed beats routed near cutoff on a low-residency machine, large chunks (> 2x cutoff)
    // never probe routed and tiny tail chunks (< lo_/2) never churn cutoff_.
    am::CutoffTuner low_res(4864, 512, 16384);
    low_res.observe_chunk(573, true, 500.0); // cold warmup
    low_res.observe_chunk(573, true, 300.0);
    low_res.observe_chunk(4158, false, 1500.0);
    low_res.observe_chunk(4158, true, 1300.0);
    CHECK(!low_res.use_routed(32768)); // > 2 * cutoff_ and > hi_: never probes routed
    low_res.observe_chunk(32768, false, 6500.0);
    CHECK(!low_res.use_routed(32768)); // stays streamed without probing routed
    const int before_tails = low_res.cutoff();
    // Repeated tiny tail chunks (< lo_/2 = 256) must be ignored completely (zero churn, no window eviction).
    for (int i = 0; i < 8; ++i) {
        CHECK(!low_res.observe_chunk(49, true, 100.0));
        CHECK(!low_res.observe_chunk(62, true, 200.0));
    }
    CHECK(low_res.cutoff() == before_tails);
    // Cold first streamed chunk (e.g. first large prompt on startup) must be discarded so it cannot poison cutoff_.
    am::CutoffTuner cold_stream(4864, 512, 16384);
    CHECK(!cold_stream.observe_chunk(8192, false, 11000.0)); // cold first-touch startup -> discarded
    CHECK(!cold_stream.use_routed(8192));                    // still runs streamed to record a warm baseline
    cold_stream.observe_chunk(8192, false, 2400.0);
    CHECK(cold_stream.use_routed(8192));                     // probes routed once (within 2x of cutoff)
    cold_stream.observe_chunk(8192, true, 3400.0);           // routed probe recorded on the first try (not discarded)
    CHECK(!cold_stream.use_routed(8192));                    // warm streamed (2.4s) beats routed (3.4s) -> stays streamed
    CHECK(cold_stream.cutoff() < 8192);
}

TEST_CASE("tuner: derive_routed_share scales with tokens per expert and disables CPU offload when saturated") {
    const am::HostProfile host{
        .h2d_gb_s = 13.4,
        .fetch_us = 193.0,
        .cpu_gb_s = 36.0,
        .cpu_us = 70.0,
        .cpu_token_us = 7.5,
        .concurrent_h2d_gb_s = 13.2,
        .concurrent_cpu_gb_s = 35.0,
        .mean_expert_bytes = 2'580'480,
        .physical_cores = 8,
        .cpu_workers = 7,
        .cpu_isa = am::CpuIsa::Avx512,
        .pcie = {.gen = 4, .width = 8},
    };

    // 59% residency, Qwen4-35B-A3B shape (256 experts, top 8, n_embd=2048):
    // As n_tokens grows, expected tokens/expert m grows, so cpu_us(m) rises and GPU fetch share rises monotonically
    // until CPU offload is disabled (balanced >= 0.85 or activation PCIe traffic exceeds weight savings).
    const auto s64 = am::derive_routed_share(host, 0.59, 64, 256, 8, 2048);
    const auto s512 = am::derive_routed_share(host, 0.59, 573, 256, 8, 2048);
    const auto s1k = am::derive_routed_share(host, 0.59, 1024, 256, 8, 2048);
    const auto s4k = am::derive_routed_share(host, 0.59, 4158, 256, 8, 2048);
    const auto s16k = am::derive_routed_share(host, 0.59, 16384, 256, 8, 2048);
    REQUIRE(s64.has_value());
    REQUIRE(s512.has_value());
    REQUIRE(s1k.has_value());
    CHECK(*s64 < *s512);
    CHECK(*s512 < *s1k);
    CHECK(*s64 >= 0.15f);
    CHECK(*s1k <= 0.85f);
    CHECK(!s4k.has_value());
    CHECK(!s16k.has_value());

    // Legacy synthetic profile with cpu_token_us == 0 reduces to m=1 cost and still applies the activation guard.
    am::HostProfile no_slope = host;
    no_slope.cpu_token_us = 0.0;
    const auto ns512 = am::derive_routed_share(no_slope, 0.59, 573, 256, 8, 2048);
    const auto ns4k = am::derive_routed_share(no_slope, 0.59, 4158, 256, 8, 2048);
    const auto ns16k = am::derive_routed_share(no_slope, 0.59, 16384, 256, 8, 2048);
    REQUIRE(ns512.has_value());
    REQUIRE(ns4k.has_value());
    CHECK(*ns4k == doctest::Approx(*ns512));
    CHECK(!ns16k.has_value());
}

TEST_CASE("tuner: cpu_us(m) cost model adapts routed_share and stream_cutoff across hardware profiles") {
    // Fast PCIe 4.0 x8 + desktop CPU (high cpu_token_us): small stream_cutoff, GPU-only at 4096 tokens.
    const am::HostProfile fast_pcie_desktop{
        .h2d_gb_s = 13.0,
        .fetch_us = 115.0,
        .cpu_gb_s = 30.0,
        .cpu_us = 55.0,
        .cpu_token_us = 21.3,
        .concurrent_h2d_gb_s = 12.5,
        .concurrent_cpu_gb_s = 28.0,
        .mean_expert_bytes = 1'500'000,
        .physical_cores = 8,
        .cpu_workers = 7,
        .cpu_isa = am::CpuIsa::Avx512,
        .pcie = {.gen = 4, .width = 8},
    };
    const am::TunedParams desk_init = am::derive_initial_params(fast_pcie_desktop, 0.30, 256, 8);
    CHECK(desk_init.stream_cutoff >= 512);
    CHECK(desk_init.stream_cutoff <= 1024);
    const auto desk_512 = am::derive_routed_share(fast_pcie_desktop, 0.30, 512, 256, 8, 2048);
    const auto desk_4k = am::derive_routed_share(fast_pcie_desktop, 0.30, 4096, 256, 8, 2048);
    REQUIRE(desk_512.has_value());
    CHECK(*desk_512 > 0.65f);
    CHECK(*desk_512 < 0.85f);
    CHECK(!desk_4k.has_value()); // m ~= 128 -> cpu_us_m ~= 2760 us >> fetch_us 115 us -> GPU-only

    // Slow PCIe 3.0 x4 + fast server CPU (low cpu_token_us): high stream_cutoff, meaningful CPU offload at 4096.
    const am::HostProfile slow_pcie_server{
        .h2d_gb_s = 2.5,
        .fetch_us = 800.0,
        .cpu_gb_s = 120.0,
        .cpu_us = 40.0,
        .cpu_token_us = 4.0,
        .concurrent_h2d_gb_s = 2.4,
        .concurrent_cpu_gb_s = 115.0,
        .mean_expert_bytes = 2'000'000,
        .physical_cores = 32,
        .cpu_workers = 31,
        .cpu_isa = am::CpuIsa::Avx512,
        .pcie = {.gen = 3, .width = 4},
    };
    const am::TunedParams srv_init = am::derive_initial_params(slow_pcie_server, 0.30, 256, 8);
    CHECK(srv_init.stream_cutoff > desk_init.stream_cutoff);
    CHECK(srv_init.stream_cutoff >= 4096);
    const auto srv_4k = am::derive_routed_share(slow_pcie_server, 0.30, 4096, 256, 8, 2048);
    REQUIRE(srv_4k.has_value());
    CHECK(*srv_4k < 0.55f); // CPU takes > 45% of misses even at 4096 tokens

    // Pure balanced >= 0.85 cutoff without activation-bandwidth check (n_embd = 0):
    // cpu_us_m = 55 + (m - 1) * 21.3 >= (0.85 / 0.15) * 115 = 651.7 us -> m >= 29.0 -> n_tokens >= 928.
    CHECK(am::derive_routed_share(fast_pcie_desktop, 0.30, 512, 256, 8, 0).has_value());
    CHECK(!am::derive_routed_share(fast_pcie_desktop, 0.30, 1024, 256, 8, 0).has_value());
}

TEST_CASE("tuner: ShareTuner RECHECK backoff doubles up to 8x when settled") {
    // Plain is always fastest (7.0 ms vs 10.0 ms for any split), so search settles quickly.
    auto latency = [](std::optional<float> arm) -> double { return !arm.has_value() ? 7.0 : 10.0; };
    am::ShareTuner tuner(am::ShareTuner::kPlainIndex);

    // Exhaust initial 3 candidates (0.25, 0.12, 0.50); fast-fail triggers on block 1 (10.0 > 1.2 * 7.0), 16 steps each.
    run_share_steps(tuner, 48, latency);
    CHECK(!tuner.current().has_value());

    // Measure idle steps until each recheck triggers (arm() switches away from plain during probe block 1).
    auto steps_until_recheck = [&]() -> int {
        int idle = 0;
        // Wait until a probe arm (!= plain) appears.
        while (idle < 20000) {
            if (tuner.arm().has_value())
                break;
            tuner.observe_step(7.0);
            ++idle;
        }
        // Finish the 3 fast-fail candidates (minus the 8 cur steps already observed before arm() switched).
        // Run until we've stepped past all 3 candidates (3 * 16 - 8 = 40 steps).
        run_share_steps(tuner, 40, latency);
        return idle;
    };

    // Wait intervals double: 1024, 2048, 4096, 8192, then cap at 8 * 1024 = 8192.
    const int w1 = steps_until_recheck();
    const int w2 = steps_until_recheck();
    const int w3 = steps_until_recheck();
    const int w4 = steps_until_recheck();
    const int w5 = steps_until_recheck();
    CHECK(w1 == am::ShareTuner::kRecheckSteps + am::ShareTuner::kBlockSteps);
    CHECK(w2 == 2 * am::ShareTuner::kRecheckSteps + am::ShareTuner::kBlockSteps);
    CHECK(w3 == 4 * am::ShareTuner::kRecheckSteps + am::ShareTuner::kBlockSteps);
    CHECK(w4 == 8 * am::ShareTuner::kRecheckSteps + am::ShareTuner::kBlockSteps);
    CHECK(w5 == 8 * am::ShareTuner::kRecheckSteps + am::ShareTuner::kBlockSteps);
}

TEST_CASE("tuner: ShareTuner reaches 0.06 floor and resists marginal flip to plain") {
    // 0.06 is fastest (7.4 ms), plain is slightly faster only by 0.5% noise (7.37 ms, within 2% margin) -> stays at 0.06.
    auto latency = [](std::optional<float> arm) -> double {
        if (!arm.has_value())
            return 7.37;
        return 7.4 + 10.0 * std::abs(double(*arm) - 0.06);
    };
    am::ShareTuner tuner(am::ShareTuner::snap(0.12f));
    run_share_steps(tuner, 400, latency);
    REQUIRE(tuner.current().has_value());
    CHECK(*tuner.current() == doctest::Approx(0.06f));
}

TEST_CASE("tuner: partition_cpu_lanes weights physical cores by miss-fetch demand") {
    am::CpuInfo smt8;
    smt8.logical_cpus = 16;
    smt8.physical_core_cpus = {0, 1, 2, 3, 4, 5, 6, 7};

    // Single eligible rank in TP=2 (other rank VRAM-resident, weight 0): gets all phys - 1 cores.
    {
        const double w[2] = {0.0, 10.0};
        const auto lanes = am::partition_cpu_lanes(smt8, w);
        REQUIRE(lanes.size() == 2);
        CHECK(lanes[0].empty());
        CHECK(lanes[1] == std::vector<int>{1, 2, 3, 4, 5, 6, 7});
    }
    // Equal weights on 8-core SMT: 4+4 symmetric split with core 0 as last helper slot.
    {
        const double w[2] = {1.0, 1.0};
        const auto lanes = am::partition_cpu_lanes(smt8, w);
        REQUIRE(lanes.size() == 2);
        CHECK(lanes[0] == std::vector<int>{1, 2, 3, 4});
        CHECK(lanes[1] == std::vector<int>{5, 6, 7, 0});
    }
    // 3:1 weights (e.g. 40% vs 80% residency on equal links): 6+2 split.
    {
        const double w[2] = {0.6, 0.2};
        const auto lanes = am::partition_cpu_lanes(smt8, w);
        REQUIRE(lanes.size() == 2);
        CHECK(lanes[0].size() == 6);
        CHECK(lanes[1].size() == 2);
    }
    // Extreme 100:1 weights (e.g. PCIe 3.0 x4 vs PCIe 4.0 x16): heavier rank gets 7, lighter still gets at least 1.
    {
        const double w[2] = {100.0, 1.0};
        const auto lanes = am::partition_cpu_lanes(smt8, w);
        REQUIRE(lanes.size() == 2);
        CHECK(lanes[0].size() == 7);
        CHECK(lanes[1].size() == 1);
    }
    // Non-SMT 8-core keeps core 0 free for engine thread (7 worker cores total).
    {
        am::CpuInfo nosmt8 = smt8;
        nosmt8.logical_cpus = 8;
        const double w[2] = {1.0, 1.0};
        const auto lanes = am::partition_cpu_lanes(nosmt8, w);
        CHECK(lanes[0].size() + lanes[1].size() == 7);
    }
}
