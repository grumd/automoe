#pragma once

// Startup HostProfile probe and online A/B tuners (ARCHITECTURE.md section 6).
// Algorithms derived from Lowtide (commit 8e714fc, engine/autotune.py, Apache-2.0).

#include "base/cpu.h"
#include "base/result.h"
#include "gpu/device.h"
#include "runtime/cpu_moe.h"
#include "runtime/moe.h"

#include <array>
#include <cstddef>
#include <deque>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace am {

// Measured per-GPU H2D transfer speed from the startup PCIe probe.
struct H2dProbe {
    double h2d_gb_s = 0.0;
    double fetch_us = 0.0; // mean-size expert H2D time
    size_t mean_expert_bytes = 0;
    gpu::PcieLink pcie;
};

// Measured hardware speeds from the startup probe (seeds tuners; nothing is persisted).
struct HostProfile {
    double h2d_gb_s = 0.0;
    double fetch_us = 0.0; // mean-size expert H2D time
    double cpu_gb_s = 0.0;
    double cpu_us = 0.0;         // 1 token, 1 expert on CPU
    double cpu_service_us = 0.0; // spin-pool compute_layer time for that expert (excludes dispatch/sync)
    double cpu_token_us = 0.0; // marginal us per additional token of that expert
    double concurrent_h2d_gb_s = 0.0;
    double concurrent_cpu_gb_s = 0.0;
    size_t mean_expert_bytes = 0;
    int physical_cores = 0;
    int cpu_workers = 0;
    CpuIsa cpu_isa = CpuIsa::Scalar;
    gpu::PcieLink pcie;
};

// Measures per-GPU H2D bandwidth (until PCIe link wakes and settles, min_h2d_s..max_h2d_s).
Result<H2dProbe> probe_h2d(const ExpertStore& store, int device, double min_h2d_s = 0.4, double max_h2d_s = 1.0);

// Partitions physical CPU core indices across ranks proportionally to `weights` (typically uncached_bytes / h2d_gb_s).
// Ranks with weight <= 0 receive no lanes; each eligible rank gets at least 1 core when physical cores allow.
std::vector<std::vector<int>> partition_cpu_lanes(const CpuInfo& cpu, std::span<const double> weights);

// Measures H2D (reusing `premeasured_h2d` when supplied), CPU expert rate (at 1 and 32 tokens over fresh experts),
// and concurrent CPU + H2D rate. Runs right after dense upload + expert pinning.
Result<HostProfile> probe_host(const ExpertStore& store, CpuMoePool& cpu_pool, int device, const CpuInfo& cpu,
                               double min_h2d_s = 0.4, double max_h2d_s = 1.0,
                               const H2dProbe* premeasured_h2d = nullptr);

// Decisions derived from HostProfile and refined online (ARCHITECTURE.md section 6).
struct TunedParams {
    int cpu_workers = 0;
    std::optional<float> decode_share; // nullopt = plain GPU-only arm; else [0, 1] CPU-split fetch share
    std::optional<float> routed_share; // nullopt = GPU-only routed prefill; else [0, 1] hybrid routed fetch share
    int stream_cutoff = MoeExecutor::kDefaultStreamCutoff;
};

// Derives initial TunedParams from HostProfile and current expert cache residency (cache_bytes / store_bytes).
TunedParams derive_initial_params(const HostProfile& profile, double cache_residency, int n_expert, int top_k);

// Derives the routed-prefill GPU fetch share for a chunk of `n_tokens` tokens (nullopt = GPU-only, skip CPU offload).
// Disables hybrid CPU offload when the activation PCIe round-trip (x D2H + cpu_out H2D) would exceed the expert weight
// H2D bytes saved by offloading misses to CPU.
std::optional<float> derive_routed_share(const HostProfile& profile, double cache_residency, int n_tokens,
                                         int n_expert, int top_k, int n_embd);

// Online A/B hill-climber for decode fetch share over {0.06, 0.12, 0.25, 0.50, plain} (Lowtide ShareTuner).
// Compares current arm against neighbours and plain in interleaved ABBA blocks of 8 steps (median per block),
// fast-failing any candidate > 1.2x slower on its first block, and re-checks after 1024 steps (backing off to 8x).
class ShareTuner {
public:
    static constexpr std::array<float, 5> kLadder = {0.06f, 0.12f, 0.25f, 0.50f, 1.0f}; // 1.0f = plain arm
    static constexpr int kPlainIndex = int(kLadder.size()) - 1;
    static constexpr int kBlockSteps = 8;
    static constexpr int kRecheckSteps = 1024;
    static constexpr double kRejectRatio = 1.2;
    // Plain (GPU-only) must beat CPU-split by >= 2% to switch off hybrid decode, preventing noise oscillation when
    // CPU compute is faster than PCIe fetch.
    static constexpr double kPlainWinMargin = 0.98;

    // Nearest ladder index on a log scale (nullopt -> kPlainIndex).
    static int snap(std::optional<float> share);

    explicit ShareTuner(int start_index);

    // Arm to run on the next decode step (nullopt = plain GPU-only arm).
    std::optional<float> arm() const;
    // Current settled/best arm (nullopt = plain GPU-only arm).
    std::optional<float> current() const;
    int current_index() const { return cur_; }

    // Records one whole-step decode duration (ms). Returns true when the current setting changed.
    bool observe_step(double ms);
    // Triggers a fresh neighbour search after a significant elastic cache resize.
    void on_cache_resized();

private:
    static constexpr std::array<int, 8> kPattern = {0, 1, 1, 0, 1, 0, 0, 1};

    void start_search(int step_dir = 0);
    void next_candidate();
    bool block_done(double median_ms);

    int cur_ = kPlainIndex;
    int cand_ = -1; // -1 when settled
    std::vector<int> tries_;
    std::vector<double> cur_blocks_;
    std::vector<double> cand_blocks_;
    std::vector<double> step_buf_;
    int idle_steps_ = 0;
    int wait_steps_ = kRecheckSteps;
};

// Online linear-crossover tuner for routed vs streamed prefill cutoff (Lowtide CutoffTuner).
class CutoffTuner {
public:
    static constexpr double kMaxStep = 1.5;
    static constexpr size_t kWindow = 6;

    CutoffTuner(int initial_cutoff, int lo, int hi);

    // Recommends whether a prefill chunk of `tokens` should take the routed path (true) or streamed path (false).
    bool use_routed(int tokens);
    // Records a completed prefill chunk's wall time (ms); returns true if cutoff() changed.
    bool observe_chunk(int tokens, bool routed, double ms);

    int cutoff() const { return cutoff_; }

private:
    struct Point {
        int tokens = 0;
        double ms = 0.0;
        std::deque<double> samples;
    };
    struct Line {
        double intercept = 0.0;
        double slope = 0.0;
    };

    std::vector<Point> recent_points(bool routed) const;
    std::optional<Line> fit_line(bool routed) const;
    bool has_point_near(bool routed, int tokens) const;
    const Point* nearest_point(bool routed, int tokens) const;

    int cutoff_ = 512;
    int lo_ = 512;
    int hi_ = 4096;
    std::deque<Point> routed_pts_;
    std::deque<Point> streamed_pts_;
    bool warm_ = false;
};

} // namespace am
