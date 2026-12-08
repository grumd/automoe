// The shape gate: times one dense mmvq launch per shape at the reference model's per-rank shapes and token
// counts, for the plan the shape takes and for alternative warps/rows-per-block plans, then checks which of them are
// bit-identical. The routed single-token expert shapes get the same treatment (they take the dense kernel with ids).
// Not registered with ctest: run it under flock /tmp/automoe-gpu.lock.
//
// Usage: gemv_shape_gate [--tokens N] [--mtp] [--routed] [--shape NAME] [--check]
//   default   per shape: the shape's plan against every candidate plan, us per call and GB/s
//   --routed  the expert shapes at one token, top-8 routes of distinct matrices, per launch
//   --check   per shape/token count, each plan's output against the default plan's (bits and rel-RMS)
//   --mtp     also time the MTP block's dense matrices
//   --shape   only that shape
//
// Build against a tree without the plan API (the base of an A/B) by leaving AM_MMVQ_GATE_PLANS undefined:
// then only each shape's own plan is timed, which is what an older tree has.
//
// Every dense call reads a different matrix copy (the model has one per layer), so a group moves the model's full byte
// count for that shape and is larger than L2; routed calls walk distinct banks for the same reason. Groups are timed
// as a CUDA graph, median of kReps launches, the better of two passes (the first group of a shape pays for cold
// caches).

#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/quant/common.cuh"
#include "kernels/quant/mmvq.cuh"
#include "kernels/quant/quantize.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace am;
using namespace am::kernels;

namespace {

constexpr int kReps = 50;
constexpr double kWarmSeconds = 0.05;

template <typename T>
T must(Result<T> r, const char* what) {
    if (!r) {
        std::fprintf(stderr, "error: %s: %s\n", what, r.error().message.c_str());
        std::exit(1);
    }
    return std::move(r).value();
}

template <typename T>
T* as(void* p) {
    return static_cast<T*>(p);
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// One shape's calls per token per rank; every call reads its own matrix (one per layer).
struct Shape {
    const char* name;
    QuantType type;
    int n_in, n_out, calls;
};

// The reference model at TP=2, one rank: 40 trunk layers (30 GDN, 10 QSA), the shared expert per layer and the LM
// head. HC matrices are replicated and read twice per layer (attention and FFN).
const Shape kShapes[] = {
    {"hc up", QuantType::Q8_0, 256, 8192, 80},    {"hc down", QuantType::Q8_0, 8192, 260, 80},
    {"gdn qkv", QuantType::Q8_0, 2048, 6144, 30}, {"gdn out", QuantType::Q8_0, 2048, 2048, 30},
    {"gdn beta", QuantType::Q8_0, 2048, 32, 30},  {"qsa q", QuantType::Q8_0, 2048, 4096, 10},
    {"qsa k", QuantType::Q8_0, 2048, 256, 10},    {"qsa v", QuantType::Q8_0, 2048, 256, 10},
    {"qsa out", QuantType::Q8_0, 2048, 2048, 10}, {"shared gate", QuantType::Q8_0, 2048, 256, 40},
    {"shared up", QuantType::Q8_0, 2048, 256, 40},{"shared down", QuantType::Q8_0, 256, 2048, 40},
    {"lm head", QuantType::Q6_K, 2048, 124160, 1},
};

// The MTP block's dense matrices (Q5_K in UD-Q4_K_XL), one call each per draft step. Reported apart from the trunk
// mix because they only run with --spec mtp.
const Shape kMtpShapes[] = {
    {"mtp q", QuantType::Q5_K, 2048, 4096, 1},      {"mtp k", QuantType::Q5_K, 2048, 256, 1},
    {"mtp v", QuantType::Q5_K, 2048, 256, 1},       {"mtp out", QuantType::Q5_K, 2048, 2048, 1},
    {"mtp hc down", QuantType::Q5_K, 8192, 260, 2}, {"mtp hc up", QuantType::Q5_K, 256, 8192, 2},
    {"mtp gate", QuantType::Q5_K, 2048, 256, 1},    {"mtp up", QuantType::Q5_K, 2048, 256, 1},
    {"mtp down", QuantType::Q5_K, 256, 2048, 1},    {"mtp eh", QuantType::Q5_K, 4096, 2048, 1},
};

// The routed (expert) single-token mmvq: the model's expert matrices, top-8 routes of distinct matrices. At one token
// these take the dense kernel with ids, so the shape plan applies to them too.
const Shape kRoutedShapes[] = {
    {"expert gate/up q4", QuantType::Q4_K, 2048, 512, 8}, {"expert down q4", QuantType::Q4_K, 512, 2048, 8},
    {"expert gate/up q5", QuantType::Q5_K, 2048, 512, 8}, {"expert down q5", QuantType::Q5_K, 512, 2048, 8},
    {"expert gate/up q6", QuantType::Q6_K, 2048, 512, 8}, {"expert down q6", QuantType::Q6_K, 512, 2048, 8},
    {"expert 1024 q4", QuantType::Q4_K, 1024, 512, 8},    {"expert 1024 q5", QuantType::Q5_K, 1024, 512, 8},
};
constexpr int kRoutedMatrices = 8; // one distinct matrix per route
constexpr int kRoutedBanks = 8;    // timed launches walk distinct banks, so a pass exceeds L2

struct ShapeSet {
    const Shape* shapes;
    size_t n;
};

// A dense shape's device weights (calls matrices), its per-token q8_1 activations and its output.
struct ShapeData {
    const Shape* s;
    gpu::DeviceBuffer w;
    gpu::DeviceBuffer x;
    gpu::DeviceBuffer y;
    gpu::DeviceBuffer dst;
    uint64_t matrix_bytes;
    int stride_row_x;
    int stride_col_y;
};

size_t row_bytes_of(const Shape& s) {
    const QuantInfo& q = *quant_info(s.type);
    return size_t(s.n_in) / q.block_elems * q.block_bytes;
}

// Deterministic varied blocks with small finite scales. The quant bytes come from a hash of the block and byte index:
// a uniform pattern can make a reassociated sum round to the same bits by symmetry, which would hide a schedule
// change. The timing is unaffected.
void fill_weights(std::vector<uint8_t>& data, QuantType type) {
    const QuantInfo& q = *quant_info(type);
    for (size_t at = 0, b = 0; at < data.size(); at += q.block_bytes, ++b)
        for (size_t i = 0; i < q.block_bytes; ++i)
            data[at + i] = uint8_t((b * 1103515245u + i * 12345u + (b >> 7) * 2654435761u) >> 13);
    const __half d = __float2half(0.001f);
    const size_t scale_at[] = {type == QuantType::Q6_K ? 208u : 0u, 2u};
    const int n_scales = type == QuantType::Q8_0 ? 1 : 2;
    for (size_t at = 0; at < data.size(); at += q.block_bytes)
        for (int k = 0; k < n_scales; ++k)
            std::memcpy(data.data() + at + scale_at[k], &d, sizeof(d));
}

ShapeData make_shape(const Shape& s, int n_tokens, const gpu::Stream& stream, uint64_t seed) {
    const size_t row_bytes = row_bytes_of(s);
    const uint64_t matrix_bytes = row_bytes * uint64_t(s.n_out);
    std::vector<uint8_t> host(size_t(matrix_bytes) * size_t(s.calls));
    fill_weights(host, s.type);
    ShapeData d{&s,
                must(gpu::DeviceBuffer::create(0, host.size()), "weights"),
                must(gpu::DeviceBuffer::create(0, size_t(n_tokens) * size_t(s.n_in) * sizeof(float)), "x"),
                must(gpu::DeviceBuffer::create(0, q8_1_bytes(s.n_in, n_tokens)), "y"),
                must(gpu::DeviceBuffer::create(0, size_t(n_tokens) * size_t(s.n_out) * sizeof(float)), "dst"),
                matrix_bytes,
                int(row_bytes / quant_info(s.type)->block_bytes),
                int(AM_PAD(s.n_in, MATRIX_ROW_PADDING) / QK8_1)};
    gpu::copy_async(d.w.data(), host.data(), host.size(), stream);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(size_t(n_tokens) * size_t(s.n_in));
    for (float& v : x)
        v = dist(rng);
    gpu::copy_async(d.x.data(), x.data(), x.size() * sizeof(float), stream);
    gpu::sync_stream(stream.get());
    quantize_row_q8_1(as<float>(d.x.data()), d.y.data(), s.n_in, s.n_in, AM_PAD(s.n_in, MATRIX_ROW_PADDING), n_tokens,
                      stream.get());
    gpu::sync_stream(stream.get());
    return d;
}

MmvqArgs args_for(const ShapeData& d, int n_tokens, int copy) {
    MmvqArgs a{};
    a.type = d.s->type;
    a.x = static_cast<const char*>(d.w.data()) + uint64_t(copy) * d.matrix_bytes;
    a.y = d.y.data();
    a.dst = as<float>(d.dst.data());
    a.ncols_x = d.s->n_in;
    a.nrows_x = d.s->n_out;
    a.ncols_dst = n_tokens;
    a.stride_row_x = d.stride_row_x;
    a.stride_col_y = d.stride_col_y;
    a.stride_col_dst = d.s->n_out;
    a.nchannels_dst = 1;
    return a;
}

// Routed single-token data: `kRoutedBanks` banks of `kRoutedMatrices` matrices each, the ids 0..7, one activation and
// one output row per route.
struct RoutedData {
    const Shape* s;
    gpu::DeviceBuffer w, x, y, dst, ids;
    uint64_t matrix_bytes;
    int stride_row_x;
    int stride_col_y;
};

RoutedData make_routed(const Shape& s, const gpu::Stream& stream, uint64_t seed) {
    const size_t row_bytes = row_bytes_of(s);
    const uint64_t matrix_bytes = row_bytes * uint64_t(s.n_out);
    std::vector<uint8_t> host(size_t(matrix_bytes) * kRoutedMatrices * kRoutedBanks);
    fill_weights(host, s.type);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(size_t(s.n_in));
    for (float& v : x)
        v = dist(rng);
    std::vector<int32_t> ids(kRoutedMatrices);
    for (int i = 0; i < kRoutedMatrices; ++i)
        ids[size_t(i)] = i;
    RoutedData r{&s,
                 must(gpu::DeviceBuffer::create(0, host.size()), "routed weights"),
                 must(gpu::DeviceBuffer::create(0, x.size() * sizeof(float)), "x"),
                 must(gpu::DeviceBuffer::create(0, q8_1_bytes(s.n_in, 1)), "y"),
                 must(gpu::DeviceBuffer::create(0, size_t(kRoutedMatrices) * size_t(s.n_out) * sizeof(float)), "dst"),
                 must(gpu::DeviceBuffer::create(0, ids.size() * sizeof(int32_t)), "ids"),
                 matrix_bytes,
                 int(row_bytes / quant_info(s.type)->block_bytes),
                 int(AM_PAD(s.n_in, MATRIX_ROW_PADDING) / QK8_1)};
    gpu::copy_async(r.w.data(), host.data(), host.size(), stream);
    gpu::copy_async(r.x.data(), x.data(), x.size() * sizeof(float), stream);
    gpu::copy_async(r.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
    gpu::sync_stream(stream.get());
    quantize_row_q8_1(as<float>(r.x.data()), r.y.data(), s.n_in, s.n_in, AM_PAD(s.n_in, MATRIX_ROW_PADDING), 1,
                      stream.get());
    gpu::sync_stream(stream.get());
    return r;
}

// One routed launch over `kRoutedMatrices` routes of bank `bank` (grid.y = routes, one matrix per route).
MmvqArgs routed_args(const RoutedData& r, int bank) {
    MmvqArgs a{};
    a.type = r.s->type;
    a.x = static_cast<const char*>(r.w.data()) + uint64_t(bank * kRoutedMatrices) * r.matrix_bytes;
    a.y = r.y.data();
    a.ids = as<int32_t>(r.ids.data());
    a.dst = as<float>(r.dst.data());
    a.ncols_x = r.s->n_in;
    a.nrows_x = r.s->n_out;
    a.ncols_dst = 1;
    a.stride_row_x = r.stride_row_x;
    a.stride_col_y = r.stride_col_y;
    a.stride_col_dst = r.s->n_out;
    a.nchannels_dst = kRoutedMatrices;
    a.stride_channel_x = int(int64_t(r.stride_row_x) * int64_t(r.s->n_out));
    a.stride_channel_dst = r.s->n_out;
    a.ids_stride = 1;
    return a;
}

// Seconds per call for a group of `ops` launches enqueued into one graph, enqueued by `enqueue`.
template <class Enqueue>
double time_ops(const gpu::Stream& stream, int ops, Enqueue enqueue) {
    gpu::Graph::begin_capture(stream);
    for (int c = 0; c < ops; ++c)
        enqueue(c);
    gpu::Graph graph = must(gpu::Graph::end_capture(stream), "end_capture");
    uint64_t seq = 1;
    const auto w0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < kWarmSeconds) {
        graph.launch(stream, seq++);
        stream.sync();
    }
    std::vector<double> seconds;
    for (int r = 0; r < kReps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        graph.launch(stream, seq++);
        stream.sync();
        seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return median(seconds) / ops;
}

#ifdef AM_MMVQ_GATE_PLANS
constexpr MmvqPlan kPlans[] = {
    {0, 0}, // the shape's plan
    {2, 1}, {2, 2}, {4, 1}, {4, 2}, {4, 4},
};

const char* plan_name(MmvqPlan p) {
    static char buf[8][16];
    static int next = 0;
    if (p.nwarps == 0)
        return "default";
    char* b = buf[next++ % 8];
    std::snprintf(b, 16, "%dw/%dr", p.nwarps, p.rows_per_block);
    return b;
}
#endif

#ifndef AM_MMVQ_GATE_PLANS
// The shape's own plan, as the tree's dispatch picks it (the plan build times it in the plan table instead).
double time_default(const ShapeData& d, int n_tokens, const gpu::Stream& stream) {
    const auto run = [&] {
        return time_ops(stream, d.s->calls, [&](int c) {
            kernels::mul_mat_vec_q(args_for(d, n_tokens, c), stream.get());
        });
    };
    return std::min(run(), run());
}

// Seconds per routed launch (top-8 routes of one bank).
double time_routed_default(const RoutedData& r, const gpu::Stream& stream) {
    const auto run = [&] {
        return time_ops(stream, kRoutedBanks, [&](int bank) {
            kernels::mul_mat_vec_q(routed_args(r, bank), stream.get());
        });
    };
    return std::min(run(), run());
}
#endif

#ifdef AM_MMVQ_GATE_PLANS
double time_plan(const ShapeData& d, int n_tokens, MmvqPlan plan, const gpu::Stream& stream) {
    const auto run = [&] {
        return time_ops(stream, d.s->calls, [&](int c) {
            kernels::mul_mat_vec_q(args_for(d, n_tokens, c), stream.get(), plan);
        });
    };
    return std::min(run(), run());
}

double time_routed_plan(const RoutedData& r, MmvqPlan plan, const gpu::Stream& stream) {
    const auto run = [&] {
        return time_ops(stream, kRoutedBanks, [&](int bank) {
            kernels::mul_mat_vec_q(routed_args(r, bank), stream.get(), plan);
        });
    };
    return std::min(run(), run());
}

// Whether `plan` and the default agree bit for bit, and their relative RMS difference.
struct Compare {
    bool bits;
    double rel_rms;
};

Compare compare_plans(const ShapeData& d, int n_tokens, MmvqPlan plan, const gpu::Stream& stream) {
    const size_t n = size_t(n_tokens) * size_t(d.s->n_out);
    gpu::DeviceBuffer ref = must(gpu::DeviceBuffer::create(0, n * sizeof(float)), "ref");
    MmvqArgs a = args_for(d, n_tokens, 0);
    a.dst = as<float>(ref.data());
    kernels::mul_mat_vec_q(a, stream.get(), MmvqPlan{});
    std::vector<float> want(n), got(n);
    gpu::copy_async(want.data(), ref.data(), n * sizeof(float), stream);
    kernels::mul_mat_vec_q(args_for(d, n_tokens, 0), stream.get(), plan);
    gpu::copy_async(got.data(), d.dst.data(), n * sizeof(float), stream);
    stream.sync();
    double num = 0.0, den = 0.0;
    bool bits = true;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&want[i], &got[i], sizeof(float)) != 0)
            bits = false;
        const double e = double(got[i]) - double(want[i]);
        num += e * e;
        den += double(want[i]) * double(want[i]);
    }
    return {bits, den > 0 ? std::sqrt(num / den) : 0.0};
}

bool routed_bits(const RoutedData& r, MmvqPlan plan, const gpu::Stream& stream) {
    const size_t n = size_t(kRoutedMatrices) * size_t(r.s->n_out);
    gpu::DeviceBuffer ref = must(gpu::DeviceBuffer::create(0, n * sizeof(float)), "ref");
    MmvqArgs a = routed_args(r, 0);
    a.dst = as<float>(ref.data());
    kernels::mul_mat_vec_q(a, stream.get(), MmvqPlan{});
    std::vector<float> want(n), got(n);
    gpu::copy_async(want.data(), ref.data(), n * sizeof(float), stream);
    kernels::mul_mat_vec_q(routed_args(r, 0), stream.get(), plan);
    gpu::copy_async(got.data(), r.dst.data(), n * sizeof(float), stream);
    stream.sync();
    return std::memcmp(want.data(), got.data(), n * sizeof(float)) == 0;
}

struct PairTime {
    double singles_s; // the two single calls, per pair
    double pair_s;    // the paired launch
    bool bits;
};

// The pair's arguments at copy `c`: both read the first shape's q8_1, which is the pair kernel's contract.
std::pair<MmvqArgs, MmvqArgs> pair_args(const ShapeData& d0, const ShapeData& d1, int n_tokens, int c) {
    MmvqArgs a0 = args_for(d0, n_tokens, c);
    MmvqArgs a1 = args_for(d1, n_tokens, c);
    a1.y = a0.y;
    return {a0, a1};
}

// The pair's two shapes share one activation; time two singles against one paired launch and check the outputs.
PairTime run_pair(const Shape& s0, const Shape& s1, int n_tokens, const gpu::Stream& stream) {
    std::printf("\npair %s + %s\n", s0.name, s1.name);
    ShapeData d0 = make_shape(s0, n_tokens, stream, 0x1054);
    ShapeData d1 = make_shape(s1, n_tokens, stream, 0x1054); // same activation as s0: a pair shares it
    const int n = std::min(s0.calls, s1.calls);
    const auto singles_run = [&] {
        return time_ops(stream, n, [&](int c) {
            const auto [a0, a1] = pair_args(d0, d1, n_tokens, c);
            kernels::mul_mat_vec_q(a0, stream.get());
            kernels::mul_mat_vec_q(a1, stream.get());
        });
    };
    const auto pair_run = [&] {
        return time_ops(stream, n, [&](int c) {
            const auto [a0, a1] = pair_args(d0, d1, n_tokens, c);
            kernels::mul_mat_vec_q_pair(a0, a1, stream.get());
        });
    };
    const double singles = std::min(singles_run(), singles_run());
    const double paired = std::min(pair_run(), pair_run());

    // Bits: one single call of each into scratch, then the pair.
    const size_t n0 = size_t(n_tokens) * size_t(s0.n_out), n1 = size_t(n_tokens) * size_t(s1.n_out);
    gpu::DeviceBuffer ref0 = must(gpu::DeviceBuffer::create(0, n0 * sizeof(float)), "ref0");
    gpu::DeviceBuffer ref1 = must(gpu::DeviceBuffer::create(0, n1 * sizeof(float)), "ref1");
    auto [a0, a1] = pair_args(d0, d1, n_tokens, 0);
    a0.dst = as<float>(ref0.data());
    a1.dst = as<float>(ref1.data());
    kernels::mul_mat_vec_q(a0, stream.get());
    kernels::mul_mat_vec_q(a1, stream.get());
    std::vector<float> want0(n0), want1(n1), got0(n0), got1(n1);
    gpu::copy_async(want0.data(), ref0.data(), n0 * sizeof(float), stream);
    gpu::copy_async(want1.data(), ref1.data(), n1 * sizeof(float), stream);
    const auto [p0, p1] = pair_args(d0, d1, n_tokens, 0);
    kernels::mul_mat_vec_q_pair(p0, p1, stream.get());
    gpu::copy_async(got0.data(), d0.dst.data(), n0 * sizeof(float), stream);
    gpu::copy_async(got1.data(), d1.dst.data(), n1 * sizeof(float), stream);
    stream.sync();
    const bool bits = std::memcmp(want0.data(), got0.data(), n0 * sizeof(float)) == 0 &&
                      std::memcmp(want1.data(), got1.data(), n1 * sizeof(float)) == 0;
    std::printf("%-12s %13s %5d | %9s %9s | single %7.2f us  pair %7.2f us  %+5.1f%%  %s\n", s0.name,
                (std::to_string(s0.n_in) + "->" + std::to_string(s0.n_out)).c_str(), n, "", "", singles * 1e6,
                paired * 1e6, 100.0 * (paired / singles - 1.0), bits ? "exact" : "DIFFERS");
    std::fflush(stdout);
    return {singles, paired, bits};
}
#endif

struct ShapeTime {
    double default_s; // the shape's plan, for the whole per-token set of calls
    double best_s;    // the fastest plan that keeps the output bit-identical
    const char* best;
};

void shape_label(const Shape& s, char (&buf)[24]) {
    std::snprintf(buf, sizeof(buf), "%d->%d", s.n_in, s.n_out);
}

void print_header() {
    std::printf("%-12s %-5s %13s %5s | %9s %7s | %8s %7s | %7s\n", "shape", "type", "n_in->n_out", "calls",
                "us/call", "GB/s", "best", "GB/s", "gain");
    std::fflush(stdout);
}

ShapeTime run_shape(const Shape& s, int n_tokens, const gpu::Stream& stream, uint64_t seed) {
    ShapeData d = make_shape(s, n_tokens, stream, seed);
    const double bytes = double(d.matrix_bytes);
    char label[24];
    shape_label(s, label);
    const char* best_name = "default";
#ifdef AM_MMVQ_GATE_PLANS
    // The plan table times the default too, so it gets the same treatment as the alternatives (the first measurement
    // of a shape can be several percent off on the largest shapes).
    double def_s = 0.0;
    double best_s = 1e30;
#else
    const double def_s = time_default(d, n_tokens, stream) * s.calls;
    double best_s = def_s;
#endif

#ifdef AM_MMVQ_GATE_PLANS
    for (const MmvqPlan p : kPlans) {
        const double t = time_plan(d, n_tokens, p, stream);
        const Compare cmp = compare_plans(d, n_tokens, p, stream);
        if (p.nwarps == 0)
            def_s = t * s.calls;
        if (cmp.bits && t * s.calls < best_s) {
            best_s = t * s.calls;
            best_name = plan_name(p);
        }
        std::printf("%-12s %-5s %13s %5d | %9.2f %7.0f | %-8s %7.0f | %s%s\n", s.name,
                    quant_info(s.type)->name.data(), label, s.calls, t * 1e6, bytes / t / 1e9, plan_name(p),
                    bytes / t / 1e9, cmp.bits ? "exact" : "rounds", cmp.bits ? "" : " (not bit-exact)");
        std::fflush(stdout);
    }
#endif
    const double def_call = def_s / s.calls, best_call = best_s / s.calls;
    std::printf("%-12s %-5s %13s %5d | %9.2f %7.0f | %-8s %7.0f | %+6.1f%%\n", s.name,
                quant_info(s.type)->name.data(), label, s.calls, def_call * 1e6, bytes / def_call / 1e9, best_name,
                bytes / best_call / 1e9, 100.0 * (best_s / def_s - 1.0));
    std::fflush(stdout);
    return {def_s, best_s, best_name};
}

// One routed shape: the default and (with the plan API) each plan, per launch.
void run_routed(const Shape& s, const gpu::Stream& stream, uint64_t seed) {
    RoutedData r = make_routed(s, stream, seed);
    const double bytes = double(r.matrix_bytes) * double(kRoutedMatrices);
    char label[24];
    shape_label(s, label);
    const char* best_name = "default";
#ifdef AM_MMVQ_GATE_PLANS
    double def_s = 0.0;
    double best_s = 1e30;
    for (const MmvqPlan p : kPlans) {
        const double t = time_routed_plan(r, p, stream);
        const bool bits = routed_bits(r, p, stream);
        if (p.nwarps == 0)
            def_s = t;
        if (bits && t < best_s) {
            best_s = t;
            best_name = plan_name(p);
        }
        std::printf("%-17s %-5s %13s %5d | %9.2f %7.0f | %-8s %7.0f | %s%s\n", s.name,
                    quant_info(s.type)->name.data(), label, kRoutedMatrices, t * 1e6, bytes / t / 1e9, plan_name(p),
                    bytes / t / 1e9, bits ? "exact" : "rounds", bits ? "" : " (not bit-exact)");
        std::fflush(stdout);
    }
#else
    const double def_s = time_routed_default(r, stream);
    const double best_s = def_s;
#endif
    std::printf("%-17s %-5s %13s %5d | %9.2f %7.0f | %-8s %7.0f | %+6.1f%%\n", s.name,
                quant_info(s.type)->name.data(), label, kRoutedMatrices, def_s * 1e6, bytes / def_s / 1e9,
                best_name, bytes / best_s / 1e9, 100.0 * (best_s / def_s - 1.0));
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    int n_tokens = 1;
    bool check = false;
    bool mtp = false;
    bool routed = false;
    const char* only = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc)
            n_tokens = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--check"))
            check = true;
        else if (!std::strcmp(argv[i], "--mtp"))
            mtp = true;
        else if (!std::strcmp(argv[i], "--routed"))
            routed = true;
        else if (!std::strcmp(argv[i], "--shape") && i + 1 < argc)
            only = argv[++i];
    }
    gpu::set_device(0);
    {
        Status st = kernels::init();
        if (!st) {
            std::fprintf(stderr, "error: kernels::init: %s\n", st.error().message.c_str());
            return 1;
        }
    }
    gpu::Stream stream = must(gpu::Stream::create(0), "Stream::create");

    // Wake the clocks before the first group: the cards idle at ~210 MHz and a group's own warm-up is too short to
    // lift the first plan to the steady state.
    {
        ShapeData d = make_shape(kShapes[1], n_tokens, stream, 0x0054);
        const auto w0 = std::chrono::steady_clock::now();
        uint64_t seq = 1;
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < 1.5) {
            kernels::mul_mat_vec_q(args_for(d, n_tokens, int(seq % uint64_t(d.s->calls))), stream.get());
            stream.sync();
            ++seq;
        }
    }

    if (check) {
#ifndef AM_MMVQ_GATE_PLANS
        std::fprintf(stderr, "error: --check needs a tree with the mmvq plan API\n");
        return 2;
#else
        std::printf("%-12s %-5s %5s | %8s %9s %9s\n", "shape", "type", "tok", "plan", "bits", "rel-RMS");
        for (const ShapeSet& l : {ShapeSet{kShapes, std::size(kShapes)}, ShapeSet{kMtpShapes, std::size(kMtpShapes)}}) {
            for (size_t i = 0; i < l.n; ++i) {
                const Shape& s = l.shapes[i];
                if (only != nullptr && std::strcmp(only, s.name) != 0)
                    continue;
                ShapeData d = make_shape(s, n_tokens, stream, 0x0054 + i);
                for (const MmvqPlan p : kPlans) {
                    const Compare c = compare_plans(d, n_tokens, p, stream);
                    std::printf("%-12s %-5s %5d | %8s %9s %9.3e\n", s.name, quant_info(s.type)->name.data(), n_tokens,
                                plan_name(p), c.bits ? "equal" : "differ", c.rel_rms);
                }
                std::fflush(stdout);
            }
        }
        return 0;
#endif
    }

    if (routed) {
        std::printf("%-17s %-5s %13s %5s | %9s %7s | %8s %7s | %s\n", "routed shape", "type", "n_in->n_out", "routes",
                    "us/launch", "GB/s", "best", "GB/s", "bits");
        for (size_t i = 0; i < std::size(kRoutedShapes); ++i)
            run_routed(kRoutedShapes[i], stream, 0x54 + i);
        return 0;
    }

    const ShapeSet sets[] = {ShapeSet{kShapes, std::size(kShapes)}, ShapeSet{kMtpShapes, std::size(kMtpShapes)}};
    const size_t n_sets = mtp ? 2 : 1;
    print_header();
    double def_s = 0.0, best_s = 0.0, bytes = 0.0;
    for (size_t set = 0; set < n_sets; ++set) {
        for (size_t i = 0; i < sets[set].n; ++i) {
            const Shape& s = sets[set].shapes[i];
            if (only != nullptr && std::strcmp(only, s.name) != 0)
                continue;
            const ShapeTime t = run_shape(s, n_tokens, stream, 0x0054 + i);
            if (set != 0)
                continue;
            bytes += double(row_bytes_of(s)) * double(s.n_out) * double(s.calls);
            def_s += t.default_s;
            best_s += t.best_s;
        }
    }
    std::printf("\naggregate %d tokens: default %.3f ms per token per rank, %.0f GB/s over %.3f GB; "
                "best-identical %.3f ms, %.0f GB/s (%+.1f%%)\n",
                n_tokens, def_s * 1e3, bytes / def_s / 1e9, bytes / 1e9, best_s * 1e3, bytes / best_s / 1e9,
                100.0 * (best_s / def_s - 1.0));

#ifdef AM_MMVQ_GATE_PLANS
    if (only == nullptr) {
        const Shape* qkv = nullptr;
        const Shape* beta = nullptr;
        const Shape* k = nullptr;
        const Shape* v = nullptr;
        const Shape* gate = nullptr;
        const Shape* up = nullptr;
        for (const Shape& s : kShapes) {
            if (!std::strcmp(s.name, "gdn qkv")) qkv = &s;
            if (!std::strcmp(s.name, "gdn beta")) beta = &s;
            if (!std::strcmp(s.name, "qsa k")) k = &s;
            if (!std::strcmp(s.name, "qsa v")) v = &s;
            if (!std::strcmp(s.name, "shared gate")) gate = &s;
            if (!std::strcmp(s.name, "shared up")) up = &s;
        }
        double saving = 0.0;
        for (const auto& [a, b] : {std::pair{qkv, beta}, std::pair{k, v}, std::pair{gate, up}}) {
            const PairTime p = run_pair(*a, *b, n_tokens, stream);
            if (!p.bits)
                std::printf("PAIR NOT BIT-EXACT\n");
            saving += (p.singles_s - p.pair_s) * double(std::min(a->calls, b->calls));
        }
        std::printf("\npair fusion saves %.3f ms per token per rank (%+.1f%% of the %.3f ms dense mix)\n",
                    saving * 1e3, 100.0 * (saving / def_s), def_s * 1e3);
    }
#endif
    return 0;
}
