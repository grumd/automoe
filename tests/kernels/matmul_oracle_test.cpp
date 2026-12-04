// kernels::matmul and kernels::matmul_ids against ggml's mul_mat and mul_mat_id on its CUDA backend.

#include "../gpu/gpu_test.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/quant/quant_types.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <doctest.h>
#include <random>
#include <string>

using namespace am;
using am::test::must;

namespace {

// The oracle's type list is the list of types with GPU kernels.
constexpr QuantType kTypes[] = {
#define AM_TYPE_(name) QuantType::name,
    AM_GPU_QUANT_TYPES(AM_TYPE_)
#undef AM_TYPE_
};

constexpr int64_t kTokens[] = {1, 2, 3, 4, 5, 8, 16, 17, 32, 64, 128, 512, 2048};

struct Shape {
    int64_t n_in;
    int64_t n_out;
};

// The last one has a row count that is no multiple of any tile height (and odd).
constexpr Shape kDenseShapes[] = {{2048, 512}, {512, 2048}, {2048, 4096}, {4096, 2048}, {2048, 1001}};
constexpr Shape kExpertShapes[] = {{2048, 512}, {512, 2048}};
constexpr int64_t kExperts = 256;
constexpr int kRoutes = 8;

constexpr double kMaxRelRms = 1e-5;

ggml_type ggml_of(QuantType t) {
    return ggml_type(uint32_t(t));
}

const char* name_of(QuantType t) {
    return quant_info(t)->name.data();
}

struct Err {
    double rel_rms = 0;
    double max_abs = 0;
};

Err compare(const std::vector<float>& got, const std::vector<float>& want) {
    REQUIRE(got.size() == want.size());
    double num = 0, den = 0, max_abs = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = double(got[i]) - double(want[i]);
        num += d * d;
        den += double(want[i]) * double(want[i]);
        max_abs = std::max(max_abs, std::abs(d));
    }
    return {std::sqrt(num / std::max(den, 1e-30)), max_abs};
}

// Worst errors per op and type, printed as the summary table of the run.
struct Summary {
    struct Row {
        std::string op;
        QuantType type;
        Err worst;
        int cases = 0;
        int above_1e6 = 0;
    };
    std::vector<Row> rows;

    void add(const std::string& op, QuantType type, const Err& e) {
        auto it = std::find_if(rows.begin(), rows.end(), [&](const Row& r) { return r.op == op && r.type == type; });
        if (it == rows.end())
            it = rows.insert(rows.end(), Row{op, type, {}, 0, 0});
        it->worst.rel_rms = std::max(it->worst.rel_rms, e.rel_rms);
        it->worst.max_abs = std::max(it->worst.max_abs, e.max_abs);
        it->cases += 1;
        it->above_1e6 += e.rel_rms > 1e-6;
    }
    void print() const {
        std::printf("%-12s %-5s %6s %12s %12s %10s\n", "op", "type", "cases", "max rel-RMS", "max abs", ">1e-6");
        for (const Row& r : rows)
            std::printf("%-12s %-5s %6d %12.3e %12.3e %10d\n", r.op.c_str(), name_of(r.type), r.cases, r.worst.rel_rms,
                        r.worst.max_abs, r.above_1e6);
    }
};

struct Device {
    gpu::Stream stream;
    Device() : stream(must(gpu::Stream::create(0))) {
        gpu::set_device(0);
        must(kernels::init());
    }
};

Device& device() {
    static Device d;
    return d;
}

} // namespace

TEST_CASE("matmul matches ggml mul_mat") {
    Device& dev = device();
    Summary summary;
    uint64_t seed = 1;
    for (const QuantType type : kTypes) {
        for (const Shape s : kDenseShapes) {
            const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(type), s.n_out, s.n_in, seed++);
            gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
            gpu::copy_async(wd.data(), q.data(), q.size(), dev.stream);
            const kernels::WeightView view{wd.data(), type, s.n_in, s.n_out, q.size() / size_t(s.n_out)};

            for (const int64_t n_tokens : kTokens) {
                INFO(std::string(name_of(type)), " ", s.n_in, "->", s.n_out, " tokens ", n_tokens);
                const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), seed++);
                const oracle::Input in[] = {{ggml_of(type), {s.n_in, s.n_out, 1, 1}, q.data()},
                                            {GGML_TYPE_F32, {s.n_in, n_tokens, 1, 1}, x.data()}};
                const std::vector<float> want =
                    oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_mul_mat(ctx, t[0], t[1]); });

                const std::vector<float> got = test::run_matmul(view, x, n_tokens, dev.stream);
                const Err e = compare(got, want);
                summary.add("matmul", type, e);
                CHECK(e.rel_rms <= kMaxRelRms);
            }
        }
    }
    summary.print();
}

TEST_CASE("matmul_ids matches ggml mul_mat_id, from VRAM and pinned host memory") {
    Device& dev = device();
    Summary summary;
    uint64_t seed = 1000;
    std::mt19937 rng(7);
    for (const QuantType type : kTypes) {
        for (const Shape s : kExpertShapes) {
            const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(type), kExperts * s.n_out, s.n_in, seed++);
            const size_t matrix_bytes = q.size() / size_t(kExperts);
            gpu::DeviceBuffer vram = must(gpu::DeviceBuffer::create(0, q.size()));
            gpu::PinnedBuffer pinned = must(gpu::PinnedBuffer::create(q.size()));
            gpu::copy_async(vram.data(), q.data(), q.size(), dev.stream);
            std::memcpy(pinned.host(), q.data(), q.size());
            kernels::BankView view{vram.data(),  type,    s.n_in, s.n_out, matrix_bytes / size_t(s.n_out),
                                   matrix_bytes, kExperts};
            kernels::BankView view_pinned = view;
            view_pinned.data = pinned.device_ptr();

            for (const int64_t n_tokens : kTokens) {
                INFO(std::string(name_of(type)), " ", s.n_in, "->", s.n_out, " tokens ", n_tokens);
                const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), seed++);
                const std::vector<int32_t> ids = test::random_ids(n_tokens, kExperts, kRoutes, rng);
                const oracle::Input in[] = {{ggml_of(type), {s.n_in, s.n_out, kExperts, 1}, q.data()},
                                            {GGML_TYPE_F32, {s.n_in, 1, n_tokens, 1}, x.data()},
                                            {GGML_TYPE_I32, {kRoutes, n_tokens, 1, 1}, ids.data()}};
                const std::vector<float> want =
                    oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_mul_mat_id(ctx, t[0], t[1], t[2]); });

                const std::vector<float> got = test::run_matmul_ids(view, x, ids, n_tokens, kRoutes, dev.stream);
                const std::vector<float> got_pinned =
                    test::run_matmul_ids(view_pinned, x, ids, n_tokens, kRoutes, dev.stream);
                const Err e = compare(got, want);
                summary.add("matmul_ids", type, e);
                CHECK(e.rel_rms <= kMaxRelRms);
                CHECK(got_pinned == got);

                // A third of the routes skipped: their rows keep the sentinel, the others still match ggml.
                std::vector<int32_t> ids_skip = ids;
                for (size_t r = 0; r < ids_skip.size(); r += 3)
                    ids_skip[r] = -1;
                for (const kernels::BankView& v : {view, view_pinned}) {
                    const std::vector<float> got_skip =
                        test::run_matmul_ids(v, x, ids_skip, n_tokens, kRoutes, dev.stream, test::kSentinel);
                    size_t touched = 0;
                    std::vector<float> got_kept, want_kept;
                    for (size_t r = 0; r < ids_skip.size(); ++r)
                        for (size_t o = 0; o < size_t(s.n_out); ++o) {
                            const size_t i = r * size_t(s.n_out) + o;
                            if (ids_skip[r] < 0) {
                                touched += got_skip[i] != test::kSentinel;
                            } else {
                                got_kept.push_back(got_skip[i]);
                                want_kept.push_back(want[i]);
                            }
                        }
                    CHECK(touched == 0);
                    const Err e_skip = compare(got_kept, want_kept);
                    summary.add("matmul_ids-1", type, e_skip);
                    CHECK(e_skip.rel_rms <= kMaxRelRms);
                }
            }
        }
    }
    summary.print();
}
