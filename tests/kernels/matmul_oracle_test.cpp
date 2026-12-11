// kernels::matmul, kernels::matmul_ids and kernels::get_rows against ggml's mul_mat, mul_mat_id and get_rows on its
// CUDA backend.

#include "../gpu/gpu_test.h"
#include "../support/bf16.h"
#include "ggml_oracle.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/float/mmvf.cuh"
#include "kernels/kernels.h"
#include "kernels/quant/quant_types.h"
#include "matmul_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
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

constexpr int64_t kTokens[] = {1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 32, 64, 128, 512, 2048};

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

// The quant matmuls' bound against ggml. Up to mmvq's limit both sides run mmvq. Past it, where ggml has no MMQ for a
// type (IQ1_M) its reference is dequant+cuBLAS: the weights round to fp16 while x stays fp32. Our tile's weights are
// exact (the one-hot check below reads every dequantized weight back to 1e-7), but it quantizes x to int8 q8_1 per 32
// values like every MMQ, which is what the 4e-3 difference is; the bound covers that. Every other type runs a
// quantized kernel on both sides at every token count.
double max_rel_rms(QuantType type, int64_t n_tokens) {
    return type == QuantType::IQ1_M && n_tokens > 8 ? 6e-3 : kMaxRelRms;
}

ggml_type ggml_of(QuantType t) {
    return ggml_type(uint32_t(t));
}

const char* name_of(QuantType t) {
    return quant_info(t)->name.data();
}

// Float weights on the model's float shapes: the router with the shared-expert gate (F32), the indexer q and k
// projections and the PLE key and value (BF16).
struct FloatCase {
    QuantType type;
    Shape shape;
};
constexpr FloatCase kFloatCases[] = {{QuantType::F32, {2048, 257}},
                                     {QuantType::BF16, {2048, 512}},
                                     {QuantType::BF16, {2048, 128}},
                                     {QuantType::BF16, {2048, 8192}},
                                     {QuantType::BF16, {2048, 2048}}};
constexpr int64_t kFloatTokens[] = {1, 2, 3, 4, 5, 8, 9, 13, 16, 17, 24, 32, 33, 64, 512, 4096};

// Where ggml runs mmvf or mmf (ggml_cuda_should_use_mmvf / ggml_cuda_should_use_mmf on Ampere+ for these shapes) and
// automoe runs the same kernel. Past that ggml calls cuBLAS: BF16 with fp32 accumulation, F32 with TF32 tensor cores
// (its cuBLAS handle allows TF32), while automoe's F32 path stays in fp32.
bool ggml_runs_same_kernel(QuantType type, int64_t n_tokens) {
    return type == QuantType::F32 ? n_tokens <= 3 : n_tokens <= 16;
}

// BF16 past mmf's 16 tokens runs the multi-row mmvf (x in fp32) where its blocks fit in one wave of the SMs, else the
// GEMM (x rounded to bf16, as ggml's cuBLAS path does): the rule of float_path in matmul.cu.
bool bf16_keeps_x_fp32(Shape s, int64_t n_tokens) {
    return n_tokens > 16 && n_tokens <= MMVF_MAX_BATCH_SIZE &&
           kernels::mul_mat_vec_f_blocks(s.n_out, int(n_tokens)) <= gpu::current_device_info().sm_count;
}

// Bounds where ggml calls cuBLAS: BF16 differs only in fp32 accumulation order, or by ggml's bf16
// rounding of x where ours keeps x in fp32; F32 against ggml's TF32 result is bounded by TF32 rounding. Against an
// fp64 reference, ours is bounded by fp32 accumulation order.
constexpr double kBf16MaxRelRms = 1e-5;
constexpr double kBf16XMaxRelRms = 5e-3;
constexpr double kF32Tf32MaxRelRms = 2e-3;
constexpr double kF32Fp64MaxRelRms = 2e-6;

// y[t, o] in fp64 for the first n_ref tokens.
std::vector<float> reference_f32(const std::vector<float>& w, const std::vector<float>& x, Shape s, int64_t n_ref) {
    std::vector<float> y(size_t(n_ref * s.n_out));
    for (int64_t t = 0; t < n_ref; ++t)
        for (int64_t o = 0; o < s.n_out; ++o) {
            double acc = 0;
            for (int64_t i = 0; i < s.n_in; ++i)
                acc += double(w[size_t(o * s.n_in + i)]) * double(x[size_t(t * s.n_in + i)]);
            y[size_t(t * s.n_out + o)] = float(acc);
        }
    return y;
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
                // A type without an MMQ has no kernel past mmvq's token limit.
                if (!kernels::gpu_has_mmq(type) && n_tokens > 8)
                    continue;
                INFO(std::string(name_of(type)), " ", s.n_in, "->", s.n_out, " tokens ", n_tokens);
                const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), seed++);
                const oracle::Input in[] = {{ggml_of(type), {s.n_in, s.n_out, 1, 1}, q.data()},
                                            {GGML_TYPE_F32, {s.n_in, n_tokens, 1, 1}, x.data()}};
                const std::vector<float> want =
                    oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_mul_mat(ctx, t[0], t[1]); });

                const std::vector<float> got = test::run_matmul(view, x, n_tokens, dev.stream);
                const Err e = compare(got, want);
                summary.add("matmul", type, e);
                CHECK(e.rel_rms <= max_rel_rms(type, n_tokens));
            }
        }
    }

    // IQ1_M's MMQ tile is exact integer arithmetic; one-hot activations are quantized exactly, so every weight of a
    // block reads back (one 128-row tile, eight batches of 32 tokens covering all 256 values). That bounds the tile
    // itself, while the comparison above carries the int8 activation quantization that ggml's fallback does not have.
    // The reference is ggml's CUDA get_rows on the same block: IQ1_M is in ggml-cuda.cu's GGML_OP_GET_ROWS support
    // switch and getrows.cu dequantizes it with dequantize_iq1_m at c59af87cb (any unsupported type aborts there), and
    // the checks below fail if the reference is empty or inert.
    {
        constexpr int64_t n_in = 256, n_out = 128;
        const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(QuantType::IQ1_M), n_out, n_in, 9001);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), dev.stream);
        const kernels::WeightView view{wd.data(), QuantType::IQ1_M, n_in, n_out, q.size() / size_t(n_out)};
        std::vector<int32_t> ids(size_t(n_out), 0);
        for (int32_t r = 0; r < n_out; ++r)
            ids[size_t(r)] = r;
        const oracle::Input rows_in[] = {{ggml_of(QuantType::IQ1_M), {n_in, n_out, 1, 1}, q.data()},
                                         {GGML_TYPE_I32, {n_out, 1, 1, 1}, ids.data()}};
        const std::vector<float> dec =
            oracle::run(rows_in, [](ggml_context* ctx, auto t) { return ggml_get_rows(ctx, t[0], t[1]); });
        REQUIRE(dec.size() == size_t(n_out * n_in));
        REQUIRE(std::all_of(dec.begin(), dec.end(), [](float v) { return std::isfinite(v); }));
        REQUIRE(std::any_of(dec.begin(), dec.end(), [](float v) { return v != 0.0f; }));
        double max_abs = 0;
        for (int64_t b = 0; b < 8; ++b) {
            std::vector<float> x(size_t(32 * n_in), 0.0f);
            for (int64_t t = 0; t < 32; ++t)
                x[size_t(t * n_in + 32 * b + t)] = 1.0f;
            const std::vector<float> got = test::run_matmul(view, x, 32, dev.stream);
            for (int64_t t = 0; t < 32; ++t)
                for (int64_t o = 0; o < n_out; ++o)
                    max_abs = std::max(
                        max_abs, double(std::abs(got[size_t(t * n_out + o)] - dec[size_t(o * n_in + 32 * b + t)])));
        }
        std::printf("IQ1_M one-hot tile exactness: max abs %.3e\n", max_abs);
        CHECK(max_abs <= 1e-6);
    }
    summary.print();
}

// The gate shapes at the reference model's per-rank types (trunk and MTP block), at the decode and verify
// token counts that take the mmvq path.
struct GateShape {
    QuantType type;
    int64_t n_in, n_out;
};
constexpr GateShape kGateShapes[] = {
    {QuantType::Q8_0, 256, 8192},    {QuantType::Q8_0, 8192, 260},  {QuantType::Q8_0, 2048, 6144},
    {QuantType::Q8_0, 2048, 2048},   {QuantType::Q8_0, 2048, 32},   {QuantType::Q8_0, 2048, 4096},
    {QuantType::Q8_0, 2048, 256},    {QuantType::Q8_0, 256, 2048},  {QuantType::Q6_K, 2048, 124160},
    {QuantType::Q5_K, 8192, 260},    {QuantType::Q5_K, 256, 8192},  {QuantType::Q5_K, 2048, 4096},
    {QuantType::Q5_K, 4096, 2048},   {QuantType::Q4_K, 2048, 512},
};

TEST_CASE("matmul matches ggml on the dense decode shapes") {
    Device& dev = device();
    Summary summary;
    uint64_t seed = 5000;
    for (const GateShape& s : kGateShapes) {
        const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(s.type), s.n_out, s.n_in, seed++);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), dev.stream);
        const kernels::WeightView view{wd.data(), s.type, s.n_in, s.n_out, q.size() / size_t(s.n_out)};
        for (const int64_t n_tokens : {1, 2, 4}) {
            INFO(std::string(name_of(s.type)), " ", s.n_in, "->", s.n_out, " tokens ", n_tokens);
            const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), seed++);
            const oracle::Input in[] = {{ggml_of(s.type), {s.n_in, s.n_out, 1, 1}, q.data()},
                                        {GGML_TYPE_F32, {s.n_in, n_tokens, 1, 1}, x.data()}};
            const std::vector<float> want =
                oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_mul_mat(ctx, t[0], t[1]); });
            const std::vector<float> got = test::run_matmul(view, x, n_tokens, dev.stream);
            const Err e = compare(got, want);
            summary.add("matmul", s.type, e);
            CHECK(e.rel_rms <= kMaxRelRms);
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
                // A type without an MMQ has no bank kernel past mmvq's token limit.
                if (!kernels::gpu_has_mmq(type) && n_tokens > 8)
                    continue;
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
                CHECK(e.rel_rms <= max_rel_rms(type, n_tokens));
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
                    CHECK(e_skip.rel_rms <= max_rel_rms(type, n_tokens));
                }
            }
        }
    }
    summary.print();
}

// The float expert banks. BF16 is what UD-Q8_K_XL's MTP block carries; F32 and F16 go through the same routed
// kernel. ggml's mul_mat_id takes mmf (which rounds x to the weight's type) or its sorted cuBLAS fallback (also
// rounded x), so the comparison to ggml uses the dense BF16 bound; against an fp64 reference with the stored weights
// widened exactly, the kernel is bounded by its fp32 accumulation.
TEST_CASE("matmul_ids matches ggml mul_mat_id for float banks") {
    Device& dev = device();
    Summary summary;
    uint64_t seed = 3000;
    std::mt19937 rng(9);
    for (const QuantType type : {QuantType::BF16, QuantType::F16, QuantType::F32}) {
        const double max_rel = type == QuantType::BF16 ? kBf16XMaxRelRms : 2e-3;
        const bool f32 = type == QuantType::F32;
        const auto decode = [&](const std::vector<uint8_t>& q, size_t i) {
            if (f32)
                return double(reinterpret_cast<const float*>(q.data())[i]);
            const uint16_t h = reinterpret_cast<const uint16_t*>(q.data())[i];
            if (type == QuantType::BF16)
                return double(test::from_bf16(h));
            return double(__half2float(*reinterpret_cast<const __half*>(&h)));
        };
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
                if (n_tokens > 512)
                    continue;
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
                summary.add("matmul_ids float", type, e);
                CHECK(e.rel_rms <= max_rel);
                CHECK(got_pinned == got);

                // The first token through every route in fp64: the kernel's own error, without ggml's x rounding.
                if (n_tokens == 1) {
                    std::vector<float> ref(size_t(kRoutes * s.n_out));
                    for (int r = 0; r < kRoutes; ++r)
                        for (int64_t o = 0; o < s.n_out; ++o) {
                            double acc = 0.0;
                            for (int64_t i = 0; i < s.n_in; ++i)
                                acc += decode(q, size_t((ids[size_t(r)] * s.n_out + o) * s.n_in + i)) *
                                       double(x[size_t(i)]);
                            ref[size_t(r * s.n_out + o)] = float(acc);
                        }
                    const Err e_fp64 =
                        compare(std::vector<float>(got.begin(), got.begin() + std::ptrdiff_t(ref.size())), ref);
                    summary.add("matmul_ids fp64", type, e_fp64);
                    CHECK(e_fp64.rel_rms <= 1e-5);
                }
            }

            // Routes with a negative id are skipped, the rest still match ggml.
            const std::vector<float> x = test::random_floats(size_t(8 * s.n_in), seed++);
            const std::vector<int32_t> ids = test::random_ids(8, kExperts, kRoutes, rng);
            std::vector<int32_t> ids_skip = ids;
            for (size_t r = 0; r < ids_skip.size(); r += 3)
                ids_skip[r] = -1;
            const oracle::Input in[] = {{ggml_of(type), {s.n_in, s.n_out, kExperts, 1}, q.data()},
                                        {GGML_TYPE_F32, {s.n_in, 1, 8, 1}, x.data()},
                                        {GGML_TYPE_I32, {kRoutes, 8, 1, 1}, ids.data()}};
            const std::vector<float> want =
                oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_mul_mat_id(ctx, t[0], t[1], t[2]); });
            const std::vector<float> got_skip =
                test::run_matmul_ids(view, x, ids_skip, 8, kRoutes, dev.stream, test::kSentinel);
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
            summary.add("matmul_ids-1 float", type, e_skip);
            CHECK(e_skip.rel_rms <= max_rel);
        }
    }
    summary.print();
}

TEST_CASE("float matmul matches ggml mul_mat") {
    Device& dev = device();
    Summary summary;
    uint64_t seed = 2000;
    for (const FloatCase c : kFloatCases) {
        const Shape s = c.shape;
        const std::vector<float> wf = test::random_floats(size_t(s.n_in * s.n_out), seed++);
        const std::vector<uint16_t> wb = test::to_bf16(wf);
        const bool f32 = c.type == QuantType::F32;
        const void* host = f32 ? static_cast<const void*>(wf.data()) : static_cast<const void*>(wb.data());
        const size_t row_bytes = size_t(s.n_in) * (f32 ? 4 : 2);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, row_bytes * size_t(s.n_out)));
        gpu::copy_async(wd.data(), host, wd.bytes(), dev.stream);
        const kernels::WeightView view{wd.data(), c.type, s.n_in, s.n_out, row_bytes};

        for (const int64_t n_tokens : kFloatTokens) {
            INFO(std::string(name_of(c.type)), " ", s.n_in, "->", s.n_out, " tokens ", n_tokens);
            const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), seed++);
            const oracle::Input in[] = {{ggml_of(c.type), {s.n_in, s.n_out, 1, 1}, host},
                                        {GGML_TYPE_F32, {s.n_in, n_tokens, 1, 1}, x.data()}};
            const std::vector<float> want =
                oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_mul_mat(ctx, t[0], t[1]); });
            const std::vector<float> got = test::run_matmul(view, x, n_tokens, dev.stream);
            const Err e = compare(got, want);
            if (ggml_runs_same_kernel(c.type, n_tokens)) {
                summary.add("matmul same", c.type, e);
                CHECK(e.rel_rms == 0);
                CHECK(e.max_abs == 0);
            } else if (!f32 && !bf16_keeps_x_fp32(s, n_tokens)) {
                summary.add("matmul cuBLAS", c.type, e);
                CHECK(e.rel_rms <= kBf16MaxRelRms);
            } else if (!f32) {
                // Ours keeps x in fp32 (the multi-row mmvf), ggml's cuBLAS path rounds it to bf16: ours must be the
                // more accurate of the two against fp64.
                summary.add("matmul bf16 x", c.type, e);
                CHECK(e.rel_rms <= kBf16XMaxRelRms);
                std::vector<float> wv(wb.size());
                for (size_t i = 0; i < wb.size(); ++i)
                    wv[i] = test::from_bf16(wb[i]);
                const std::vector<float> ref = reference_f32(wv, x, s, n_tokens);
                const Err e_ours = compare(got, ref);
                const Err e_ggml = compare(want, ref);
                summary.add("ours-fp64", c.type, e_ours);
                summary.add("ggml-fp64", c.type, e_ggml);
                CHECK(e_ours.rel_rms <= kF32Fp64MaxRelRms);
                CHECK(e_ours.rel_rms < e_ggml.rel_rms);
            } else {
                summary.add("matmul TF32", c.type, e);
                CHECK(e.rel_rms <= kF32Tf32MaxRelRms);
                // Ours stays at fp32 accuracy; ggml's TF32 result is the less accurate of the two.
                const int64_t n_ref = std::min<int64_t>(n_tokens, 64);
                const std::vector<float> ref = reference_f32(wf, x, s, n_ref);
                const Err e_ours =
                    compare(std::vector<float>(got.begin(), got.begin() + std::ptrdiff_t(ref.size())), ref);
                const Err e_ggml =
                    compare(std::vector<float>(want.begin(), want.begin() + std::ptrdiff_t(ref.size())), ref);
                summary.add("ours-fp64", c.type, e_ours);
                summary.add("ggml-fp64", c.type, e_ggml);
                CHECK(e_ours.rel_rms <= kF32Fp64MaxRelRms);
                CHECK(e_ours.rel_rms < e_ggml.rel_rms);
            }
        }
    }
    summary.print();
}

TEST_CASE("get_rows matches ggml get_rows, from VRAM and pinned host memory") {
    Device& dev = device();
    struct Table {
        QuantType type;
        int64_t n_cols, n_rows;
    };
    // The token embedding (IQ4_NL, rows of 2048) and PLE rows (Q8_0, rows of 128), Q8_0 with long rows, a BF16
    // table (the engram graft, rows of 2048), Q5_K/Q6_K token embeddings (2048) and Q5_0/Q5_1 PLE tables (128).
    constexpr Table kTables[] = {{QuantType::IQ4_NL, 2048, 3000}, {QuantType::Q8_0, 128, 20000},
                                 {QuantType::Q8_0, 2048, 3000},   {QuantType::BF16, 2048, 3000},
                                 {QuantType::Q5_K, 2048, 3000},   {QuantType::Q6_K, 2048, 3000},
                                 {QuantType::Q5_0, 128, 20000},   {QuantType::Q5_1, 128, 20000}};
    std::mt19937 rng(11);
    uint64_t seed = 3000;
    for (const Table tb : kTables) {
        const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(tb.type), tb.n_rows, tb.n_cols, seed++);
        const uint64_t row_bytes = q.size() / size_t(tb.n_rows);
        gpu::DeviceBuffer vram = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::PinnedBuffer pinned = must(gpu::PinnedBuffer::create(q.size()));
        gpu::copy_async(vram.data(), q.data(), q.size(), dev.stream);
        std::memcpy(pinned.host(), q.data(), q.size());

        for (const int64_t n_ids : {int64_t(1), int64_t(7), int64_t(16), int64_t(512), int64_t(4096)}) {
            INFO(std::string(name_of(tb.type)), " rows of ", tb.n_cols, ", ", n_ids, " ids");
            // Random rows with repeats, and the first and last row.
            std::uniform_int_distribution<int32_t> row(0, int32_t(tb.n_rows - 1));
            std::vector<int32_t> ids(static_cast<size_t>(n_ids));
            for (int32_t& id : ids)
                id = row(rng);
            ids[0] = int32_t(tb.n_rows - 1);
            if (n_ids > 2) {
                ids[1] = 0;
                ids[2] = ids[size_t(n_ids) - 1];
            }
            const oracle::Input in[] = {{ggml_of(tb.type), {tb.n_cols, tb.n_rows, 1, 1}, q.data()},
                                        {GGML_TYPE_I32, {n_ids, 1, 1, 1}, ids.data()}};
            const std::vector<float> want =
                oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_get_rows(ctx, t[0], t[1]); });

            gpu::DeviceBuffer ids_d = must(gpu::DeviceBuffer::create(0, ids.size() * sizeof(int32_t)));
            gpu::DeviceBuffer out = must(gpu::DeviceBuffer::create(0, size_t(n_ids * tb.n_cols) * sizeof(float)));
            gpu::copy_async(ids_d.data(), ids.data(), ids.size() * sizeof(int32_t), dev.stream);
            for (const void* table :
                 {static_cast<const void*>(vram.data()), static_cast<const void*>(pinned.device_ptr())}) {
                gpu::memset_async(out.data(), 0xff, out.bytes(), dev.stream);
                kernels::get_rows(tb.type, table, row_bytes, tb.n_cols, test::as<int32_t>(ids_d.data()), n_ids,
                                  test::as<float>(out.data()), dev.stream.get());
                std::vector<float> got(size_t(n_ids * tb.n_cols));
                gpu::copy_async(got.data(), out.data(), got.size() * sizeof(float), dev.stream);
                dev.stream.sync();
                CHECK(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0);
            }
        }
    }
}
