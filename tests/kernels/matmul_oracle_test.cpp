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
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <doctest.h>
#include <format>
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

// FP4 against the exact dequantized-weight fp64 reference: q8_1 activation error.
constexpr double kFp4VsExactRelRms = 5e-3;
constexpr double kFp4VsExactMaxAbs = 2.5e-1;
// Against ggml, which runs the same q8_1 math: ~2.2e-4 where one side takes few-row MMQ and the other mmvq or MMQ.
constexpr double kFp4VsGgmlRelRms = 5e-4;

// The quant matmuls' bound against ggml. Up to mmvq's limit both sides run mmvq unless automoe takes its few-row MMQ
// (for types where ggml has no few-row kernel: Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, IQ3_XXS, IQ2_*, IQ1_*). There, dense
// n_in >= 2048 at 4..8 tokens compares few-row MMQ against ggml's mmvq (~2e-4 to ~5.5e-4 from activation scale/sum
// precision). Past mmvq's limit up to 24 tokens: Q2_K's few-row MMQ is exact while ggml's MMQ re-quantizes weights to
// Q8_0 (~5e-3); IQ1_S's few-row MMQ keeps d1q/delta in fp32 while ggml's MMQ rounds x_ds to half2 (~4e-4). Past 8
// tokens, IQ1_M has no ggml MMQ so ggml falls back to dequant+cuBLAS (~4e-3 from int8 activation quantization).
double max_rel_rms(QuantType type, int64_t n_tokens, int64_t n_in = 0) {
    if (type == QuantType::MXFP4 || type == QuantType::NVFP4)
        return kFp4VsGgmlRelRms;
    if (type == QuantType::IQ1_M && n_tokens > 8)
        return 6e-3;
    if (type == QuantType::Q2_K && n_tokens >= 8 && n_tokens <= 24)
        return 6e-3;
    if (type == QuantType::IQ1_S && n_tokens >= 4 && n_tokens <= 24)
        return 5e-4;
    const bool ours_only_few = type == QuantType::Q4_0 || type == QuantType::Q4_1 || type == QuantType::Q5_0 ||
                               type == QuantType::Q5_1 || type == QuantType::Q2_K || type == QuantType::IQ3_XXS ||
                               type == QuantType::IQ2_XXS || type == QuantType::IQ2_XS || type == QuantType::IQ2_S ||
                               type == QuantType::IQ1_M || type == QuantType::Q1_0 || type == QuantType::Q2_0;
    if (ours_only_few && n_in >= 2048 && n_tokens >= 4 && n_tokens <= 8)
        return 6e-4;
    return kMaxRelRms;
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
    const float one = 1.0f;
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
                                            {GGML_TYPE_F32, {s.n_in, n_tokens, 1, 1}, x.data()},
                                            {GGML_TYPE_F32, {1, 1, 1, 1}, &one}};
                const std::vector<float> want =
                    type == QuantType::NVFP4
                        ? oracle::run(in, [](ggml_context* ctx,
                                             auto t) { return ggml_mul_mat_ext(ctx, t[0], t[1], t[2], nullptr); })
                        : oracle::run(std::span<const oracle::Input>(in, 2),
                                      [](ggml_context* ctx, auto t) { return ggml_mul_mat(ctx, t[0], t[1]); });

                const std::vector<float> got = test::run_matmul(view, x, n_tokens, dev.stream);
                const Err e = compare(got, want);
                summary.add("matmul", type, e);
                CHECK(e.rel_rms <= max_rel_rms(type, n_tokens, s.n_in));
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
    {QuantType::Q8_0, 256, 8192},  {QuantType::Q8_0, 8192, 260}, {QuantType::Q8_0, 2048, 6144},
    {QuantType::Q8_0, 2048, 2048}, {QuantType::Q8_0, 2048, 32},  {QuantType::Q8_0, 2048, 4096},
    {QuantType::Q8_0, 2048, 256},  {QuantType::Q8_0, 256, 2048}, {QuantType::Q6_K, 2048, 124160},
    {QuantType::Q5_K, 8192, 260},  {QuantType::Q5_K, 256, 8192}, {QuantType::Q5_K, 2048, 4096},
    {QuantType::Q5_K, 4096, 2048}, {QuantType::Q4_K, 2048, 512},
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
    const std::vector<float> ones(size_t(kExperts), 1.0f);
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
                                            {GGML_TYPE_I32, {kRoutes, n_tokens, 1, 1}, ids.data()},
                                            {GGML_TYPE_F32, {kExperts, 1, 1, 1}, ones.data()}};
                const std::vector<float> want =
                    type == QuantType::NVFP4
                        ? oracle::run(in,
                                      [](ggml_context* ctx, auto t) {
                                          return ggml_mul_mat_id_ext(ctx, t[0], t[1], t[2], t[3], nullptr);
                                      })
                        : oracle::run(std::span<const oracle::Input>(in, 3),
                                      [](ggml_context* ctx, auto t) { return ggml_mul_mat_id(ctx, t[0], t[1], t[2]); });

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

// Native MXFP4: against ggml's dequantized fp64 reference (exact decode) on small and large batches, and against
// ggml's CUDA mul_mat/mul_mat_id (q8_1 activations) on both the route-major and grouped routed paths.
TEST_CASE("MXFP4 matmul and matmul_ids match ggml dequantized fp64 and ggml CUDA") {
    Device& dev = device();
    Summary summary;
    const ggml_type_traits* traits = ggml_get_type_traits(GGML_TYPE_MXFP4);
    REQUIRE(traits != nullptr);
    REQUIRE(traits->to_float != nullptr);
    uint64_t seed = 11000;
    std::mt19937 rng(21);

    struct MShape {
        int64_t n_in, n_out;
    };
    constexpr MShape kShapes[] = {{768, 128}, {704, 257}, {1024, 512}};

    for (const MShape s : kShapes) {
        const std::vector<uint8_t> q = oracle::random_quantized(GGML_TYPE_MXFP4, s.n_out, s.n_in, seed++);
        const uint64_t row_bytes = q.size() / size_t(s.n_out);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), dev.stream);
        const kernels::WeightView view{wd.data(), QuantType::MXFP4, s.n_in, s.n_out, row_bytes};

        std::vector<float> deq(static_cast<size_t>(s.n_out * s.n_in));
        for (int64_t r = 0; r < s.n_out; ++r)
            traits->to_float(q.data() + size_t(r) * size_t(row_bytes), deq.data() + size_t(r * s.n_in), s.n_in);

        for (const int64_t n_tokens : {1, 4, 8, 9, 16, 32}) {
            INFO("dense ", s.n_in, "->", s.n_out, " tokens ", n_tokens);
            const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), seed++);
            const std::vector<float> got = test::run_matmul(view, x, n_tokens, dev.stream);
            std::vector<float> ref(size_t(n_tokens * s.n_out));
            for (int64_t t = 0; t < n_tokens; ++t)
                for (int64_t o = 0; o < s.n_out; ++o) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < s.n_in; ++i)
                        acc += double(deq[size_t(o * s.n_in + i)]) * double(x[size_t(t * s.n_in + i)]);
                    ref[size_t(t * s.n_out + o)] = float(acc);
                }
            const Err e = compare(got, ref);
            summary.add("mxfp4", QuantType::MXFP4, e);
            CHECK(e.rel_rms <= kFp4VsExactRelRms);
            CHECK(e.max_abs <= kFp4VsExactMaxAbs);

            const oracle::Input in[] = {{GGML_TYPE_MXFP4, {s.n_in, s.n_out, 1, 1}, q.data()},
                                        {GGML_TYPE_F32, {s.n_in, n_tokens, 1, 1}, x.data()}};
            const std::vector<float> oracle_out =
                oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_mul_mat(ctx, t[0], t[1]); });
            const Err eo = compare(got, oracle_out);
            summary.add("mxfp4_ggml", QuantType::MXFP4, eo);
            CHECK(eo.rel_rms <= kFp4VsGgmlRelRms);
        }
    }

    constexpr int64_t kMat = 32;
    constexpr int kRoutes = 4;
    for (const MShape s : {MShape{768, 128}, MShape{704, 257}}) {
        const std::vector<uint8_t> q = oracle::random_quantized(GGML_TYPE_MXFP4, kMat * s.n_out, s.n_in, seed++);
        const size_t matrix_bytes = q.size() / size_t(kMat);
        const uint64_t row_bytes = matrix_bytes / size_t(s.n_out);
        gpu::DeviceBuffer vram = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::PinnedBuffer pinned = must(gpu::PinnedBuffer::create(q.size()));
        gpu::copy_async(vram.data(), q.data(), q.size(), dev.stream);
        std::memcpy(pinned.host(), q.data(), q.size());
        kernels::BankView view{vram.data(), QuantType::MXFP4, s.n_in, s.n_out, row_bytes, matrix_bytes, kMat};
        kernels::BankView view_pinned = view;
        view_pinned.data = pinned.device_ptr();

        std::vector<float> deq_row(static_cast<size_t>(s.n_in));
        for (const int64_t n_tokens : {1, 8, 16, 17, 64}) {
            INFO("routed ", s.n_in, "->", s.n_out, " tokens ", n_tokens);
            const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), seed++);
            const std::vector<int32_t> ids = test::random_ids(n_tokens, kMat, kRoutes, rng);
            const std::vector<float> got = test::run_matmul_ids(view, x, ids, n_tokens, kRoutes, dev.stream);
            const std::vector<float> got_pinned =
                test::run_matmul_ids(view_pinned, x, ids, n_tokens, kRoutes, dev.stream);
            CHECK(got_pinned == got);

            std::vector<float> ref(got.size(), 0.0f);
            for (int64_t t = 0; t < n_tokens; ++t)
                for (int j = 0; j < kRoutes; ++j) {
                    const int32_t e = ids[size_t(t * kRoutes + j)];
                    const size_t out_row = size_t(t * kRoutes + j) * size_t(s.n_out);
                    for (int64_t o = 0; o < s.n_out; ++o) {
                        traits->to_float(q.data() + size_t(e) * matrix_bytes + size_t(o) * size_t(row_bytes),
                                         deq_row.data(), s.n_in);
                        double acc = 0.0;
                        for (int64_t i = 0; i < s.n_in; ++i)
                            acc += double(deq_row[size_t(i)]) * double(x[size_t(t * s.n_in + i)]);
                        ref[out_row + size_t(o)] = float(acc);
                    }
                }
            const Err e = compare(got, ref);
            summary.add("mxfp4_ids", QuantType::MXFP4, e);
            CHECK(e.rel_rms <= kFp4VsExactRelRms);
            CHECK(e.max_abs <= kFp4VsExactMaxAbs);

            const oracle::Input in[] = {{GGML_TYPE_MXFP4, {s.n_in, s.n_out, kMat, 1}, q.data()},
                                        {GGML_TYPE_F32, {s.n_in, 1, n_tokens, 1}, x.data()},
                                        {GGML_TYPE_I32, {kRoutes, n_tokens, 1, 1}, ids.data()}};
            const std::vector<float> oracle_out =
                oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_mul_mat_id(ctx, t[0], t[1], t[2]); });
            const Err eo = compare(got, oracle_out);
            summary.add("mxfp4_ids_ggml", QuantType::MXFP4, eo);
            CHECK(eo.rel_rms <= kFp4VsGgmlRelRms);
        }
    }
    summary.print();
}

// Native NVFP4: against ggml's dequantized fp64 reference (exact decode) on small and large batches, and against
// ggml's CUDA mul_mat_ext/mul_mat_id_ext on dense and routed calls.
TEST_CASE("NVFP4 matmul and matmul_ids match ggml dequantized fp64 and ggml CUDA") {
    Device& dev = device();
    Summary summary;
    const ggml_type_traits* traits = ggml_get_type_traits(GGML_TYPE_NVFP4);
    REQUIRE(traits != nullptr);
    REQUIRE(traits->to_float != nullptr);
    uint64_t seed = 21000;
    std::mt19937 rng(31);
    const float one = 1.0f;

    struct MShape {
        int64_t n_in, n_out;
    };
    constexpr MShape kShapes[] = {{768, 128}, {704, 257}, {1024, 512}};

    for (const MShape s : kShapes) {
        const std::vector<uint8_t> q = oracle::random_quantized(GGML_TYPE_NVFP4, s.n_out, s.n_in, seed++);
        const uint64_t row_bytes = q.size() / size_t(s.n_out);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), dev.stream);
        const kernels::WeightView view{wd.data(), QuantType::NVFP4, s.n_in, s.n_out, row_bytes};

        std::vector<float> deq(static_cast<size_t>(s.n_out * s.n_in));
        for (int64_t r = 0; r < s.n_out; ++r)
            traits->to_float(q.data() + size_t(r) * size_t(row_bytes), deq.data() + size_t(r * s.n_in), s.n_in);

        for (const int64_t n_tokens : {1, 4, 8, 9, 16, 32}) {
            INFO("dense ", s.n_in, "->", s.n_out, " tokens ", n_tokens);
            const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), seed++);
            const std::vector<float> got = test::run_matmul(view, x, n_tokens, dev.stream);
            std::vector<float> ref(size_t(n_tokens * s.n_out));
            for (int64_t t = 0; t < n_tokens; ++t)
                for (int64_t o = 0; o < s.n_out; ++o) {
                    double acc = 0.0;
                    for (int64_t i = 0; i < s.n_in; ++i)
                        acc += double(deq[size_t(o * s.n_in + i)]) * double(x[size_t(t * s.n_in + i)]);
                    ref[size_t(t * s.n_out + o)] = float(acc);
                }
            const Err e = compare(got, ref);
            summary.add("nvfp4", QuantType::NVFP4, e);
            CHECK(e.rel_rms <= kFp4VsExactRelRms);
            CHECK(e.max_abs <= kFp4VsExactMaxAbs);

            const oracle::Input in[] = {{GGML_TYPE_NVFP4, {s.n_in, s.n_out, 1, 1}, q.data()},
                                        {GGML_TYPE_F32, {s.n_in, n_tokens, 1, 1}, x.data()},
                                        {GGML_TYPE_F32, {1, 1, 1, 1}, &one}};
            const std::vector<float> oracle_out = oracle::run(
                in, [](ggml_context* ctx, auto t) { return ggml_mul_mat_ext(ctx, t[0], t[1], t[2], nullptr); });
            const Err eo = compare(got, oracle_out);
            summary.add("nvfp4_ggml", QuantType::NVFP4, eo);
            CHECK(eo.rel_rms <= kFp4VsGgmlRelRms);
        }
    }

    constexpr int64_t kMat = 32;
    constexpr int kRoutes = 4;
    const std::vector<float> ones(size_t(kMat), 1.0f);
    for (const MShape s : {MShape{768, 128}, MShape{704, 257}}) {
        const std::vector<uint8_t> q = oracle::random_quantized(GGML_TYPE_NVFP4, kMat * s.n_out, s.n_in, seed++);
        const size_t matrix_bytes = q.size() / size_t(kMat);
        const uint64_t row_bytes = matrix_bytes / size_t(s.n_out);
        gpu::DeviceBuffer vram = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::PinnedBuffer pinned = must(gpu::PinnedBuffer::create(q.size()));
        gpu::copy_async(vram.data(), q.data(), q.size(), dev.stream);
        std::memcpy(pinned.host(), q.data(), q.size());
        kernels::BankView view{vram.data(), QuantType::NVFP4, s.n_in, s.n_out, row_bytes, matrix_bytes, kMat};
        kernels::BankView view_pinned = view;
        view_pinned.data = pinned.device_ptr();

        std::vector<float> deq_row(static_cast<size_t>(s.n_in));
        for (const int64_t n_tokens : {1, 8, 16, 17, 64}) {
            INFO("routed ", s.n_in, "->", s.n_out, " tokens ", n_tokens);
            const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), seed++);
            const std::vector<int32_t> ids = test::random_ids(n_tokens, kMat, kRoutes, rng);
            const std::vector<float> got = test::run_matmul_ids(view, x, ids, n_tokens, kRoutes, dev.stream);
            const std::vector<float> got_pinned =
                test::run_matmul_ids(view_pinned, x, ids, n_tokens, kRoutes, dev.stream);
            CHECK(got_pinned == got);

            std::vector<float> ref(got.size(), 0.0f);
            for (int64_t t = 0; t < n_tokens; ++t)
                for (int j = 0; j < kRoutes; ++j) {
                    const int32_t e = ids[size_t(t * kRoutes + j)];
                    const size_t out_row = size_t(t * kRoutes + j) * size_t(s.n_out);
                    for (int64_t o = 0; o < s.n_out; ++o) {
                        traits->to_float(q.data() + size_t(e) * matrix_bytes + size_t(o) * size_t(row_bytes),
                                         deq_row.data(), s.n_in);
                        double acc = 0.0;
                        for (int64_t i = 0; i < s.n_in; ++i)
                            acc += double(deq_row[size_t(i)]) * double(x[size_t(t * s.n_in + i)]);
                        ref[out_row + size_t(o)] = float(acc);
                    }
                }
            const Err e = compare(got, ref);
            summary.add("nvfp4_ids", QuantType::NVFP4, e);
            CHECK(e.rel_rms <= kFp4VsExactRelRms);
            CHECK(e.max_abs <= kFp4VsExactMaxAbs);

            const oracle::Input in[] = {{GGML_TYPE_NVFP4, {s.n_in, s.n_out, kMat, 1}, q.data()},
                                        {GGML_TYPE_F32, {s.n_in, 1, n_tokens, 1}, x.data()},
                                        {GGML_TYPE_I32, {kRoutes, n_tokens, 1, 1}, ids.data()},
                                        {GGML_TYPE_F32, {kMat, 1, 1, 1}, ones.data()}};
            const std::vector<float> oracle_out = oracle::run(in, [](ggml_context* ctx, auto t) {
                return ggml_mul_mat_id_ext(ctx, t[0], t[1], t[2], t[3], nullptr);
            });
            const Err eo = compare(got, oracle_out);
            summary.add("nvfp4_ids_ggml", QuantType::NVFP4, eo);
            CHECK(eo.rel_rms <= kFp4VsGgmlRelRms);
        }
    }

    // Verify non-unit per-tensor WeightView::scale and per-expert BankView::scales (+ remapped scale_ids).
    {
        constexpr int64_t n_in = 768, n_out = 128, kE = 16;
        constexpr int kR = 4;
        const std::vector<uint8_t> q = oracle::random_quantized(GGML_TYPE_NVFP4, n_out, n_in, seed++);
        const uint64_t rb = q.size() / size_t(n_out);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), dev.stream);
        const float w_scale = 0.0375f;
        const kernels::WeightView view{wd.data(), QuantType::NVFP4, n_in, n_out, rb, w_scale};
        for (const int64_t nt : {1, 4, 16, 80}) {
            const std::vector<float> x = test::random_floats(size_t(nt * n_in), seed++);
            const std::vector<float> got = test::run_matmul(view, x, nt, dev.stream);
            const oracle::Input in[] = {{GGML_TYPE_NVFP4, {n_in, n_out, 1, 1}, q.data()},
                                        {GGML_TYPE_F32, {n_in, nt, 1, 1}, x.data()},
                                        {GGML_TYPE_F32, {1, 1, 1, 1}, &w_scale}};
            const std::vector<float> oracle_out = oracle::run(
                in, [](ggml_context* ctx, auto t) { return ggml_mul_mat_ext(ctx, t[0], t[1], t[2], nullptr); });
            CHECK(compare(got, oracle_out).rel_rms <= kFp4VsGgmlRelRms);
        }

        const std::vector<uint8_t> qb = oracle::random_quantized(GGML_TYPE_NVFP4, kE * n_out, n_in, seed++);
        const size_t mb = qb.size() / size_t(kE);
        std::vector<float> e_scales(kE);
        for (int64_t e = 0; e < kE; ++e)
            e_scales[size_t(e)] = 0.01f * float(e + 1);
        gpu::DeviceBuffer bd = must(gpu::DeviceBuffer::create(0, qb.size()));
        gpu::DeviceBuffer sd = must(gpu::DeviceBuffer::create(0, e_scales.size() * sizeof(float)));
        gpu::copy_async(bd.data(), qb.data(), qb.size(), dev.stream);
        gpu::copy_async(sd.data(), e_scales.data(), sd.bytes(), dev.stream);
        kernels::BankView bview{bd.data(),
                                QuantType::NVFP4,
                                n_in,
                                n_out,
                                mb / size_t(n_out),
                                mb,
                                kE,
                                nullptr,
                                static_cast<const float*>(sd.data())};
        for (const int64_t nt : {1, 8, 48}) {
            const std::vector<float> x = test::random_floats(size_t(nt * n_in), seed++);
            const std::vector<int32_t> ids = test::random_ids(nt, kE, kR, rng);
            const std::vector<float> got = test::run_matmul_ids(bview, x, ids, nt, kR, dev.stream);
            const oracle::Input in[] = {{GGML_TYPE_NVFP4, {n_in, n_out, kE, 1}, qb.data()},
                                        {GGML_TYPE_F32, {n_in, 1, nt, 1}, x.data()},
                                        {GGML_TYPE_I32, {kR, nt, 1, 1}, ids.data()},
                                        {GGML_TYPE_F32, {kE, 1, 1, 1}, e_scales.data()}};
            const std::vector<float> oracle_out = oracle::run(in, [](ggml_context* ctx, auto t) {
                return ggml_mul_mat_id_ext(ctx, t[0], t[1], t[2], t[3], nullptr);
            });
            CHECK(compare(got, oracle_out).rel_rms <= kFp4VsGgmlRelRms);
        }
    }
    summary.print();
}

namespace {

// Rows that are a whole number of blocks but not of 256 values (704 and 2112, an expert and a dense down projection
// width), and a multiple of 256 that is not a power of two. MMQ reads each row 256 values at a time,
// so it reads up to kernels::matmul_tail_bytes() past the last row against zero activations: here exactly that many
// zero bytes follow each matrix and every other byte around the weights, and the whole workspace, is 0xff (NaN as
// fp16 scales), so a read past the tail or of an unwritten activation byte poisons the result.
// Tokens of one batch at very different magnitudes, plus one with a single huge value. FP4 scales have a narrow range,
// so uniform [-1, 1) activations alone would miss a token whose scales underflow or saturate.
constexpr float kTokenMagnitudes[] = {1.0f, 1e-1f, 3e-2f, 1e-2f, 3e-3f, 1e-4f, 1e-8f, 1e2f, 1e4f, 1e8f};
constexpr int64_t kMagnitudeTokens = 32;

std::vector<float> mixed_magnitude_floats(int64_t n_in, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x(size_t(kMagnitudeTokens * n_in));
    for (int64_t t = 0; t < kMagnitudeTokens; ++t)
        for (int64_t i = 0; i < n_in; ++i)
            x[size_t(t * n_in + i)] = dist(rng) * kTokenMagnitudes[size_t(t) % std::size(kTokenMagnitudes)];
    // The last two tokens: all zero, and an activation outlier 1000 times the rest.
    std::fill(x.end() - 2 * n_in, x.end() - n_in, 0.0f);
    for (int64_t i = 0; i < n_in; ++i)
        x[size_t((kMagnitudeTokens - 1) * n_in + i)] = dist(rng);
    x[size_t((kMagnitudeTokens - 1) * n_in + 5)] = 1000.0f;
    return x;
}

double rel_rms_of(const float* got, const float* want, int64_t n) {
    double err = 0.0, ref = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        err += (double(got[i]) - double(want[i])) * (double(got[i]) - double(want[i]));
        ref += double(want[i]) * double(want[i]);
    }
    return ref == 0.0 ? (err == 0.0 ? 0.0 : 1.0) : std::sqrt(err / ref);
}

// Each token is checked on its own: a pooled error would only see the largest ones.
TEST_CASE("FP4 matmul and matmul_ids keep their precision at any token magnitude") {
    Device& dev = device();
    std::mt19937 rng(5);
    constexpr int64_t n_in = 2048, n_out = 256, n_mat = 16;
    for (const QuantType type : {QuantType::NVFP4, QuantType::MXFP4}) {
        const ggml_type_traits* traits = ggml_get_type_traits(ggml_of(type));
        const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(type), n_mat * n_out, n_in, 78);
        const size_t matrix_bytes = q.size() / size_t(n_mat), row_bytes = matrix_bytes / size_t(n_out);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), dev.stream);
        std::vector<float> w(static_cast<size_t>(n_mat * n_out * n_in));
        for (int64_t r = 0; r < n_mat * n_out; ++r)
            traits->to_float(q.data() + size_t(r) * row_bytes, w.data() + r * n_in, n_in);
        const std::vector<float> x = mixed_magnitude_floats(n_in, 79);
        const auto check = [&](const std::vector<float>& got, int64_t row, int64_t t, int64_t m, bool dense) {
            std::vector<float> want(static_cast<size_t>(n_out));
            for (int64_t o = 0; o < n_out; ++o) {
                double acc = 0.0;
                for (int64_t i = 0; i < n_in; ++i)
                    acc += double(w[size_t((m * n_out + o) * n_in + i)]) * double(x[size_t(t * n_in + i)]);
                want[size_t(o)] = float(acc);
            }
            const double rel = rel_rms_of(got.data() + row * n_out, want.data(), n_out);
            INFO(std::string(name_of(type)), dense ? " dense" : " routed", " token ", t, " rel rms ", rel);
            CHECK(rel <= 1e-2);
        };
        const kernels::WeightView view{wd.data(), type, n_in, n_out, row_bytes};
        const std::vector<float> dense = test::run_matmul(view, x, kMagnitudeTokens, dev.stream);
        const kernels::BankView bank{wd.data(), type, n_in, n_out, row_bytes, matrix_bytes, n_mat};
        const std::vector<int32_t> ids = test::random_ids(kMagnitudeTokens, n_mat, kRoutes, rng);
        const std::vector<float> routed = test::run_matmul_ids(bank, x, ids, kMagnitudeTokens, kRoutes, dev.stream);
        for (int64_t t = 0; t < kMagnitudeTokens; ++t) {
            check(dense, t, t, 0, true);
            for (int j = 0; j < kRoutes; ++j)
                check(routed, t * kRoutes + j, t, ids[size_t(t * kRoutes + j)], false);
        }
    }
}

struct TailCase {
    QuantType type;
    Shape shape;
};
constexpr TailCase kTailDense[] = {
    {QuantType::Q8_0, {704, 2816}}, {QuantType::Q8_0, {2112, 2816}},  {QuantType::Q4_0, {704, 1024}},
    {QuantType::Q4_1, {704, 2816}}, {QuantType::Q4_1, {2816, 704}},   {QuantType::Q4_K, {2816, 2112}},
    {QuantType::Q5_0, {704, 2816}}, {QuantType::Q5_0, {2816, 704}},   {QuantType::Q5_1, {704, 2816}},
    {QuantType::Q5_1, {2816, 704}}, {QuantType::IQ4_NL, {704, 1024}}, {QuantType::MXFP4, {704, 1024}},
    {QuantType::NVFP4, {704, 1024}}};
constexpr TailCase kTailBanks[] = {
    {QuantType::Q8_0, {704, 1024}}, {QuantType::Q4_1, {704, 2816}}, {QuantType::Q4_1, {2816, 704}},
    {QuantType::Q4_K, {2816, 512}}, {QuantType::Q5_0, {704, 2816}}, {QuantType::Q5_0, {2816, 704}},
    {QuantType::Q5_1, {704, 2816}}, {QuantType::Q5_1, {2816, 704}}, {QuantType::IQ4_NL, {704, 1024}},
    {QuantType::MXFP4, {704, 512}}, {QuantType::NVFP4, {704, 512}}};
constexpr int64_t kTailTokens[] = {1, 2, 3, 4, 8, 9, 16, 17, 32, 64, 512, 2048, 4096};
constexpr uint64_t kPoisonBytes = 512;

// One device buffer of 0xff with `bytes` of `src` copied to `offset`, followed by tail zero bytes.
void put_matrix(void* buf, size_t offset, const void* src, size_t bytes, uint64_t tail, const gpu::Stream& stream) {
    gpu::copy_async(static_cast<char*>(buf) + offset, src, bytes, stream);
    if (tail > 0)
        gpu::memset_async(static_cast<char*>(buf) + offset + bytes, 0, tail, stream);
}

std::vector<float> run_poisoned(const kernels::WeightView& w, const std::vector<float>& x, int64_t n_tokens,
                                const gpu::Stream& stream) {
    const size_t ws = kernels::matmul_workspace_bytes(w.type, w.n_in, n_tokens);
    test::MatmulBuffers b = test::matmul_buffers(x.size(), size_t(n_tokens * w.n_out), 0, ws);
    gpu::memset_async(b.ws.data(), 0xff, b.ws.bytes(), stream);
    gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
    kernels::matmul(w, test::as<float>(b.x.data()), test::as<float>(b.y.data()), n_tokens, {b.ws.data(), b.ws.bytes()},
                    stream.get());
    std::vector<float> y(size_t(n_tokens * w.n_out));
    gpu::copy_async(y.data(), b.y.data(), y.size() * sizeof(float), stream);
    stream.sync();
    return y;
}

std::vector<float> run_poisoned_ids(const kernels::BankView& bank, const std::vector<float>& x,
                                    const std::vector<int32_t>& ids, int64_t n_tokens, int n_routes,
                                    const gpu::Stream& stream) {
    const size_t ws =
        kernels::matmul_ids_workspace_bytes(bank.type, bank.n_in, bank.n_matrices, bank.n_matrices, n_tokens, n_routes);
    std::vector<float> y(size_t(n_tokens * n_routes * bank.n_out));
    test::MatmulBuffers b = test::matmul_buffers(x.size(), y.size(), ids.size(), ws);
    gpu::memset_async(b.ws.data(), 0xff, b.ws.bytes(), stream);
    gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), stream);
    gpu::copy_async(b.ids.data(), ids.data(), ids.size() * sizeof(int32_t), stream);
    kernels::matmul_ids(bank, bank.n_matrices, test::as<float>(b.x.data()), test::as<int32_t>(b.ids.data()), n_tokens,
                        n_routes, test::as<float>(b.y.data()), {b.ws.data(), b.ws.bytes()}, stream.get());
    gpu::copy_async(y.data(), b.y.data(), y.size() * sizeof(float), stream);
    stream.sync();
    return y;
}

bool all_finite(const std::vector<float>& v) {
    return std::all_of(v.begin(), v.end(), [](float f) { return std::isfinite(f); });
}

} // namespace

TEST_CASE("matmul takes any whole number of blocks for n_in and reads only the zero tail past the weights") {
    Device& dev = device();
    Summary summary;
    uint64_t seed = 7000;
    const float one = 1.0f;
    CHECK(kernels::matmul_tail_bytes(QuantType::Q4_K, 2816) == 0);
    CHECK(kernels::matmul_tail_bytes(QuantType::Q8_0, 2048) == 0);
    CHECK(kernels::matmul_tail_bytes(QuantType::BF16, 704) == 0);
    // FP4 takes the q8_1 MMQ, so its rows round up to the next 256-value MMQ step too.
    CHECK(kernels::matmul_tail_bytes(QuantType::MXFP4, 704) == 64);
    CHECK(kernels::gpu_has_mmq(QuantType::MXFP4));
    CHECK(kernels::gpu_supports(QuantType::MXFP4));
    CHECK(kernels::gpu_supports_ids(QuantType::MXFP4));
    CHECK(kernels::matmul_tail_bytes(QuantType::NVFP4, 704) == 64);
    CHECK(kernels::gpu_has_mmq(QuantType::NVFP4));
    CHECK(kernels::gpu_supports(QuantType::NVFP4));
    CHECK(kernels::gpu_supports_ids(QuantType::NVFP4));
    CHECK(kernels::matmul_tail_bytes(QuantType::Q8_0, 704) >= 2 * 34); // 704 = 22 blocks, read as 24
    for (const TailCase& c : kTailDense) {
        const Shape s = c.shape;
        const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(c.type), s.n_out, s.n_in, seed++);
        const uint64_t tail = kernels::matmul_tail_bytes(c.type, s.n_in);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, kPoisonBytes + q.size() + tail + kPoisonBytes));
        gpu::memset_async(wd.data(), 0xff, wd.bytes(), dev.stream);
        put_matrix(wd.data(), kPoisonBytes, q.data(), q.size(), tail, dev.stream);
        const kernels::WeightView view{static_cast<char*>(wd.data()) + kPoisonBytes, c.type, s.n_in, s.n_out,
                                       q.size() / size_t(s.n_out)};
        for (const int64_t n_tokens : kTailTokens) {
            INFO(std::string(name_of(c.type)), " ", s.n_in, "->", s.n_out, " tokens ", n_tokens);
            const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), seed++);
            const oracle::Input in[] = {{ggml_of(c.type), {s.n_in, s.n_out, 1, 1}, q.data()},
                                        {GGML_TYPE_F32, {s.n_in, n_tokens, 1, 1}, x.data()},
                                        {GGML_TYPE_F32, {1, 1, 1, 1}, &one}};
            const std::vector<float> want =
                c.type == QuantType::NVFP4
                    ? oracle::run(in, [](ggml_context* ctx,
                                         auto t) { return ggml_mul_mat_ext(ctx, t[0], t[1], t[2], nullptr); })
                    : oracle::run(std::span<const oracle::Input>(in, 2),
                                  [](ggml_context* ctx, auto t) { return ggml_mul_mat(ctx, t[0], t[1]); });
            const std::vector<float> got = run_poisoned(view, x, n_tokens, dev.stream);
            REQUIRE(all_finite(got));
            const Err e = compare(got, want);
            summary.add(std::format("matmul {}", s.n_in), c.type, e);
            CHECK(e.rel_rms <= max_rel_rms(c.type, n_tokens, s.n_in));
        }
    }
    summary.print();
}

TEST_CASE("matmul_ids takes any whole number of blocks for n_in, contiguous and scattered matrices") {
    Device& dev = device();
    Summary summary;
    uint64_t seed = 8000;
    std::mt19937 rng(13);
    constexpr int64_t n_mat = 32;
    const std::vector<float> ones(size_t(n_mat), 1.0f);
    for (const TailCase& c : kTailBanks) {
        const Shape s = c.shape;
        const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(c.type), n_mat * s.n_out, s.n_in, seed++);
        const size_t mb = q.size() / size_t(n_mat);
        const uint64_t tail = kernels::matmul_tail_bytes(c.type, s.n_in);
        // Contiguous: the zero tail only after the last matrix.
        gpu::DeviceBuffer bank = must(gpu::DeviceBuffer::create(0, q.size() + tail + kPoisonBytes));
        gpu::memset_async(bank.data(), 0xff, bank.bytes(), dev.stream);
        put_matrix(bank.data(), 0, q.data(), q.size(), tail, dev.stream);
        const kernels::BankView view{bank.data(), c.type, s.n_in, s.n_out, mb / size_t(s.n_out), mb, n_mat};
        // Scattered through byte offsets in reverse order, like cache slots: each matrix followed by its own zero
        // tail and then poison.
        const size_t stride = (mb + tail + kPoisonBytes + 255) / 256 * 256;
        gpu::DeviceBuffer slots = must(gpu::DeviceBuffer::create(0, size_t(n_mat) * stride));
        gpu::memset_async(slots.data(), 0xff, slots.bytes(), dev.stream);
        std::vector<int64_t> offsets(static_cast<size_t>(n_mat));
        for (int64_t m = 0; m < n_mat; ++m) {
            offsets[size_t(m)] = int64_t(size_t(n_mat - 1 - m) * stride);
            put_matrix(slots.data(), size_t(offsets[size_t(m)]), q.data() + size_t(m) * mb, mb, tail, dev.stream);
        }
        gpu::DeviceBuffer offs = must(gpu::DeviceBuffer::create(0, offsets.size() * sizeof(int64_t)));
        gpu::copy_async(offs.data(), offsets.data(), offsets.size() * sizeof(int64_t), dev.stream);
        kernels::BankView scattered = view;
        scattered.data = slots.data();
        scattered.offsets = test::as<int64_t>(offs.data());

        for (const int64_t n_tokens : kTailTokens) {
            INFO(std::string(name_of(c.type)), " ", s.n_in, "->", s.n_out, " tokens ", n_tokens);
            const std::vector<float> x = test::random_floats(size_t(n_tokens * s.n_in), seed++);
            const std::vector<int32_t> ids = test::random_ids(n_tokens, n_mat, kRoutes, rng);
            const oracle::Input in[] = {{ggml_of(c.type), {s.n_in, s.n_out, n_mat, 1}, q.data()},
                                        {GGML_TYPE_F32, {s.n_in, 1, n_tokens, 1}, x.data()},
                                        {GGML_TYPE_I32, {kRoutes, n_tokens, 1, 1}, ids.data()},
                                        {GGML_TYPE_F32, {n_mat, 1, 1, 1}, ones.data()}};
            const std::vector<float> want =
                c.type == QuantType::NVFP4
                    ? oracle::run(in, [](ggml_context* ctx,
                                         auto t) { return ggml_mul_mat_id_ext(ctx, t[0], t[1], t[2], t[3], nullptr); })
                    : oracle::run(std::span<const oracle::Input>(in, 3),
                                  [](ggml_context* ctx, auto t) { return ggml_mul_mat_id(ctx, t[0], t[1], t[2]); });
            const std::vector<float> got = run_poisoned_ids(view, x, ids, n_tokens, kRoutes, dev.stream);
            REQUIRE(all_finite(got));
            const Err e = compare(got, want);
            summary.add(std::format("matmul_ids {}", s.n_in), c.type, e);
            const double rel_bound = max_rel_rms(c.type, n_tokens, s.n_in);
            CHECK(e.rel_rms <= rel_bound);
            const std::vector<float> got_s = run_poisoned_ids(scattered, x, ids, n_tokens, kRoutes, dev.stream);
            REQUIRE(all_finite(got_s));
            CHECK(compare(got_s, want).rel_rms <= rel_bound);
            CHECK(compare(got_s, got).rel_rms <= rel_bound);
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

// The fused decode matvec over matrices sharing x, against ggml's mul_mat on each matrix.
TEST_CASE("float matmul_multi matches ggml mul_mat") {
    Device& dev = device();
    Summary summary;
    uint64_t seed = 2500;
    struct MultiShape {
        int64_t n_in, n_out0, n_out1;
    };
    constexpr MultiShape kShapes[] = {{2048, 128, 512}, {2048, 33, 64}, {512, 33, 257}};
    const auto to_f16_bits = [](const std::vector<float>& v) {
        std::vector<uint16_t> r(v.size());
        for (size_t i = 0; i < v.size(); ++i)
            r[i] = std::bit_cast<uint16_t>(__float2half_rn(v[i]));
        return r;
    };
    for (const QuantType type : {QuantType::F32, QuantType::BF16, QuantType::F16}) {
        for (const MultiShape ms : kShapes) {
            const int64_t n_outs[2] = {ms.n_out0, ms.n_out1};
            std::vector<std::vector<float>> wf;
            std::vector<std::vector<uint16_t>> w16;
            std::vector<const void*> host;
            std::vector<gpu::DeviceBuffer> buffers;
            std::vector<kernels::WeightView> views(2);
            for (int m = 0; m < 2; ++m) {
                wf.push_back(test::random_floats(size_t(ms.n_in * n_outs[m]), seed++));
                const size_t row_bytes = size_t(ms.n_in) * (type == QuantType::F32 ? 4 : 2);
                buffers.push_back(must(gpu::DeviceBuffer::create(0, row_bytes * size_t(n_outs[m]))));
                const void* src = nullptr;
                if (type == QuantType::F32) {
                    src = wf.back().data();
                } else {
                    w16.push_back(type == QuantType::BF16 ? test::to_bf16(wf.back()) : to_f16_bits(wf.back()));
                    src = w16.back().data();
                }
                host.push_back(src);
                gpu::copy_async(buffers.back().data(), src, buffers.back().bytes(), dev.stream);
                views[size_t(m)] = {buffers.back().data(), type, ms.n_in, n_outs[m], row_bytes};
            }
            for (const int64_t n_tokens : {int64_t(1), int64_t(2), int64_t(4), int64_t(8), int64_t(64)}) {
                INFO(std::string(name_of(type)), " ", ms.n_in, "->", n_outs[0], "+", n_outs[1], " tokens ", n_tokens);
                const std::vector<float> x = test::random_floats(size_t(n_tokens * ms.n_in), seed++);
                const size_t y0 = size_t(n_tokens * n_outs[0]), y1 = size_t(n_tokens * n_outs[1]);
                test::MatmulBuffers b = test::matmul_buffers(
                    x.size(), y0 + y1, 0, kernels::matmul_multi_workspace_bytes(views.data(), 2, n_tokens));
                gpu::copy_async(b.x.data(), x.data(), x.size() * sizeof(float), dev.stream);
                float* ys[2] = {test::as<float>(b.y.data()), test::as<float>(b.y.data()) + y0};
                kernels::matmul_multi(views.data(), ys, 2, test::as<float>(b.x.data()), n_tokens,
                                      {b.ws.data(), b.ws.bytes()}, dev.stream.get());
                std::vector<float> got(y0 + y1);
                gpu::copy_async(got.data(), b.y.data(), got.size() * sizeof(float), dev.stream);
                dev.stream.sync();
                for (int m = 0; m < 2; ++m) {
                    const oracle::Input in[] = {{ggml_of(type), {ms.n_in, n_outs[m], 1, 1}, host[size_t(m)]},
                                                {GGML_TYPE_F32, {ms.n_in, n_tokens, 1, 1}, x.data()}};
                    const std::vector<float> want =
                        oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_mul_mat(ctx, t[0], t[1]); });
                    const std::vector<float> one(got.begin() + std::ptrdiff_t(m == 0 ? 0 : y0),
                                                 got.begin() + std::ptrdiff_t(m == 0 ? y0 : y0 + y1));
                    const Err e = compare(one, want);
                    summary.add("matmul_multi", type, e);
                    // F16 against ggml's mul_mat: ggml's small-batch F16 path can round x to f16 (~5e-4 here)
                    // where this kernel keeps x in fp32.
                    const double bound = type == QuantType::F32
                                             ? (n_tokens <= 3 ? 1e-5 : kF32Tf32MaxRelRms)
                                             : (n_tokens == 1 && type == QuantType::BF16 ? 1e-4 : kBf16XMaxRelRms);
                    CHECK(e.rel_rms <= bound);
                }
            }
        }
    }
    summary.print();
}

TEST_CASE("get_rows matches ggml get_rows, from VRAM and pinned host memory") {
    Device& dev = device();
    constexpr QuantType kGatherTypes[] = {
#define AM_TYPE_(name) QuantType::name,
        AM_GPU_GATHER_TYPES(AM_TYPE_)
#undef AM_TYPE_
    };
    struct Size {
        int64_t n_cols, n_rows;
    };
    auto sizes_for = [](QuantType type) -> std::vector<Size> {
        const uint32_t block_elems = quant_block_elems(type);
        if (block_elems == 1)
            return {{96, 20000}, {2048, 3000}};
        // Upstream ggml-cuda dispatches IQ4_NL through get_rows_cuda_kq, which asserts n_cols % QK_K == 0.
        if (type == QuantType::IQ4_NL || block_elems == 256)
            return {{768, 3000}, {2048, 3000}};
        if (block_elems == 32)
            return {{96, 5000}, {128, 20000}, {704, 3000}, {2048, 3000}};
        if (block_elems == 128)
            return {{128, 20000}, {768, 3000}, {2048, 3000}};
        return {{128, 20000}, {704, 3000}, {2048, 3000}};
    };
    std::mt19937 rng(11);
    uint64_t seed = 3000;
    for (const QuantType type : kGatherTypes) {
        for (const Size sz : sizes_for(type)) {
            const int64_t n_cols = sz.n_cols, n_rows = sz.n_rows;
            const std::vector<uint8_t> q = oracle::random_quantized(ggml_of(type), n_rows, n_cols, seed++);
            const uint64_t row_bytes = q.size() / size_t(n_rows);
            gpu::DeviceBuffer vram = must(gpu::DeviceBuffer::create(0, q.size()));
            gpu::PinnedBuffer pinned = must(gpu::PinnedBuffer::create(q.size()));
            gpu::copy_async(vram.data(), q.data(), q.size(), dev.stream);
            std::memcpy(pinned.host(), q.data(), q.size());

            for (const int64_t n_ids : {int64_t(1), int64_t(7), int64_t(16), int64_t(512), int64_t(4096)}) {
                INFO(std::string(name_of(type)), " rows of ", n_cols, ", ", n_ids, " ids");
                // Random rows with repeats, and the first and last row.
                std::uniform_int_distribution<int32_t> row(0, int32_t(n_rows - 1));
                std::vector<int32_t> ids(static_cast<size_t>(n_ids));
                for (int32_t& id : ids)
                    id = row(rng);
                ids[0] = int32_t(n_rows - 1);
                if (n_ids > 2) {
                    ids[1] = 0;
                    ids[2] = ids[size_t(n_ids) - 1];
                }
                const oracle::Input in[] = {{ggml_of(type), {n_cols, n_rows, 1, 1}, q.data()},
                                            {GGML_TYPE_I32, {n_ids, 1, 1, 1}, ids.data()}};
                std::vector<float> want(size_t(n_ids * n_cols));
                if (type == QuantType::NVFP4) { // ggml's CUDA get_rows has no NVFP4: its CPU decoder instead
                    for (int64_t i = 0; i < n_ids; ++i)
                        ggml_get_type_traits(GGML_TYPE_NVFP4)
                            ->to_float(q.data() + size_t(ids[size_t(i)]) * row_bytes, want.data() + i * n_cols, n_cols);
                } else {
                    want = oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_get_rows(ctx, t[0], t[1]); });
                }

                gpu::DeviceBuffer ids_d = must(gpu::DeviceBuffer::create(0, ids.size() * sizeof(int32_t)));
                gpu::DeviceBuffer out = must(gpu::DeviceBuffer::create(0, size_t(n_ids * n_cols) * sizeof(float)));
                gpu::copy_async(ids_d.data(), ids.data(), ids.size() * sizeof(int32_t), dev.stream);
                for (const void* table :
                     {static_cast<const void*>(vram.data()), static_cast<const void*>(pinned.device_ptr())}) {
                    gpu::memset_async(out.data(), 0xff, out.bytes(), dev.stream);
                    kernels::get_rows(type, table, row_bytes, n_cols, test::as<int32_t>(ids_d.data()), n_ids,
                                      test::as<float>(out.data()), dev.stream.get());
                    std::vector<float> got(size_t(n_ids * n_cols));
                    gpu::copy_async(got.data(), out.data(), got.size() * sizeof(float), dev.stream);
                    dev.stream.sync();
                    CHECK(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0);
                }
            }
        }
    }
}

// Large-token and model-shaped MXFP4 tiles: multiple 128-row token tiles per matrix and output tiles across the
// full row range, which the smaller cases above do not all reach. Compared against ggml's CUDA mul_mat/mul_mat_id.
TEST_CASE("MXFP4 matmul and matmul_ids match ggml on large model shapes") {
    Device& dev = device();
    uint64_t seed = 12000;
    std::mt19937 rng(23);
    for (const auto& [n_in, n_out] : {std::pair<int64_t, int64_t>{768, 4096}, {4096, 768}}) {
        const std::vector<uint8_t> q = oracle::random_quantized(GGML_TYPE_MXFP4, n_out, n_in, seed++);
        gpu::DeviceBuffer wd = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(wd.data(), q.data(), q.size(), dev.stream);
        const kernels::WeightView view{wd.data(), QuantType::MXFP4, n_in, n_out, q.size() / size_t(n_out)};
        for (const int64_t n_tokens : {int64_t(200), int64_t(512)}) {
            const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), seed++);
            const oracle::Input in[] = {{GGML_TYPE_MXFP4, {n_in, n_out, 1, 1}, q.data()},
                                        {GGML_TYPE_F32, {n_in, n_tokens, 1, 1}, x.data()}};
            const std::vector<float> want =
                oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_mul_mat(ctx, t[0], t[1]); });
            const Err e = compare(test::run_matmul(view, x, n_tokens, dev.stream), want);
            INFO("dense ", n_in, "->", n_out, " tokens ", n_tokens, " rel ", e.rel_rms);
            CHECK(e.rel_rms <= kFp4VsGgmlRelRms);
        }
    }
    constexpr int64_t kMat = 8;
    constexpr int kRoutes = 4;
    for (const auto& [n_in, n_out] : {std::pair<int64_t, int64_t>{768, 4096}, {4096, 768}, {768, 128}}) {
        const std::vector<uint8_t> q = oracle::random_quantized(GGML_TYPE_MXFP4, kMat * n_out, n_in, seed++);
        const size_t matrix_bytes = q.size() / size_t(kMat);
        gpu::DeviceBuffer vram = must(gpu::DeviceBuffer::create(0, q.size()));
        gpu::copy_async(vram.data(), q.data(), q.size(), dev.stream);
        kernels::BankView view{vram.data(), QuantType::MXFP4, n_in, n_out, matrix_bytes / size_t(n_out), matrix_bytes,
                               kMat};
        for (const int64_t n_tokens : {int64_t(64), int64_t(300), int64_t(600)}) {
            const std::vector<float> x = test::random_floats(size_t(n_tokens * n_in), seed++);
            const std::vector<int32_t> ids = test::random_ids(n_tokens, kMat, kRoutes, rng);
            const oracle::Input in[] = {{GGML_TYPE_MXFP4, {n_in, n_out, kMat, 1}, q.data()},
                                        {GGML_TYPE_F32, {n_in, 1, n_tokens, 1}, x.data()},
                                        {GGML_TYPE_I32, {kRoutes, n_tokens, 1, 1}, ids.data()}};
            const std::vector<float> want =
                oracle::run(in, [](ggml_context* ctx, auto t) { return ggml_mul_mat_id(ctx, t[0], t[1], t[2]); });
            const Err e = compare(test::run_matmul_ids(view, x, ids, n_tokens, kRoutes, dev.stream), want);
            INFO("routed ", n_in, "->", n_out, " tokens ", n_tokens, " rel ", e.rel_rms, " max ", e.max_abs);
            CHECK(e.rel_rms <= kFp4VsGgmlRelRms);
        }
    }
}
