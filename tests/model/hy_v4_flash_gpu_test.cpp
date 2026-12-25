// Synthetic Hy4.1-flash GPU tests: F16 and Q8_0 KV loading, prefill vs token-by-token decode parity,
// decode CUDA graph capture/replay across shallow/window/sparse contexts, Engram async doorbell + prefill
// lookahead, and ActivationDumper tensor verification.
#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/ram_budget.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/hy_v4_flash/hy_v4_flash.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"
#include "tiny_hy_v4_flash.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <doctest.h>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

using am::test::must;
using namespace std::chrono_literals;

namespace {

constexpr int kPageTokens = 64;

struct Rig {
    std::optional<am::GgufModel> gguf;
    std::optional<am::HyV4Flash> model;
    std::optional<am::ExpertStore> store;
    std::optional<am::MoeExecutor> moe;
    std::vector<am::KvPool> kv_pools;

    static std::unique_ptr<Rig> create(const std::string& path, am::KvType kv_type = am::KvType::F16,
                                       int max_tokens = 32, int max_seqs = 2, int64_t max_context = 128) {
        auto r = std::make_unique<Rig>();
        am::gpu::set_device(0);
        must(am::kernels::init());
        r->gguf.emplace(must(am::GgufModel::open(std::vector<std::string>{path})));
        r->model.emplace(must(am::HyV4Flash::load(*r->gguf, 0, kPageTokens, kv_type)));
        am::HyV4Flash& m = *r->model;
        if (!m.moe_layers().empty()) {
            r->store.emplace(
                must(am::ExpertStore::load(m.moe_layers(), am::detect_cpu(), am::test::default_ram_budget())));
            const size_t cache = am::MoeExecutor::cache_floor_bytes(*r->store);
            r->moe.emplace(must(am::MoeExecutor::create(*r->store, 0, max_tokens, cache)));
        }
        const am::KvLayout layout = m.spec().kv;
        const int pages = std::max(8, int((max_context + kPageTokens - 1) / kPageTokens) * max_seqs);
        r->kv_pools.reserve(layout.size());
        for (const am::KvGeometry& g : layout)
            r->kv_pools.push_back(must(am::KvPool::create(0, g, pages)));
        must(m.reserve({.max_tokens = max_tokens,
                        .max_seqs = max_seqs,
                        .max_context = max_context,
                        .max_logit_rows = max_tokens,
                        .page_tokens = kPageTokens}));
        return r;
    }

    std::array<int32_t, 2> alloc_page_pair() { return {kv_pools[0].allocate(), kv_pools[1].allocate()}; }

    am::ModelRuntime rt(uint64_t step_seq = 0) {
        return {.moe = moe ? &*moe : nullptr,
                .kv = std::span<am::KvPool>(kv_pools.data(), kv_pools.size()),
                .states = nullptr,
                .step_seq = step_seq};
    }
};

std::vector<float> read_f32(const float* dev, size_t n, const am::gpu::Stream& stream) {
    std::vector<float> out(n);
    am::gpu::copy_async(out.data(), dev, n * sizeof(float), stream);
    stream.sync();
    return out;
}

double rel_rms_between(const std::vector<float>& a, const std::vector<float>& b) {
    REQUIRE(a.size() == b.size());
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        d2 += d * d;
        r2 += double(b[i]) * double(b[i]);
    }
    const double den = std::sqrt(r2);
    return den > 0.0 ? std::sqrt(d2) / den : std::sqrt(d2);
}

struct HeldPlan {
    std::vector<int32_t> pages0;
    std::vector<int32_t> pages1;
    std::array<std::span<const int32_t>, 2> tables{};
    am::StepPlan plan;

    HeldPlan(std::span<const int32_t> tokens, int64_t start_pos, std::array<int32_t, 2> pg, bool all_logits,
             const am::SequenceView* seq = nullptr) {
        pages0 = {pg[0]};
        pages1 = {pg[1]};
        tables[0] = pages0;
        tables[1] = pages1;
        plan.tokens = tokens;
        plan.seqs = {{.state_slot = 0,
                      .first_token = 0,
                      .n_tokens = int(tokens.size()),
                      .start_pos = start_pos,
                      .start_tok = start_pos,
                      .kv_pages = tables,
                      .seq = seq}};
        plan.all_logits = all_logits;
    }
    HeldPlan(const HeldPlan&) = delete;
    HeldPlan& operator=(const HeldPlan&) = delete;
    operator const am::StepPlan&() const { return plan; }
};

} // namespace

TEST_CASE("HyV4Flash GPU: F16 and Q8_0 KV prefill matches token-by-token decode and dumps activations") {
    for (am::KvType kv_type : {am::KvType::F16, am::KvType::Q8_0}) {
        CAPTURE(int(kv_type));
        am::test::TempDir dir;
        const std::string path = am::test::write_tiny_hy_v4_flash(dir);
        auto rig = Rig::create(path, kv_type);
        am::HyV4Flash& m = *rig->model;
        const int vocab = m.config().n_vocab;
        const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
        const std::vector<int32_t> tokens{1, 3, 5, 7, 9};
        const int64_t T = int64_t(tokens.size());
        am::ModelRuntime rt = rig->rt();

        // Multi-token prefill of all 5 tokens in one step.
        const auto p_full = rig->alloc_page_pair();
        HeldPlan full(tokens, 0, p_full, /*all_logits=*/true);
        const float* d_full = must(m.forward(full, rt, stream.get()));
        const std::vector<float> logits_full = read_f32(d_full, size_t(T * vocab), stream);
        for (float v : logits_full)
            CHECK(std::isfinite(v));

        // Token-by-token decode using SequenceView so Engram n-gram predecessors match the prefill.
        const auto p_seq = rig->alloc_page_pair();
        const am::SequenceView seq_view{.id = 1, .tokens = tokens};
        std::vector<float> logits_step(size_t(T * vocab), 0.0f);
        for (int pos = 0; pos < int(T); ++pos) {
            HeldPlan step(std::span<const int32_t>(tokens).subspan(size_t(pos), 1), pos, p_seq, /*all_logits=*/false,
                          &seq_view);
            const float* d = must(m.forward(step, rt, stream.get()));
            const std::vector<float> row = read_f32(d, size_t(vocab), stream);
            for (float v : row)
                CHECK(std::isfinite(v));
            std::copy(row.begin(), row.end(), logits_step.begin() + size_t(pos * vocab));
        }
        const double tol = kv_type == am::KvType::F16 ? 1e-2 : 5e-2;
        CHECK(rel_rms_between(logits_step, logits_full) < tol);

        // ActivationDumper writes expected tensor names.
        if (kv_type == am::KvType::F16) {
            const auto p_dump = rig->alloc_page_pair();
            HeldPlan dump_plan(tokens, 0, p_dump, /*all_logits=*/true);
            const std::filesystem::path dump_path = dir.file("hy_dump");
            must(m.forward(dump_plan, rt, stream.get(), dump_path.c_str()));
            stream.sync();
            const am::test::DumpReader dump = must(am::test::DumpReader::open(dump_path));
            CHECK(dump.has("hc_init"));
            CHECK(dump.has("engram_out-1"));
            CHECK(dump.has("attn_norm-0"));
            CHECK(dump.has("l_out-3"));
            CHECK(dump.has("hc_head"));
            CHECK(dump.has("result_norm"));
            CHECK(dump.has("result_output"));
            CHECK(dump.read_f32("result_output").size() == size_t(T * vocab));
        }
    }
}

TEST_CASE("HyV4Flash GPU: decode CUDA graph capture and replay across shallow, SWA-window and sparse-top_k contexts") {
    am::test::TempDir dir;
    const std::string path = am::test::write_tiny_hy_v4_flash(dir);
    auto rig = Rig::create(path, am::KvType::F16, /*max_tokens=*/32, /*max_seqs=*/1, /*max_context=*/64);
    am::HyV4Flash& m = *rig->model;
    const int vocab = m.config().n_vocab;
    const int window = m.config().window;       // 16
    const int top_k = m.config().indexer_top_k; // 8
    REQUIRE(top_k < window);

    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    constexpr int kTotal = 28;
    std::vector<int32_t> tokens(kTotal);
    for (int i = 0; i < kTotal; ++i)
        tokens[size_t(i)] = int32_t((i * 7 + 3) % vocab);
    const am::SequenceView seq_view{.id = 42, .tokens = tokens};

    // Eager reference logits across positions covering:
    //   pos 0..7   (<= top_k)
    //   pos 8..16  (> top_k, <= window)
    //   pos 17..27 (> window, past SWA sliding window)
    const auto p_ref = rig->alloc_page_pair();
    std::vector<std::vector<float>> ref_logits(kTotal);
    for (int pos = 0; pos < kTotal; ++pos) {
        HeldPlan p(std::span<const int32_t>(tokens).subspan(size_t(pos), 1), pos, p_ref, false, &seq_view);
        const float* d = must(m.forward(p, rig->rt(/*step_seq=*/0), stream.get()));
        ref_logits[size_t(pos)] = read_f32(d, size_t(vocab), stream);
    }

    // Graph capture at a shallow context (pos = 2 < top_k < window), then replay as context crosses top_k and window.
    const auto p_graph = rig->alloc_page_pair();
    uint64_t step_seq = 0;
    const auto run_step_eager = [&](int pos) {
        HeldPlan p(std::span<const int32_t>(tokens).subspan(size_t(pos), 1), pos, p_graph, false, &seq_view);
        const am::ModelRuntime rt = rig->rt(/*step_seq=*/++step_seq);
        must(m.await_io(10s));
        const am::StepShape shape = must(m.prepare(p, rt));
        const float* d = must(m.enqueue(shape, rt, stream.get()));
        m.fence_staging(stream.get());
        must(m.await_io(10s));
        return read_f32(d, size_t(vocab), stream);
    };

    // Warm up positions 0..1 eagerly, then capture decode graph at pos = 2.
    for (int pos = 0; pos < 2; ++pos)
        (void)run_step_eager(pos);

    std::optional<am::gpu::Graph> graph;
    {
        HeldPlan p(std::span<const int32_t>(tokens).subspan(2, 1), 2, p_graph, false, &seq_view);
        const am::ModelRuntime rt = rig->rt(/*step_seq=*/++step_seq);
        must(m.await_io(10s));
        const am::StepShape shape = must(m.prepare(p, rt));
        // Capture at the bucket's max_context (matching Engine::capture_decode_graphs) so launch grids cover all
        // positions 0..63 while device-side d_cells drives causal/SWA/sparse masking.
        am::StepShape capture_shape = shape;
        capture_shape.max_context = 64;
        am::gpu::Graph::begin_capture(stream);
        const float* d = must(m.enqueue(capture_shape, rt, stream.get()));
        graph.emplace(must(am::gpu::Graph::end_capture(stream)));
        must(m.await_io(10s));
        graph->launch(stream, step_seq);
        m.fence_staging(stream.get());
        const std::vector<float> got = read_f32(d, size_t(vocab), stream);
        CHECK(rel_rms_between(got, ref_logits[2]) < 1e-3);
    }

    // Replay the single captured graph for pos = 3..kTotal-1 (crossing both sparse top_k and SWA window).
    for (int pos = 3; pos < kTotal; ++pos) {
        CAPTURE(pos);
        HeldPlan p(std::span<const int32_t>(tokens).subspan(size_t(pos), 1), pos, p_graph, false, &seq_view);
        const am::ModelRuntime rt = rig->rt(/*step_seq=*/++step_seq);
        must(m.await_io(10s));
        const am::StepShape shape = must(m.prepare(p, rt));
        CHECK(shape.n_seqs == 1);
        CHECK(shape.n_seq_tokens == 1);
        graph->launch(stream, step_seq);
        m.fence_staging(stream.get());
        must(m.await_io(10s));
        const std::vector<float> got = read_f32(m.logits_ptr(), size_t(vocab), stream);
        for (float v : got)
            CHECK(std::isfinite(v));
        CHECK(rel_rms_between(got, ref_logits[size_t(pos)]) < 1e-3);
    }
}

TEST_CASE("HyV4Flash GPU: Engram async doorbell and prefill lookahead match synchronous logits") {
    am::test::TempDir dir;
    const std::string path = am::test::write_tiny_hy_v4_flash(dir);
    auto rig = Rig::create(path, am::KvType::F16, /*max_tokens=*/16, /*max_seqs=*/2, /*max_context=*/64);
    am::HyV4Flash& m = *rig->model;
    const int vocab = m.config().n_vocab;
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));

    constexpr int kChunk = 8;
    const std::vector<int32_t> prompt{1, 2, 3, 4, 30, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const std::vector<int32_t> other{5};
    const am::SequenceView view{.id = 100, .tokens = prompt};
    const am::SequenceView other_view{.id = 200, .tokens = other};
    uint64_t seq = 0;

    const auto step = [&](const am::SequenceView& v, std::array<int32_t, 2> pg, int64_t start, int n, bool async,
                          const am::StepLookahead* next) {
        HeldPlan p(v.tokens.subspan(size_t(start), size_t(n)), start, pg, /*all_logits=*/true, &v);
        const am::ModelRuntime rt = rig->rt(async ? ++seq : 0);
        must(m.await_io(10s));
        const am::StepShape shape = must(m.prepare(p, rt));
        const float* d = must(m.enqueue(shape, rt, stream.get()));
        m.fence_staging(stream.get());
        must(m.await_io(10s));
        if (next != nullptr)
            m.prefetch(*next);
        return std::pair{read_f32(d, size_t(n * vocab), stream), shape.staging_set};
    };

    const auto run = [&](bool async, const am::StepLookahead* next, bool interleave, int want_set) {
        const auto pg = rig->alloc_page_pair();
        const auto pg_other = rig->alloc_page_pair();
        (void)step(view, pg, 0, kChunk, async, next);
        if (interleave)
            CHECK(step(other_view, pg_other, 0, 1, async, nullptr).second == 0);
        const auto [logits, set] = step(view, pg, kChunk, kChunk, async, nullptr);
        CHECK(set == want_set);
        return logits;
    };

    const std::vector<float> ref = run(/*async=*/false, nullptr, false, 0);
    const am::StepLookahead chunk2{.seq = &view, .first_cell = kChunk, .n_tokens = kChunk};
    const am::StepLookahead wrong_n{.seq = &view, .first_cell = kChunk, .n_tokens = kChunk - 1};
    const am::StepLookahead wrong_seq{.seq = &other_view, .first_cell = 0, .n_tokens = 1};

    SUBCASE("async doorbell without read-ahead matches sync") {
        CHECK(run(/*async=*/true, nullptr, false, 0) == ref);
        CHECK(m.lookahead_hits() == 0);
    }
    SUBCASE("prefill lookahead serves next chunk and matches sync") {
        CHECK(run(/*async=*/true, &chunk2, false, 1) == ref);
        CHECK(m.lookahead_hits() == 1);
    }
    SUBCASE("interleaved decode preserves lookahead") {
        CHECK(run(/*async=*/true, &chunk2, true, 1) == ref);
        CHECK(m.lookahead_hits() == 1);
    }
    SUBCASE("mismatched lookahead is ignored") {
        CHECK(run(/*async=*/true, &wrong_n, false, 0) == ref);
        CHECK(run(/*async=*/true, &wrong_seq, false, 0) == ref);
        CHECK(m.lookahead_hits() == 0);
    }
}
