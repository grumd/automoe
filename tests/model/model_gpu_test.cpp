// Dense upload, expert store, and Qwen4::forward on the tiny synthetic model.
#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/page_tables.h"
#include "../support/ram_budget.h"
#include "../support/reference_model.h"
#include "../support/text_view.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/qwen4/qwen4.h"
#include "model/qwen4/vision/vision.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"
#include "runtime/state_slots.h"
#include "tiny_model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

using am::test::must;

namespace {

std::vector<std::byte> read_device(const void* src, size_t bytes, const am::gpu::Stream& stream) {
    std::vector<std::byte> out(bytes);
    am::gpu::copy_async(out.data(), src, bytes, stream);
    stream.sync();
    return out;
}

std::vector<std::byte> read_file_bytes(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE_MESSAGE(f, "cannot read ", path.string());
    std::vector<std::byte> bytes;
    for (std::istreambuf_iterator<char> it(f), end; it != end; ++it)
        bytes.push_back(std::byte(static_cast<unsigned char>(*it)));
    return bytes;
}

std::string manifest_value(const std::filesystem::path& dir, std::string_view key) {
    std::ifstream in(dir / "manifest.txt");
    REQUIRE_MESSAGE(in, "cannot read ", (dir / "manifest.txt").string());
    for (std::string line; std::getline(in, line);) {
        const size_t space = line.find(' ');
        if (space != std::string::npos && line.substr(0, space) == key)
            return line.substr(space + 1);
    }
    FAIL("manifest ", (dir / "manifest.txt").string(), " has no ", key);
    return {};
}

void check_dense(const am::DenseWeight& w, const am::gpu::Stream& stream) {
    REQUIRE(w.tensor != nullptr);
    CAPTURE(w.tensor->name);
    CHECK(reinterpret_cast<uintptr_t>(w.data) % 256 == 0);
    const std::vector<std::byte> got = read_device(w.data, w.tensor->bytes, stream);
    CHECK(std::memcmp(got.data(), w.tensor->data, w.tensor->bytes) == 0);
}

} // namespace

TEST_CASE("dense weights upload byte for byte and experts are pinned") {
    am::test::TempDir dir;
    am::test::TinyModel tiny;
    tiny.mtp = true;
    std::vector<std::string> paths{tiny.write(dir)};
    const am::GgufModel model = must(am::GgufModel::open(paths));
    const am::Qwen4 q = must(am::Qwen4::load(model, 0));
    const am::Qwen4Weights& w = q.weights();
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));

    uint64_t tensor_bytes = 0;
    size_t n_dense = 0;
    auto visit = [&](const am::DenseWeight& d) {
        if (d.tensor == nullptr)
            return;
        check_dense(d, stream);
        tensor_bytes += d.tensor->bytes;
        ++n_dense;
    };
    const am::GlobalWeights& g = w.global;
    for (const am::DenseWeight* d : {&g.token_embd, &g.output, &g.output_hc_norm, &g.output_hc_down, &g.output_hc_up})
        visit(*d);
    for (const am::LayerWeights& l : w.layers) {
        for (const am::HcWeights* hc : {&l.hc_attn, &l.hc_ffn})
            for (const am::DenseWeight* d : {&hc->norm, &hc->down_inject, &hc->up})
                visit(*d);
        const am::GdnWeights& gdn = l.gdn;
        for (const am::DenseWeight* d :
             {&gdn.qkv_gate, &gdn.beta_alpha, &gdn.conv1d, &gdn.dt_bias, &gdn.a, &gdn.norm, &gdn.out})
            visit(*d);
        const am::QsaWeights& qsa = l.qsa;
        for (const am::DenseWeight* d : {&qsa.q, &qsa.k, &qsa.v, &qsa.out, &qsa.q_norm, &qsa.k_norm, &qsa.index_q,
                                         &qsa.index_k, &qsa.index_q_norm, &qsa.index_k_norm})
            visit(*d);
        const am::PleWeights& p = l.ple;
        for (const am::DenseWeight* d : {&p.key, &p.value, &p.norm_key, &p.norm_query, &p.norm_conv, &p.conv1d})
            visit(*d);
        const am::FfnWeights& f = l.ffn;
        for (const am::DenseWeight* d : {&f.router, &f.shared_scale, &f.shared_gate, &f.shared_up, &f.shared_down})
            visit(*d);
    }
    CHECK(n_dense == 86);
    CHECK_FALSE(q.has_vision());
    CHECK(q.vision() == nullptr);
    CHECK(q.dense_bytes() >= tensor_bytes);
    CHECK(q.dense_bytes() < tensor_bytes + 256 * n_dense);

    const am::ExpertStore store =
        must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
    uint64_t bank_bytes = 0;
    for (const am::MoeLayerDesc& d : q.moe_layers()) {
        CAPTURE(d.layer);
        const am::ExpertStore::LayerBanks& banks = store.host_banks(d.layer);
        CHECK(banks.gate_up.data == nullptr);
        const std::pair<const am::kernels::BankView*, const am::TensorInfo*> parts[] = {
            {&banks.gate, d.gate}, {&banks.up, d.up}, {&banks.down, d.down}};
        for (const auto& [view, t] : parts) {
            CHECK(view->type == am::QuantType::Q8_0);
            CHECK(view->n_matrices == 8);
            CHECK(view->n_in == t->ne[0]);
            CHECK(view->n_out == t->ne[1]);
            CHECK(view->matrix_bytes * 8 == t->bytes);
            CHECK(reinterpret_cast<uintptr_t>(view->data) % 256 == 0);
            CHECK(std::memcmp(view->data, t->data, t->bytes) == 0);
            // Banks start 256-aligned and carry the zero tail that matmul may read past their last matrix.
            bank_bytes = (bank_bytes + 255) / 256 * 256;
            bank_bytes += t->bytes + am::kernels::matmul_tail_bytes(view->type, view->n_in);
        }
    }
    CHECK(store.bytes() == bank_bytes);
}

TEST_CASE("Qwen4::forward on tiny model: single-shot vs chunked+decode, validation, and dump_dir") {
    am::gpu::set_device(0);
    must(am::kernels::init());

    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_gguf(dir);
    std::vector<std::string> paths{path};
    const am::GgufModel model = must(am::GgufModel::open(paths));
    am::Qwen4 q = must(am::Qwen4::load(model, 0));
    const am::Qwen4Config& c = q.config();
    am::ExpertStore store =
        must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
    am::MoeExecutor moe = must(am::MoeExecutor::create(store, 0, 16, am::MoeExecutor::cache_floor_bytes(store)));
    am::KvPool kv = must(am::KvPool::create(0, c.kv_geometry(16), 8));
    am::StateSlots states = must(am::StateSlots::create(0, c.state_layout(), 2));
    must(q.reserve({.max_tokens = 16, .max_seqs = 2, .max_context = 128, .max_logit_rows = 16, .page_tokens = 16}));
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));

    const am::ModelRuntime rt{.moe = &moe, .kv = std::span(&kv, 1), .states = &states};
    const std::vector<int32_t> tokens{1, 2, 3, 4, 7, 8, 9, 10};
    const int64_t T = int64_t(tokens.size());
    const am::SequenceView view = am::test::text_view(tokens);

    // Validation checks
    {
        am::StepPlan bad;
        CHECK(!q.forward(bad, rt, stream.get()));

        const int32_t oob[1] = {c.n_vocab};
        bad.tokens = oob;
        bad.seqs = {{.state_slot = 0, .first_token = 0, .n_tokens = 1, .start_pos = 0, .kv_pages = {}}};
        CHECK(!q.forward(bad, rt, stream.get()));

        const int32_t ok_tok[1] = {1};
        bad.tokens = ok_tok;
        am::ModelRuntime bad_rt = rt;
        bad_rt.moe = nullptr;
        CHECK(!q.forward(bad, bad_rt, stream.get()));
        CHECK(!q.forward(bad, rt, stream.get())); // missing KV page

        // Without reserve(), and beyond the reserved limits: an error, never an allocation.
        const int32_t page_ids[1] = {0};
        const am::test::OneTable page(page_ids);
        bad.seqs[0].kv_pages = page;
        am::Qwen4 unreserved = must(am::Qwen4::load(model, 0));
        const auto no_reserve = unreserved.forward(bad, rt, stream.get());
        REQUIRE(!no_reserve);
        CHECK(no_reserve.error().message.find("reserve() was not called") != std::string::npos);
        const auto exceeds = [&](const am::StepPlan& p) {
            const auto r = q.forward(p, rt, stream.get());
            REQUIRE(!r);
            CHECK(r.error().message.find("exceeds the reserved limits") != std::string::npos);
        };
        const std::vector<int32_t> many(17, 1);
        am::StepPlan big;
        big.tokens = many;
        big.seqs = {{.state_slot = 0, .first_token = 0, .n_tokens = 17, .start_pos = 0, .kv_pages = page}};
        exceeds(big); // 17 tokens, 16 reserved
        am::StepPlan deep = bad;
        deep.seqs[0].start_pos = 128;
        exceeds(deep); // context 129, 128 reserved
        am::StepPlan wide;
        wide.tokens = std::span(many).first(3);
        for (int s = 0; s < 3; ++s)
            wide.seqs.push_back({.state_slot = s, .first_token = s, .n_tokens = 1, .start_pos = 0, .kv_pages = page});
        exceeds(wide); // 3 sequences, 2 reserved
    }

    // 1. Single-shot prefill with dump_dir
    const int slot0 = states.allocate();
    const int page0 = kv.allocate();
    REQUIRE(slot0 >= 0);
    REQUIRE(page0 >= 0);
    states.reset(slot0, stream);
    const int32_t page0_ids[1] = {page0};
    const am::test::OneTable pages0(page0_ids);

    const std::filesystem::path dump_path = std::filesystem::path(dir.file("dump_out"));
    am::StepPlan full_plan;
    full_plan.tokens = tokens;
    full_plan.seqs = {{.state_slot = slot0, .first_token = 0, .n_tokens = int(T), .start_pos = 0, .kv_pages = pages0}};
    full_plan.all_logits = true;

    const float* d_logits_full = must(q.forward(full_plan, rt, stream.get(), dump_path.c_str()));
    std::vector<float> logits_full(size_t(T * c.n_vocab));
    am::gpu::copy_async(logits_full.data(), d_logits_full, logits_full.size() * sizeof(float), stream);
    stream.sync();
    for (float v : logits_full)
        REQUIRE(std::isfinite(v));

    // Verify dump_dir output via DumpReader
    {
        const am::test::DumpReader dr = must(am::test::DumpReader::open(dump_path));
        CHECK(dr.n_tokens() == T);
        CHECK(dr.tokens() == tokens);
        CHECK(dr.has("model.input_embed"));
        CHECK(dr.has("hc_init"));
        CHECK(dr.has("ple_embd"));
        CHECK(dr.has("l_last-0"));
        CHECK(dr.has("l_last-3"));
        CHECK(dr.has("result_norm"));
        CHECK(dr.has("result_output"));
        CHECK(dr.read_f32("result_output") == logits_full);
    }

    // 2. Chunked prefill (4 tokens) + 4 decode steps (1 token each) in slot 1 / page 1
    // (T=8 crosses mmvq->mmq in MoE down while T=4/1 use mmvq, so allow small quant-path drift.)
    const int slot1 = states.allocate();
    const int page1 = kv.allocate();
    REQUIRE(slot1 >= 0);
    REQUIRE(page1 >= 0);
    states.reset(slot1, stream);
    const int32_t page1_ids[1] = {page1};
    const am::test::OneTable pages1(page1_ids);

    std::vector<float> logits_chunked(size_t(T * c.n_vocab));
    {
        am::StepPlan p;
        p.tokens = std::span(tokens).subspan(0, 4);
        p.seqs = {{.state_slot = slot1, .first_token = 0, .n_tokens = 4, .start_pos = 0, .kv_pages = pages1}};
        p.all_logits = true;
        const float* d_out = must(q.forward(p, rt, stream.get()));
        am::gpu::copy_async(logits_chunked.data(), d_out, size_t(4 * c.n_vocab) * sizeof(float), stream);
    }
    for (int pos = 4; pos < int(T); ++pos) {
        am::StepPlan p;
        p.tokens = std::span(tokens).subspan(size_t(pos), 1);
        p.seqs = {{
            .state_slot = slot1,
            .first_token = 0,
            .n_tokens = 1,
            .start_pos = pos,
            .kv_pages = pages1,
            .seq = &view,
        }};
        p.all_logits = false;
        const float* d_out = must(q.forward(p, rt, stream.get()));
        am::gpu::copy_async(logits_chunked.data() + size_t(pos * c.n_vocab), d_out, size_t(c.n_vocab) * sizeof(float),
                            stream);
    }
    stream.sync();

    double sum_diff2 = 0.0, sum_ref2 = 0.0;
    for (size_t i = 0; i < logits_full.size(); ++i) {
        const double d = double(logits_chunked[i]) - double(logits_full[i]);
        sum_diff2 += d * d;
        sum_ref2 += double(logits_full[i]) * double(logits_full[i]);
    }
    const double rel_rms = sum_ref2 > 0.0 ? std::sqrt(sum_diff2 / sum_ref2) : std::sqrt(sum_diff2);
    CHECK(rel_rms < 2e-2);

    // 3. Same-path (all mmvq) state continuity: T=4 single-shot vs 2 + 1 + 1 must agree tightly.
    states.reset(slot0, stream);
    states.reset(slot1, stream);
    std::vector<float> logits_4(size_t(4 * c.n_vocab));
    {
        am::StepPlan p;
        p.tokens = std::span(tokens).subspan(0, 4);
        p.seqs = {{.state_slot = slot0, .first_token = 0, .n_tokens = 4, .start_pos = 0, .kv_pages = pages0}};
        p.all_logits = true;
        const float* d_out = must(q.forward(p, rt, stream.get()));
        am::gpu::copy_async(logits_4.data(), d_out, logits_4.size() * sizeof(float), stream);
    }
    std::vector<float> logits_211(size_t(4 * c.n_vocab));
    {
        am::StepPlan p;
        p.tokens = std::span(tokens).subspan(0, 2);
        p.seqs = {{.state_slot = slot1, .first_token = 0, .n_tokens = 2, .start_pos = 0, .kv_pages = pages1}};
        p.all_logits = true;
        const float* d_out = must(q.forward(p, rt, stream.get()));
        am::gpu::copy_async(logits_211.data(), d_out, size_t(2 * c.n_vocab) * sizeof(float), stream);
    }
    for (int pos = 2; pos < 4; ++pos) {
        am::StepPlan p;
        p.tokens = std::span(tokens).subspan(size_t(pos), 1);
        p.seqs = {{
            .state_slot = slot1,
            .first_token = 0,
            .n_tokens = 1,
            .start_pos = pos,
            .kv_pages = pages1,
            .seq = &view,
        }};
        p.all_logits = false;
        const float* d_out = must(q.forward(p, rt, stream.get()));
        am::gpu::copy_async(logits_211.data() + size_t(pos * c.n_vocab), d_out, size_t(c.n_vocab) * sizeof(float),
                            stream);
    }
    stream.sync();
    double sd4 = 0.0, sr4 = 0.0;
    for (size_t i = 0; i < logits_4.size(); ++i) {
        const double d = double(logits_211[i]) - double(logits_4[i]);
        sd4 += d * d;
        sr4 += double(logits_4[i]) * double(logits_4[i]);
    }
    const double rel_rms_4 = sr4 > 0.0 ? std::sqrt(sd4 / sr4) : std::sqrt(sd4);
    CHECK(rel_rms_4 < 1e-5);
}

TEST_CASE("Qwen4 decode graph replay picks up new tokens, positions, and state slots") {
    am::gpu::set_device(0);
    must(am::kernels::init());

    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_gguf(dir);
    std::vector<std::string> paths{path};
    const am::GgufModel gguf = must(am::GgufModel::open(paths));
    am::Qwen4 q = must(am::Qwen4::load(gguf, /*device=*/0));
    const am::Qwen4Config& c = q.config();

    const int64_t max_context = 128;
    const int64_t page_tokens = 16;
    const am::StepLimits lim{
        .max_tokens = 16, .max_seqs = 2, .max_context = max_context, .max_logit_rows = 16, .page_tokens = page_tokens};
    am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    must(q.reserve(lim));

    am::ExpertStore store =
        must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
    am::MoeExecutor moe =
        must(am::MoeExecutor::create(store, 0, lim.max_tokens, am::MoeExecutor::cache_floor_bytes(store)));
    am::KvPool kv = must(am::KvPool::create(0, c.kv_geometry(page_tokens), /*n_pages=*/32));
    am::StateSlots states = must(am::StateSlots::create(0, c.state_layout(), /*n_slots=*/4));
    const am::ModelRuntime rt{.moe = &moe, .kv = std::span(&kv, 1), .states = &states};

    // Two sequences with distinct tokens, crossing a KV page boundary (page_tokens = 16).
    const int n_steps = 20;
    std::vector<int32_t> seq_a(n_steps);
    std::vector<int32_t> seq_b(n_steps);
    for (int i = 0; i < n_steps; ++i) {
        seq_a[size_t(i)] = (i * 5 + 3) % c.n_vocab;
        seq_b[size_t(i)] = (i * 7 + 11) % c.n_vocab;
    }
    const std::vector<int32_t> pages_a = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<int32_t> pages_b = {8, 9, 10, 11, 12, 13, 14, 15};
    const am::SequenceView view_a = am::test::text_view(seq_a);
    const am::SequenceView view_b = am::test::text_view(seq_b);

    const am::test::OneTable pt_a(pages_a);
    const am::test::OneTable pt_b(pages_b);
    const auto make_plan = [&](int slot, const am::SequenceView& view, const am::test::OneTable& pages, int pos) {
        am::StepPlan p;
        p.tokens = view.tokens.subspan(size_t(pos), 1);
        p.seqs = {{
            .state_slot = slot,
            .first_token = 0,
            .n_tokens = 1,
            .start_pos = pos,
            .kv_pages = pages,
            .seq = &view,
        }};
        p.all_logits = false;
        return p;
    };

    // 1. Eager reference: interleave slot 0 (seq_a) and slot 1 (seq_b) across all n_steps positions.
    states.reset(0, stream);
    states.reset(1, stream);
    std::vector<std::vector<float>> eager_logits;
    for (int pos = 0; pos < n_steps; ++pos) {
        for (int s = 0; s < 2; ++s) {
            const am::StepPlan p = make_plan(s, s == 0 ? view_a : view_b, s == 0 ? pt_a : pt_b, pos);
            const float* d_out = must(q.forward(p, rt, stream.get()));
            std::vector<float> host(size_t(c.n_vocab));
            am::gpu::copy_async(host.data(), d_out, host.size() * sizeof(float), stream);
            stream.sync();
            eager_logits.push_back(std::move(host));
        }
    }

    // 2. Capture one decode graph (shape bound = max_context) and replay it for every (pos, slot) step.
    states.reset(2, stream);
    states.reset(3, stream);
    const std::vector<int32_t> pages_ga = {16, 17, 18, 19, 20, 21, 22, 23};
    const std::vector<int32_t> pages_gb = {24, 25, 26, 27, 28, 29, 30, 31};
    const am::test::OneTable pt_ga(pages_ga);
    const am::test::OneTable pt_gb(pages_gb);
    const am::StepShape shape{.n_seqs = 1, .n_seq_tokens = 1, .max_context = max_context, .all_logits = false};
    am::gpu::DeviceBuffer logits_dev = must(am::gpu::DeviceBuffer::create(0, size_t(c.n_vocab) * sizeof(float)));

    am::gpu::Graph::begin_capture(stream);
    const float* d_graph_out = must(q.enqueue(shape, rt, stream.get()));
    am::gpu::copy_async(logits_dev.data(), d_graph_out, size_t(c.n_vocab) * sizeof(float), stream);
    am::gpu::Graph graph = must(am::gpu::Graph::end_capture(stream));
    stream.sync();

    const uint64_t captures_after = am::gpu::Graph::capture_count();
    size_t idx = 0;
    for (int pos = 0; pos < n_steps; ++pos) {
        for (int s = 0; s < 2; ++s) {
            const am::StepPlan p = make_plan(2 + s, s == 0 ? view_a : view_b, s == 0 ? pt_ga : pt_gb, pos);
            must(q.prepare(p, rt));
            graph.launch(stream, uint64_t(idx));
            q.fence_staging(stream.get());
            std::vector<float> host(size_t(c.n_vocab));
            am::gpu::copy_async(host.data(), logits_dev.data(), host.size() * sizeof(float), stream);
            stream.sync();
            CAPTURE(pos);
            CAPTURE(s);
            CHECK(host == eager_logits[idx]);
            ++idx;
        }
    }
    CHECK(am::gpu::Graph::capture_count() == captures_after);
}

TEST_CASE("the reference model loads its vision projector and counts it in dense bytes") {
    const std::optional<std::vector<std::string>> paths = am::test::reference_paths();
    if (!paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const std::filesystem::path dir(std::getenv("AUTOMOE_TEST_MODEL_DIR"));
    const std::string mmproj = (dir / "mmproj-BF16.gguf").string();
    REQUIRE_MESSAGE(std::filesystem::exists(mmproj), "mmproj not found: ", mmproj);

    std::vector<std::string> with_vision = *paths;
    with_vision.push_back(mmproj);
    const am::GgufModel model = must(am::GgufModel::open(with_vision));
    CHECK(model.has_mmproj());

    am::Qwen4 q = must(am::Qwen4::load(model, 0));
    REQUIRE(q.has_vision());
    const am::vision::Model* v = q.vision();
    REQUIRE(v != nullptr);
    CHECK(v->path() == mmproj);
    CHECK(v->config().block_count == 27);
    CHECK(v->config().hidden == 1152);
    CHECK(v->weight_bytes() == 902802368);
    CHECK(v->vram_bytes() - v->workspace_bytes() == 902807552); // 256-byte aligned starts
    CHECK(v->workspace_bytes() >= (size_t(850) << 20));          // the fixed tower workspace, sized for 16,384 vision tokens
    CHECK(v->type_summary().find("BF16 x110") != std::string::npos);

    // A few uploaded tensors equal their mapped bytes.
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const auto check_weight = [&](const am::vision::Weight& w) {
        REQUIRE(w.tensor != nullptr);
        REQUIRE(w.data != nullptr);
        const size_t n = std::min<size_t>(4096, w.tensor->bytes);
        std::vector<std::byte> got(n);
        am::gpu::copy_async(got.data(), w.data, n, stream);
        stream.sync();
        CHECK(std::memcmp(got.data(), w.tensor->data, n) == 0);
    };
    check_weight(v->weights().patch_embd[0]);
    check_weight(v->weights().blocks[26].ffn_down_weight);
    check_weight(v->weights().mm2_weight);

    // The Qwen4::encode_image wrapper runs the same tower and rejects an image whose grid does not match its pixels.
    am::vision::Preprocessed image;
    image.width = 128;
    image.height = 96;
    image.grid = {4, 3};
    image.data.resize(size_t(128 * 96 * 3));
    for (size_t i = 0; i < image.data.size(); ++i)
        image.data[i] = float(int(i * 37 % 255)) / 127.5f - 1.0f;
    const size_t embd_bytes = size_t(12 * v->config().projection_dim) * 4;
    const std::vector<std::byte> first = read_device(must(q.encode_image(image, stream.get())), embd_bytes, stream);
    const std::vector<std::byte> second = read_device(must(q.encode_image(image, stream.get())), embd_bytes, stream);
    CHECK(std::memcmp(first.data(), second.data(), embd_bytes) == 0);
    size_t finite = 0;
    for (size_t i = 0; i < embd_bytes / 4; ++i)
        finite += std::isfinite(reinterpret_cast<const float*>(first.data())[i]);
    CHECK(finite == embd_bytes / 4);
    am::vision::Preprocessed wrong = image;
    wrong.grid.nx = 3;
    CHECK_FALSE(q.encode_image(wrong, stream.get()).ok());

    // The dense plan covers the text tensors and the projector.
    uint64_t text_bytes = 0;
    for (const am::TensorInfo& t : model.tensors()) {
        const bool mtp = t.name.starts_with("blk.40.");
        const bool expert = t.name.ends_with("_exps.weight");
        const bool mm = t.file_index == model.mmproj_file();
        const bool ple = t.name == "per_layer_token_embd.weight";
        if (!mtp && !expert && !ple && !mm)
            text_bytes += t.bytes;
    }
    CHECK(q.dense_bytes() >= text_bytes + v->vram_bytes()); // the projector's weights and its workspace
}

TEST_CASE("two images encode independently through the tower's shared staging buffer") {
    const std::optional<std::vector<std::string>> paths = am::test::reference_paths();
    if (!paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const auto root = am::test::data_dir("vision/mmproj-BF16");
    if (!root) {
        am::test::skip("the vision fixtures are not present");
        return;
    }
    const std::filesystem::path model_dir(std::getenv("AUTOMOE_TEST_MODEL_DIR"));
    std::vector<std::string> with_vision = *paths;
    with_vision.push_back((model_dir / "mmproj-BF16.gguf").string());
    const am::GgufModel model = must(am::GgufModel::open(with_vision));
    am::Qwen4 q = must(am::Qwen4::load(model, 0));
    const am::vision::Model* v = q.vision();
    REQUIRE(v != nullptr);
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));

    // Two different images, 4,056 and 770 tokens: the tower's one pinned staging buffer must not carry image 0's
    // pixels into image 1's encode, and each paired result must equal the image's solo encode bit for bit.
    const auto preprocess_fixture = [&](const char* stem, int64_t tokens) {
        const std::filesystem::path dir = *root / stem;
        const std::filesystem::path source = manifest_value(dir, "image");
        REQUIRE_MESSAGE(std::filesystem::exists(source), "source image not found: ", source.string());
        am::vision::Image decoded = must(am::vision::load(read_file_bytes(source)));
        am::vision::Preprocessed prepared = must(am::vision::preprocess(decoded, am::vision::PreprocessConfig{}));
        CHECK(prepared.image_tokens() == tokens);
        return prepared;
    };
    const am::vision::Preprocessed a = preprocess_fixture("san_juan_valley", 4056);
    const am::vision::Preprocessed b = preprocess_fixture("tornado_count_2019", 770);
    const size_t row_bytes = size_t(q.config().n_embd) * sizeof(float);
    const size_t bytes_a = size_t(a.image_tokens()) * row_bytes;
    const size_t bytes_b = size_t(b.image_tokens()) * row_bytes;
    am::gpu::DeviceBuffer solo_a = must(am::gpu::DeviceBuffer::create(0, bytes_a));
    am::gpu::DeviceBuffer solo_b = must(am::gpu::DeviceBuffer::create(0, bytes_b));
    am::gpu::DeviceBuffer pair_a = must(am::gpu::DeviceBuffer::create(0, bytes_a));
    am::gpu::DeviceBuffer pair_b = must(am::gpu::DeviceBuffer::create(0, bytes_b));
    must(q.encode_image_copy(a, static_cast<float*>(solo_a.data()), stream.get()));
    must(q.encode_image_copy(b, static_cast<float*>(solo_b.data()), stream.get()));
    must(q.encode_image_copy(a, static_cast<float*>(pair_a.data()), stream.get()));
    must(q.encode_image_copy(b, static_cast<float*>(pair_b.data()), stream.get()));
    CHECK(read_device(solo_a.data(), bytes_a, stream) == read_device(pair_a.data(), bytes_a, stream));
    CHECK(read_device(solo_b.data(), bytes_b, stream) == read_device(pair_b.data(), bytes_b, stream));
}

TEST_CASE("a prefill chunk that starts inside an image copies only its subrange") {
    const std::optional<std::vector<std::string>> paths = am::test::reference_paths();
    if (!paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const std::filesystem::path model_dir(std::getenv("AUTOMOE_TEST_MODEL_DIR"));
    std::vector<std::string> with_vision = *paths;
    with_vision.push_back((model_dir / "mmproj-BF16.gguf").string());
    const am::GgufModel model = must(am::GgufModel::open(with_vision));
    am::Qwen4 q = must(am::Qwen4::load(model, 0));
    const am::Qwen4Config& c = q.config();
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));

    // Four text cells, vision_start, a 4x3 image (12 cells), vision_end, seven text cells: 25 cells total.
    constexpr int kFirstImage = 5;
    constexpr int kImageTokens = 12;
    std::vector<int32_t> tokens{248045, 846, 198, 248045, 248053};
    tokens.resize(tokens.size() + kImageTokens, 248056);
    tokens.push_back(248054);
    for (const int32_t id : {198, 248045, 74455, 198, 248068, 13, 198})
        tokens.push_back(id);
    const int64_t T = int64_t(tokens.size());
    REQUIRE(T == 25);
    std::vector<int32_t> flat_positions(size_t(4 * T));
    std::vector<std::array<int32_t, 4>> positions(static_cast<size_t>(T));
    for (int64_t i = 0; i < T; ++i) {
        std::array<int32_t, 4> p{};
        if (i >= kFirstImage && i < kFirstImage + kImageTokens) {
            const int row = int(i - kFirstImage) / 4;
            const int col = int(i - kFirstImage) % 4;
            p = {5, 5 + row, 5 + col, 0};
        } else if (i < kFirstImage) {
            p = {int32_t(i), int32_t(i), int32_t(i), 0};
        } else {
            const int32_t pos = 10 + int32_t(i - (kFirstImage + kImageTokens + 1));
            p = {pos, pos, pos, 0};
        }
        positions[size_t(i)] = p;
        for (int s = 0; s < 4; ++s)
            flat_positions[size_t(4 * i + s)] = p[size_t(s)];
    }
    // The history: the model derives each token's indexer block-first position and PLE predecessors from it.
    const am::SequenceView view{.id = 1, .tokens = tokens, .prompt_positions = positions, .n_prompt = T, .gen_pos0 = T};

    am::vision::Preprocessed image;
    image.width = 128;
    image.height = 96;
    image.grid = {4, 3};
    image.data.resize(size_t(image.width) * image.height * 3);
    for (size_t i = 0; i < image.data.size(); ++i)
        image.data[i] = float(int(i * 37 % 255)) / 127.5f - 1.0f;

    am::ExpertStore store =
        must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
    am::MoeExecutor moe = must(am::MoeExecutor::create(store, 0, int(T), am::MoeExecutor::cache_floor_bytes(store)));
    am::KvPool kv = must(am::KvPool::create(0, c.kv_geometry(64), 2));
    am::StateSlots states = must(am::StateSlots::create(0, c.state_layout(), 2));
    must(q.reserve({.max_tokens = int(T), .max_seqs = 1, .max_context = 64, .max_logit_rows = 1, .page_tokens = 64}));
    const am::ModelRuntime rt{.moe = &moe, .kv = std::span(&kv, 1), .states = &states};

    am::gpu::DeviceBuffer embeddings =
        must(am::gpu::DeviceBuffer::create(0, size_t(kImageTokens) * size_t(c.n_embd) * sizeof(float)));
    must(q.encode_image_copy(image, static_cast<float*>(embeddings.data()), stream.get()));
    std::vector<int32_t> image_cells;
    for (int32_t r = 0; r < kImageTokens; ++r)
        image_cells.push_back(kFirstImage + r);
    const am::ImageSlice slice{.cells = image_cells,
                               .embeddings = {static_cast<const float*>(embeddings.data()), nullptr}};

    am::test::TempDir dir;
    const std::filesystem::path full_dir = dir.path / "full";
    const std::filesystem::path chunk_dir = dir.path / "chunk";
    std::filesystem::create_directories(full_dir);
    std::filesystem::create_directories(chunk_dir);
    const int page_full = kv.allocate();
    const int page_chunk = kv.allocate();
    REQUIRE(page_full >= 0);
    REQUIRE(page_chunk >= 0);
    const am::test::OneTable pt_full(std::span<const int32_t>(&page_full, 1));
    const am::test::OneTable pt_chunk(std::span<const int32_t>(&page_chunk, 1));
    const int slot_full = states.allocate();
    const int slot_chunk = states.allocate();
    REQUIRE(slot_full >= 0);
    REQUIRE(slot_chunk >= 0);

    // The reference: the whole prompt in one chunk.
    am::StepPlan full;
    full.tokens = tokens;
    full.seqs = {{.state_slot = slot_full,
                  .first_token = 0,
                  .n_tokens = int(T),
                  .start_pos = 0,
                  .start_tok = 0,
                  .positions = flat_positions,
                  .kv_pages = pt_full,
                  .seq = &view,
                  .snapshot_slot = -1,
                  .snapshot_tok = -1,
                  .images = std::span<const am::ImageSlice>(&slice, 1)}};
    must(q.forward(full, rt, stream.get(), full_dir.string().c_str()));

    // Chunks [0, 10) and [10, 25): the second starts at image row 5, so its splice copy has src_row = 5.
    am::StepPlan first;
    first.tokens = std::span(tokens).first(10);
    first.seqs = {{.state_slot = slot_chunk,
                   .first_token = 0,
                   .n_tokens = 10,
                   .start_pos = 0,
                   .start_tok = 0,
                   .positions = std::span(flat_positions).first(40),
                   .kv_pages = pt_chunk,
                   .seq = &view,
                   .snapshot_slot = -1,
                   .snapshot_tok = -1,
                   .images = std::span<const am::ImageSlice>(&slice, 1)}};
    must(q.forward(first, rt, stream.get()));
    am::StepPlan second;
    second.tokens = std::span(tokens).subspan(10);
    second.seqs = {{.state_slot = slot_chunk,
                    .first_token = 0,
                    .n_tokens = int(T) - 10,
                    .start_pos = positions[10][0],
                    .start_tok = 10,
                    .positions = std::span(flat_positions).subspan(40),
                    .kv_pages = pt_chunk,
                    .seq = &view,
                    .snapshot_slot = -1,
                    .snapshot_tok = -1,
                    .images = std::span<const am::ImageSlice>(&slice, 1)}};
    must(q.forward(second, rt, stream.get(), chunk_dir.string().c_str()));


    const am::test::DumpReader full_dump = must(am::test::DumpReader::open(full_dir));
    const am::test::DumpReader chunk_dump = must(am::test::DumpReader::open(chunk_dir));
    const std::vector<float> full_embed = full_dump.read_f32("model.input_embed");
    const std::vector<float> chunk_embed = chunk_dump.read_f32("model.input_embed");
    REQUIRE(full_embed.size() == size_t(c.n_embd) * size_t(T));
    REQUIRE(chunk_embed.size() == size_t(c.n_embd) * size_t(T - 10));
    // Cells 10..16 are image rows 5..11 in both dumps; they must be identical.
    CHECK(std::memcmp(full_embed.data() + 10 * c.n_embd, chunk_embed.data(), 7 * size_t(c.n_embd) * sizeof(float)) ==
          0);
}

TEST_CASE("Qwen4::forward splices an image into explicit non-contiguous cells across chunks") {
    am::gpu::set_device(0);
    must(am::kernels::init());
    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_gguf(dir);
    const am::GgufModel model = must(am::GgufModel::open(std::vector<std::string>{path}));
    am::Qwen4 q = must(am::Qwen4::load(model, 0));
    const am::Qwen4Config& c = q.config();
    am::ExpertStore store =
        must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
    am::MoeExecutor moe = must(am::MoeExecutor::create(store, 0, 16, am::MoeExecutor::cache_floor_bytes(store)));
    am::KvPool kv = must(am::KvPool::create(0, c.kv_geometry(16), 4));
    am::StateSlots states = must(am::StateSlots::create(0, c.state_layout(), 2));
    must(q.reserve({.max_tokens = 16, .max_seqs = 1, .max_context = 64, .max_logit_rows = 16, .page_tokens = 16}));
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const am::ModelRuntime rt{.moe = &moe, .kv = std::span(&kv, 1), .states = &states};

    // 10 cells with a 3x2 image (6 rows) on cells {1,2,4,5,7,8}; cells 3 and 6 are row-break tokens and stay text.
    constexpr int kTokens = 10;
    const std::vector<int32_t> tokens(kTokens, 1);
    const std::vector<int32_t> image_cells{1, 2, 4, 5, 7, 8};
    std::vector<int32_t> flat_positions(size_t(4 * kTokens));
    for (int i = 0; i < kTokens; ++i)
        for (int s = 0; s < 4; ++s)
            flat_positions[size_t(4 * i + s)] = i;
    const size_t row_floats = size_t(c.n_embd);
    std::vector<float> host_embeddings(image_cells.size() * row_floats);
    for (size_t r = 0; r < image_cells.size(); ++r)
        for (size_t d = 0; d < row_floats; ++d)
            host_embeddings[r * row_floats + d] = float(int64_t(r) * 1000 + int64_t(d)) + 0.5f;
    am::gpu::DeviceBuffer embeddings =
        must(am::gpu::DeviceBuffer::create(0, host_embeddings.size() * sizeof(float)));
    am::gpu::copy_async(embeddings.data(), host_embeddings.data(), host_embeddings.size() * sizeof(float), stream);
    stream.sync();
    const am::ImageSlice slice{.cells = image_cells,
                               .embeddings = {static_cast<const float*>(embeddings.data()), nullptr}};

    const int page_full = kv.allocate();
    const int page_chunk = kv.allocate();
    REQUIRE(page_full >= 0);
    REQUIRE(page_chunk >= 0);
    const am::test::OneTable pages_full(std::span<const int32_t>(&page_full, 1));
    const am::test::OneTable pages_chunk(std::span<const int32_t>(&page_chunk, 1));
    const int slot_full = states.allocate();
    const int slot_chunk = states.allocate();
    REQUIRE(slot_full >= 0);
    REQUIRE(slot_chunk >= 0);
    states.reset(slot_full, stream);
    states.reset(slot_chunk, stream);

    const std::filesystem::path full_dir = dir.path / "cells_full";
    const std::filesystem::path chunk_dir = dir.path / "cells_chunk";
    std::filesystem::create_directories(full_dir);
    std::filesystem::create_directories(chunk_dir);
    am::StepPlan full;
    full.tokens = tokens;
    full.seqs = {{.state_slot = slot_full,
                  .first_token = 0,
                  .n_tokens = kTokens,
                  .start_pos = 0,
                  .start_tok = 0,
                  .positions = flat_positions,
                  .kv_pages = pages_full,
                  .images = std::span<const am::ImageSlice>(&slice, 1)}};
    must(q.forward(full, rt, stream.get(), full_dir.string().c_str()));

    // Chunks [0, 4) (image rows 1, 2) and [4, 10) (image rows 4, 5, 7, 8).
    am::StepPlan first;
    first.tokens = std::span(tokens).first(4);
    first.seqs = {{.state_slot = slot_chunk,
                   .first_token = 0,
                   .n_tokens = 4,
                   .start_pos = 0,
                   .start_tok = 0,
                   .positions = std::span(flat_positions).first(16),
                   .kv_pages = pages_chunk,
                   .images = std::span<const am::ImageSlice>(&slice, 1)}};
    must(q.forward(first, rt, stream.get()));
    am::StepPlan second;
    second.tokens = std::span(tokens).subspan(4);
    second.seqs = {{.state_slot = slot_chunk,
                    .first_token = 0,
                    .n_tokens = kTokens - 4,
                    .start_pos = 4,
                    .start_tok = 4,
                    .positions = std::span(flat_positions).subspan(16),
                    .kv_pages = pages_chunk,
                    .images = std::span<const am::ImageSlice>(&slice, 1)}};
    must(q.forward(second, rt, stream.get(), chunk_dir.string().c_str()));

    const am::test::DumpReader full_dump = must(am::test::DumpReader::open(full_dir));
    const am::test::DumpReader chunk_dump = must(am::test::DumpReader::open(chunk_dir));
    const std::vector<float> full_embed = full_dump.read_f32("model.input_embed");
    const std::vector<float> chunk_embed = chunk_dump.read_f32("model.input_embed");
    REQUIRE(full_embed.size() == size_t(kTokens) * row_floats);
    REQUIRE(chunk_embed.size() == size_t(kTokens - 4) * row_floats);
    // The second chunk's rows match the full prefill's cells 4..9.
    CHECK(std::memcmp(chunk_embed.data(), full_embed.data() + 4 * row_floats,
                      chunk_embed.size() * sizeof(float)) == 0);
    // Every image cell holds its embedding row; break cells do not.
    for (size_t r = 0; r < image_cells.size(); ++r) {
        const float* got = full_embed.data() + size_t(image_cells[r]) * row_floats;
        CHECK(std::memcmp(got, host_embeddings.data() + r * row_floats, row_floats * sizeof(float)) == 0);
    }

    // Unsorted cells are rejected by the model too.
    const std::vector<int32_t> bad_cells{2, 1, 4, 5, 7, 8};
    const am::ImageSlice bad{.cells = bad_cells,
                             .embeddings = {static_cast<const float*>(embeddings.data()), nullptr}};
    am::StepPlan bad_plan = full;
    bad_plan.seqs[0].images = std::span<const am::ImageSlice>(&bad, 1);
    const auto bad_result = q.forward(bad_plan, rt, stream.get());
    REQUIRE_FALSE(bad_result.ok());
    CHECK(bad_result.error().message.find("strictly increasing") != std::string::npos);
}
