// Synthetic NemoChonk GPU tests: a tiny model covering every block kind exercises prefill/decode, layer and head
// hooks, concurrent GDP state, verify/commit, prefix snapshots, Q8_0 KV and inline MTP plumbing.
#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/page_tables.h"
#include "../support/ram_budget.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/wide_residual.h"
#include "kernels/kernels.h"
#include "model/nemochonk/nemochonk.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"
#include "runtime/state_slots.h"
#include "tiny_nemochonk.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <doctest.h>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

using am::test::must;

namespace {

struct Rig {
    std::optional<am::GgufModel> gguf;
    std::optional<am::Nemochonk> model;
    std::optional<am::ExpertStore> store;
    std::optional<am::MoeExecutor> moe;
    std::optional<am::KvPool> kv;
    std::optional<am::StateSlots> states;

    static std::unique_ptr<Rig> create(const std::string& path, bool load_mtp = false,
                                       am::KvType kv_type = am::KvType::F16, int max_tokens = 16, int max_seqs = 4,
                                       int64_t max_context = 256) {
        auto r = std::make_unique<Rig>();
        am::gpu::set_device(0);
        must(am::kernels::init());
        r->gguf.emplace(must(am::GgufModel::open(std::vector<std::string>{path})));
        r->model.emplace(must(am::Nemochonk::load(*r->gguf, 0, 0, 1, load_mtp, 64, kv_type)));
        am::Nemochonk& m = *r->model;
        if (!m.moe_layers().empty()) {
            r->store.emplace(
                must(am::ExpertStore::load(m.moe_layers(), am::detect_cpu(), am::test::default_ram_budget())));
            r->moe.emplace(
                must(am::MoeExecutor::create(*r->store, 0, max_tokens, am::MoeExecutor::cache_floor_bytes(*r->store))));
        }
        const am::KvGeometry geom = m.config().kv_geometry(64, m.has_mtp(), kv_type);
        r->kv.emplace(must(am::KvPool::create(0, geom, 16)));
        r->states.emplace(must(am::StateSlots::create(0, m.config().state_layout(), max_seqs * 2)));
        must(m.reserve({.max_tokens = max_tokens,
                        .max_seqs = max_seqs,
                        .max_context = max_context,
                        .max_logit_rows = max_tokens,
                        .page_tokens = 64}));
        return r;
    }

    am::ModelRuntime rt(am::VerifyScratch* vs = nullptr) {
        return {.moe = moe ? &*moe : nullptr, .kv = std::span(&*kv, 1), .states = &*states, .verify_scratch = vs};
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
    std::vector<int32_t> page;
    std::array<std::span<const int32_t>, 1> table{};
    am::StepPlan plan;

    HeldPlan(std::span<const int32_t> tokens, int slot, int64_t start_pos, int64_t start_tok, int32_t pg,
             bool all_logits) {
        page = {pg};
        table[0] = page;
        plan.tokens = tokens;
        plan.seqs = {{.state_slot = slot,
                      .first_token = 0,
                      .n_tokens = int(tokens.size()),
                      .start_pos = start_pos,
                      .start_tok = start_tok,
                      .kv_pages = table}};
        plan.all_logits = all_logits;
    }
    HeldPlan(HeldPlan&& o) noexcept : page(std::move(o.page)), plan(std::move(o.plan)) {
        table[0] = page;
        plan.seqs[0].kv_pages = table;
    }
    HeldPlan(const HeldPlan&) = delete;
    HeldPlan& operator=(const HeldPlan&) = delete;
    HeldPlan& operator=(HeldPlan&&) = delete;
    operator const am::StepPlan&() const { return plan; }
};

HeldPlan one_seq_plan(std::span<const int32_t> tokens, int slot, int64_t start_pos, int64_t start_tok, int32_t page,
                      bool all_logits) {
    return HeldPlan(tokens, slot, start_pos, start_tok, page, all_logits);
}

} // namespace

TEST_CASE("NemoChonk tiny forward runs every block kind and agrees between prefill, decode and layer hooks") {
    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_nemochonk(dir);
    auto rig = Rig::create(path);
    am::Nemochonk& m = *rig->model;
    const int vocab = m.config().n_vocab;
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const std::vector<int32_t> tokens{1, 2, 3, 4, 5, 6, 7, 8};
    const int64_t T = int64_t(tokens.size());
    const int slot = rig->states->allocate();
    const int page = rig->kv->allocate();
    rig->states->reset(slot, stream);
    am::ModelRuntime rt = rig->rt();

    HeldPlan full = one_seq_plan(tokens, slot, 0, 0, page, /*all_logits=*/true);
    const float* d_full = must(m.forward(full, rt, stream.get()));
    const std::vector<float> logits_full = read_f32(d_full, size_t(T * vocab), stream);
    for (float v : logits_full)
        CHECK(std::isfinite(v));
    CHECK(logits_full.size() == size_t(T * vocab));

    // Chunked prefill (4 tokens) + 4 one-token decodes.
    const int slot2 = rig->states->allocate();
    const int page2 = rig->kv->allocate();
    rig->states->reset(slot2, stream);
    std::vector<float> logits_chunked(size_t(T * vocab), 0.0f);
    {
        HeldPlan p = one_seq_plan(std::span(tokens).first(4), slot2, 0, 0, page2, true);
        const float* d = must(m.forward(p, rt, stream.get()));
        const std::vector<float> v = read_f32(d, size_t(4 * vocab), stream);
        std::copy(v.begin(), v.end(), logits_chunked.begin());
    }
    for (int pos = 4; pos < int(T); ++pos) {
        HeldPlan p = one_seq_plan(std::span(tokens).subspan(size_t(pos), 1), slot2, pos, pos, page2, false);
        const float* d = must(m.forward(p, rt, stream.get()));
        const std::vector<float> v = read_f32(d, size_t(vocab), stream);
        std::copy(v.begin(), v.end(), logits_chunked.begin() + size_t(pos * vocab));
    }
    CHECK(rel_rms_between(logits_chunked, logits_full) < 5e-2);

    // Layer-level isolation hooks chained from the real embedding/stream init reproduce the full forward.
    const int slot3 = rig->states->allocate();
    const int page3 = rig->kv->allocate();
    rig->states->reset(slot3, stream);
    std::vector<int32_t> d_tokens(tokens.begin(), tokens.end());
    auto d_tok_buf = must(am::gpu::DeviceBuffer::create(0, d_tokens.size() * sizeof(int32_t)));
    am::gpu::copy_async(d_tok_buf.data(), d_tokens.data(), d_tokens.size() * sizeof(int32_t), stream);
    auto d_emb = must(am::gpu::DeviceBuffer::create(0, size_t(T * m.config().n_embd) * sizeof(float)));
    auto d_res =
        must(am::gpu::DeviceBuffer::create(0, size_t(T * m.config().n_stream * m.config().n_embd) * sizeof(float)));
    const am::DenseWeight& te = m.weights().global.token_embd;
    am::kernels::get_rows(te.tensor->type, te.data, am::row_bytes(*am::quant_info(te.tensor->type), m.config().n_embd),
                          m.config().n_embd, static_cast<const int32_t*>(d_tok_buf.data()), T,
                          static_cast<float*>(d_emb.data()), stream.get());
    am::kernels::wide_residual_init(static_cast<const float*>(d_emb.data()), static_cast<float*>(d_res.data()),
                                    m.config().n_embd, m.config().n_stream, T, stream.get());
    HeldPlan layer_plan = one_seq_plan(tokens, slot3, 0, 0, page3, false);
    for (int il = 0; il < m.n_layers(); ++il)
        CHECK(m.forward_layer_for_test(il, layer_plan.plan, rt, static_cast<float*>(d_res.data()), stream.get()).ok());
    HeldPlan head_plan = one_seq_plan(tokens, slot3, 0, 0, page3, true);
    const float* d_hook =
        must(m.forward_head_for_test(head_plan.plan, static_cast<const float*>(d_res.data()), stream.get()));
    const std::vector<float> logits_hook = read_f32(d_hook, size_t(T * vocab), stream);
    CHECK(rel_rms_between(logits_hook, logits_full) < 1e-3);

    // Activation dump names follow the llama.cpp fixture naming for every block kind and the head.
    const int slot4 = rig->states->allocate();
    const int page4 = rig->kv->allocate();
    rig->states->reset(slot4, stream);
    HeldPlan dump_plan = one_seq_plan(tokens, slot4, 0, 0, page4, true);
    const std::filesystem::path dump_path = dir.file("nemo_dump");
    must(m.forward(dump_plan.plan, rt, stream.get(), dump_path.c_str()));
    const am::test::DumpReader dump = must(am::test::DumpReader::open(dump_path));
    CHECK(dump.has("attn_norm-0"));
    CHECK(dump.has("l_out-0"));
    CHECK(dump.has("l_out-1"));
    CHECK(dump.has("l_out-2"));
    CHECK(dump.has("l_out-3"));
    CHECK(dump.has("result_norm"));
    CHECK(dump.has("result_output"));
    CHECK(dump.read_f32("result_output").size() == size_t(T * vocab));
}

TEST_CASE("NemoChonk concurrent sequences keep independent GDP state and KV") {
    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_nemochonk(dir);
    auto rig = Rig::create(path);
    am::Nemochonk& m = *rig->model;
    const int vocab = m.config().n_vocab;
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const std::vector<int32_t> a{1, 4, 7, 10, 13, 16};
    const std::vector<int32_t> b{2, 5, 8, 11, 14, 17};
    am::ModelRuntime rt = rig->rt();

    // Two sequences prefilled in one batch of 4 tokens, then decoded together for one token.
    const int sa = rig->states->allocate();
    const int sb = rig->states->allocate();
    const int pa = rig->kv->allocate();
    const int pb = rig->kv->allocate();
    rig->states->reset(sa, stream);
    rig->states->reset(sb, stream);
    std::vector<int32_t> batch_tokens;
    batch_tokens.insert(batch_tokens.end(), a.begin(), a.begin() + 4);
    batch_tokens.insert(batch_tokens.end(), b.begin(), b.begin() + 4);
    std::vector<int32_t> table_a{pa}, table_b{pb};
    am::test::OneTable ta(table_a), tb(table_b);
    {
        am::StepPlan p;
        p.tokens = batch_tokens;
        p.seqs = {{.state_slot = sa, .first_token = 0, .n_tokens = 4, .start_pos = 0, .kv_pages = ta},
                  {.state_slot = sb, .first_token = 4, .n_tokens = 4, .start_pos = 0, .kv_pages = tb}};
        p.all_logits = true;
        must(m.forward(p, rt, stream.get()));
    }
    const int32_t batch_next[2] = {a[4], b[4]};
    std::vector<float> batch_logits;
    {
        am::StepPlan p;
        p.tokens = batch_next;
        p.seqs = {{.state_slot = sa, .first_token = 0, .n_tokens = 1, .start_pos = 4, .kv_pages = ta},
                  {.state_slot = sb, .first_token = 1, .n_tokens = 1, .start_pos = 4, .kv_pages = tb}};
        p.all_logits = false;
        const float* d = must(m.forward(p, rt, stream.get()));
        batch_logits = read_f32(d, size_t(2 * vocab), stream);
    }

    // Reference: each sequence alone through the same steps.
    const auto single_ref = [&](const std::vector<int32_t>& toks) {
        const int slot = rig->states->allocate();
        const int page = rig->kv->allocate();
        rig->states->reset(slot, stream);
        HeldPlan p = one_seq_plan(std::span(toks).first(4), slot, 0, 0, page, true);
        must(m.forward(p, rt, stream.get()));
        HeldPlan d = one_seq_plan(std::span(toks).subspan(4, 1), slot, 4, 4, page, false);
        const float* out = must(m.forward(d, rt, stream.get()));
        return read_f32(out, size_t(vocab), stream);
    };
    const std::vector<float> ref_a = single_ref(a);
    const std::vector<float> ref_b = single_ref(b);
    const std::vector<float> got_a(batch_logits.begin(), batch_logits.begin() + vocab);
    const std::vector<float> got_b(batch_logits.begin() + vocab, batch_logits.begin() + 2 * vocab);
    CHECK(rel_rms_between(got_a, ref_a) < 5e-2);
    CHECK(rel_rms_between(got_b, ref_b) < 5e-2);
}

TEST_CASE("NemoChonk verify scratch leaves state untouched and commit matches sequential decode") {
    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_nemochonk(dir);
    auto rig = Rig::create(path);
    am::Nemochonk& m = *rig->model;
    const int vocab = m.config().n_vocab;
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const std::vector<int32_t> tokens{1, 2, 3, 4, 5, 6, 7, 8};
    const int slot = rig->states->allocate();
    const int ref = rig->states->allocate();
    const int page = rig->kv->allocate();
    rig->states->reset(slot, stream);
    rig->states->reset(ref, stream);
    am::ModelRuntime rt = rig->rt();

    HeldPlan pre = one_seq_plan(std::span(tokens).first(4), slot, 0, 0, page, true);
    must(m.forward(pre, rt, stream.get()));
    rig->states->copy(ref, slot, stream);

    am::VerifyScratch vs = must(am::VerifyScratch::create(0, rig->states->layout(), 1, 3));
    am::ModelRuntime vrt = rig->rt(&vs);
    HeldPlan vp = one_seq_plan(std::span(tokens).subspan(4, 3), slot, 4, 4, page, true);
    const float* d_verify = must(m.forward(vp, vrt, stream.get()));
    const std::vector<float> verify_logits = read_f32(d_verify, size_t(3 * vocab), stream);

    // Sequential decode from the copied state must match each verify row and mutate the copied slot.
    std::vector<float> seq_logits(size_t(3 * vocab));
    for (int k = 0; k < 3; ++k) {
        HeldPlan p = one_seq_plan(std::span(tokens).subspan(size_t(4 + k), 1), ref, 4 + k, 4 + k, page, false);
        const float* d = must(m.forward(p, rt, stream.get()));
        const std::vector<float> row = read_f32(d, size_t(vocab), stream);
        std::copy(row.begin(), row.end(), seq_logits.begin() + size_t(k * vocab));
    }
    for (int k = 0; k < 3; ++k) {
        const std::vector<float> got(verify_logits.begin() + size_t(k * vocab),
                                     verify_logits.begin() + size_t((k + 1) * vocab));
        const std::vector<float> want(seq_logits.begin() + size_t(k * vocab),
                                      seq_logits.begin() + size_t((k + 1) * vocab));
        CHECK(rel_rms_between(got, want) < 5e-2);
    }

    // Commit L=3 from the verify scratch to the original slot and compare the next token with the sequential state.
    auto d_slot = must(am::gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    auto d_l = must(am::gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    const int32_t s_val = slot, l_val = 3;
    am::gpu::copy_async(d_slot.data(), &s_val, sizeof(int32_t), stream);
    am::gpu::copy_async(d_l.data(), &l_val, sizeof(int32_t), stream);
    rig->states->commit(static_cast<const int32_t*>(d_slot.data()), static_cast<const int32_t*>(d_l.data()), 1, 3, vs,
                        stream);

    HeldPlan next_slot = one_seq_plan(std::span(tokens).subspan(7, 1), slot, 7, 7, page, false);
    const float* ds = must(m.forward(next_slot, rt, stream.get()));
    const std::vector<float> logits_slot = read_f32(ds, size_t(vocab), stream);
    HeldPlan next_ref = one_seq_plan(std::span(tokens).subspan(7, 1), ref, 7, 7, page, false);
    const float* dr = must(m.forward(next_ref, rt, stream.get()));
    const std::vector<float> logits_ref = read_f32(dr, size_t(vocab), stream);
    CHECK(rel_rms_between(logits_slot, logits_ref) < 5e-2);
}

TEST_CASE("NemoChonk prefix snapshot restores GDP state and conv history") {
    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_nemochonk(dir);
    auto rig = Rig::create(path);
    am::Nemochonk& m = *rig->model;
    const int vocab = m.config().n_vocab;
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const std::vector<int32_t> tokens{2, 6, 9, 13, 15, 18, 20, 22};
    am::ModelRuntime rt = rig->rt();

    // Reference: prefill first two tokens, then decode tokens 2..5.
    const int ref = rig->states->allocate();
    const int pref = rig->kv->allocate();
    rig->states->reset(ref, stream);
    must(m.forward(one_seq_plan(std::span(tokens).first(2), ref, 0, 0, pref, true), rt, stream.get()));
    std::vector<float> seq_logits(size_t(4 * vocab));
    for (int k = 0; k < 4; ++k) {
        HeldPlan p = one_seq_plan(std::span(tokens).subspan(size_t(2 + k), 1), ref, 2 + k, 2 + k, pref, false);
        const float* d = must(m.forward(p, rt, stream.get()));
        const std::vector<float> row = read_f32(d, size_t(vocab), stream);
        std::copy(row.begin(), row.end(), seq_logits.begin() + size_t(k * vocab));
    }

    // Snapshot at cell 2 of a 4-token chunk, restore into another slot, and continue on the chunk's pages.
    const int chunk_slot = rig->states->allocate();
    const int snap_slot = rig->states->allocate();
    const int restore = rig->states->allocate();
    const int page = rig->kv->allocate();
    rig->states->reset(chunk_slot, stream);
    rig->states->reset(snap_slot, stream);
    rig->states->reset(restore, stream);
    HeldPlan sp = one_seq_plan(std::span(tokens).first(4), chunk_slot, 0, 0, page, true);
    sp.plan.seqs[0].snapshot_slot = snap_slot;
    sp.plan.seqs[0].snapshot_tok = 2;
    must(m.forward(sp, rt, stream.get()));
    rig->states->copy(restore, snap_slot, stream);
    std::vector<float> restore_logits(size_t(4 * vocab));
    for (int k = 0; k < 4; ++k) {
        HeldPlan p = one_seq_plan(std::span(tokens).subspan(size_t(2 + k), 1), restore, 2 + k, 2 + k, page, false);
        const float* d = must(m.forward(p, rt, stream.get()));
        const std::vector<float> row = read_f32(d, size_t(vocab), stream);
        std::copy(row.begin(), row.end(), restore_logits.begin() + size_t(k * vocab));
    }
    CHECK(rel_rms_between(restore_logits, seq_logits) < 5e-2);
}

TEST_CASE("NemoChonk Q8_0 KV forward works") {
    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_nemochonk(dir);
    auto rig = Rig::create(path, false, am::KvType::Q8_0);
    am::Nemochonk& m = *rig->model;
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const std::vector<int32_t> tokens{3, 5, 7, 9, 11};
    const int slot = rig->states->allocate();
    const int page = rig->kv->allocate();
    rig->states->reset(slot, stream);
    am::ModelRuntime rt = rig->rt();
    HeldPlan p = one_seq_plan(tokens, slot, 0, 0, page, true);
    const float* d = must(m.forward(p, rt, stream.get()));
    const std::vector<float> logits = read_f32(d, size_t(tokens.size() * m.config().n_vocab), stream);
    for (float v : logits)
        CHECK(std::isfinite(v));
    HeldPlan step = one_seq_plan(std::span(tokens).subspan(4, 1), slot, 4, 4, page, false);
    const float* dc = must(m.forward(step, rt, stream.get()));
    const std::vector<float> next = read_f32(dc, size_t(m.config().n_vocab), stream);
    for (float v : next)
        CHECK(std::isfinite(v));
}

TEST_CASE("NemoChonk sparse MQA indexer selection path runs across prefill and decode") {
    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_nemochonk(dir, false, true, false, /*index_top_k=*/4);
    auto rig = Rig::create(path);
    am::Nemochonk& m = *rig->model;
    const int vocab = m.config().n_vocab;
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const std::vector<int32_t> tokens{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23};
    const int slot = rig->states->allocate();
    const int page = rig->kv->allocate();
    rig->states->reset(slot, stream);
    am::ModelRuntime rt = rig->rt();
    HeldPlan full = one_seq_plan(tokens, slot, 0, 0, page, true);
    const float* d = must(m.forward(full.plan, rt, stream.get()));
    const std::vector<float> logits = read_f32(d, size_t(tokens.size() * vocab), stream);
    for (float v : logits)
        CHECK(std::isfinite(v));

    const int slot2 = rig->states->allocate();
    const int page2 = rig->kv->allocate();
    rig->states->reset(slot2, stream);
    HeldPlan p1 = one_seq_plan(std::span(tokens).first(6), slot2, 0, 0, page2, true);
    const float* d1 = must(m.forward(p1.plan, rt, stream.get()));
    const std::vector<float> first = read_f32(d1, size_t(6 * vocab), stream);
    std::vector<float> chunked(size_t(tokens.size() * vocab), 0.0f);
    std::copy(first.begin(), first.end(), chunked.begin());
    for (int pos = 6; pos < int(tokens.size()); ++pos) {
        HeldPlan p = one_seq_plan(std::span(tokens).subspan(size_t(pos), 1), slot2, pos, pos, page2, false);
        const float* dc = must(m.forward(p.plan, rt, stream.get()));
        const std::vector<float> row = read_f32(dc, size_t(vocab), stream);
        std::copy(row.begin(), row.end(), chunked.begin() + size_t(pos * vocab));
    }
    CHECK(rel_rms_between(chunked, logits) < 5e-2);
}

TEST_CASE("NemoChonk inline MTP block plumbing runs with and without ffn_pre_exp_norm") {
    for (bool pre_norm : {true, false}) {
        CAPTURE(pre_norm);
        am::test::TempDir dir;
        const std::string path = am::test::write_forward_tiny_nemochonk(dir, /*with_mtp=*/true, pre_norm);
        auto rig = Rig::create(path, /*load_mtp=*/true);
        am::Nemochonk& m = *rig->model;
        REQUIRE(m.has_mtp());
        REQUIRE(m.moe_layers().size() == 3);
        const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
        const std::vector<int32_t> tokens{1, 2, 3, 4, 5};
        const int slot = rig->states->allocate();
        const int page = rig->kv->allocate();
        rig->states->reset(slot, stream);
        am::ModelRuntime rt = rig->rt();
        const float* target_logits =
            must(m.forward(one_seq_plan(std::span(tokens).first(4), slot, 0, 0, page, false), rt, stream.get()));
        const std::vector<float> tlog = read_f32(target_logits, size_t(m.config().n_vocab), stream);
        for (float v : tlog)
            CHECK(std::isfinite(v));
        REQUIRE(m.h_nextn_ptr() != nullptr);

        HeldPlan mp = one_seq_plan(std::span(tokens).subspan(4, 1), slot, 4, 4, page, false);
        auto d_h = must(am::gpu::DeviceBuffer::create(0, size_t(m.config().n_embd) * sizeof(float)));
        const float* h_last = m.h_nextn_ptr() + size_t(3 * m.config().n_embd);
        const float* d_mtp =
            must(m.mtp_forward(mp, h_last, rt, stream.get(), /*need_logits=*/true, static_cast<float*>(d_h.data())));
        const std::vector<float> mtp_logits = read_f32(d_mtp, size_t(m.config().n_vocab), stream);
        const std::vector<float> h_out =
            read_f32(static_cast<const float*>(d_h.data()), size_t(m.config().n_embd), stream);
        for (float v : mtp_logits)
            CHECK(std::isfinite(v));
        for (float v : h_out)
            CHECK(std::isfinite(v));

        // A single-token target step leaves h_nextn_ptr() at b.x row 0, which MTP's token-embedding gather would
        // overwrite if h_dev were read too late.
        const int slot_alias = rig->states->allocate();
        const int page_alias = rig->kv->allocate();
        rig->states->reset(slot_alias, stream);
        HeldPlan single = one_seq_plan(std::span(tokens).first(1), slot_alias, 0, 0, page_alias, false);
        must(m.forward(single.plan, rt, stream.get()));
        const std::vector<float> h_host = read_f32(m.h_nextn_ptr(), size_t(m.config().n_embd), stream);
        auto d_hcopy = must(am::gpu::DeviceBuffer::create(0, h_host.size() * sizeof(float)));
        am::gpu::copy_async(d_hcopy.data(), h_host.data(), h_host.size() * sizeof(float), stream);
        const int page_alias2 = rig->kv->allocate();
        HeldPlan mp_alias = one_seq_plan(std::span(tokens).first(1), slot_alias, 0, 0, page_alias, false);
        const float* d_alias = must(m.mtp_forward(mp_alias.plan, m.h_nextn_ptr(), rt, stream.get(), true, nullptr));
        const std::vector<float> logits_alias = read_f32(d_alias, size_t(m.config().n_vocab), stream);
        HeldPlan mp_copy = one_seq_plan(std::span(tokens).first(1), slot_alias, 0, 0, page_alias2, false);
        const float* d_copy = must(
            m.mtp_forward(mp_copy.plan, static_cast<const float*>(d_hcopy.data()), rt, stream.get(), true, nullptr));
        const std::vector<float> logits_copy = read_f32(d_copy, size_t(m.config().n_vocab), stream);
        CHECK(rel_rms_between(logits_alias, logits_copy) < 1e-4);
    }
}
