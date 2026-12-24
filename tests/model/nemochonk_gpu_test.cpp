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
#include "kernels/sampler.h"
#include "model/nemochonk/mtp_draft.h"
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
    std::optional<am::gpu::ChunkPool> pool;
    std::optional<am::MoeExecutor> moe;
    std::optional<am::KvPool> kv;
    std::optional<am::StateSlots> states;

    static std::unique_ptr<Rig> create(const std::vector<std::string>& paths, bool load_mtp = false,
                                       am::KvType kv_type = am::KvType::F16, int max_tokens = 16, int max_seqs = 4,
                                       int64_t max_context = 256, bool stream_prefill = false) {
        auto r = std::make_unique<Rig>();
        am::gpu::set_device(0);
        must(am::kernels::init());
        r->gguf.emplace(must(am::GgufModel::open(paths)));
        r->model.emplace(must(am::Nemochonk::load(*r->gguf, 0, 0, 1, load_mtp, 64, kv_type)));
        am::Nemochonk& m = *r->model;
        if (!m.moe_layers().empty()) {
            r->store.emplace(
                must(am::ExpertStore::load(m.moe_layers(), am::detect_cpu(), am::test::default_ram_budget())));
            const size_t cache = am::MoeExecutor::cache_floor_bytes(*r->store);
            if (stream_prefill) {
                r->pool.emplace(must(am::gpu::ChunkPool::create(0, size_t(128) << 20)));
                r->moe.emplace(must(am::MoeExecutor::create(*r->store, *r->pool, /*max_decode_tokens=*/8, cache, cache,
                                                             /*max_prefill_tokens=*/max_tokens)));
                const int sub = std::min(max_tokens, 4096);
                must(r->moe->resize_prefill(sub, /*need_stream_buf=*/true));
            } else {
                r->moe.emplace(must(am::MoeExecutor::create(*r->store, 0, max_tokens, cache)));
            }
        }
        const am::KvGeometry geom = m.config().kv_geometry(64, m.has_mtp(), kv_type);
        const int pages = std::max(16, int((max_context + 63) / 64));
        r->kv.emplace(must(am::KvPool::create(0, geom, pages)));
        r->states.emplace(must(am::StateSlots::create(0, m.config().state_layout(), max_seqs * 2)));
        must(m.reserve({.max_tokens = max_tokens,
                        .max_seqs = max_seqs,
                        .max_context = max_context,
                        .max_logit_rows = max_tokens,
                        .page_tokens = 64}));
        return r;
    }

    static std::unique_ptr<Rig> create(const std::string& path, bool load_mtp = false,
                                       am::KvType kv_type = am::KvType::F16, int max_tokens = 16, int max_seqs = 4,
                                       int64_t max_context = 256, bool stream_prefill = false) {
        return create(std::vector<std::string>{path}, load_mtp, kv_type, max_tokens, max_seqs, max_context,
                      stream_prefill);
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

TEST_CASE("NemoChonk span prefill matches chunk-major prefill and snapshots inside a sub-chunk") {
    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_nemochonk(dir);
    auto rig = Rig::create(path, /*load_mtp=*/false, am::KvType::F16, /*max_tokens=*/4130, /*max_seqs=*/4,
                           /*max_context=*/32768, /*stream_prefill=*/true);
    am::Nemochonk& m = *rig->model;
    const int vocab = m.config().n_vocab;
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    constexpr int kT = 4130;
    constexpr int kSnap = 3000;
    std::vector<int32_t> tokens(static_cast<size_t>(kT), 0);
    for (int i = 0; i < kT; ++i)
        tokens[size_t(i)] = int32_t((i * 7 + 3) % 32);
    const int n_pages = (kT + 63) / 64;
    auto alloc_pages = [&] {
        std::vector<int32_t> pages(static_cast<size_t>(n_pages), 0);
        for (int i = 0; i < n_pages; ++i)
            pages[size_t(i)] = rig->kv->allocate();
        return pages;
    };
    auto forward_chunk = [&](int slot, int64_t start, int n, std::vector<int32_t>& pages, bool all_logits,
                             int snap_slot, int64_t snap_tok) {
        std::array<std::span<const int32_t>, 1> table{std::span<const int32_t>(pages)};
        am::StepPlan p;
        p.tokens = std::span(tokens).subspan(size_t(start), size_t(n));
        p.all_logits = all_logits;
        p.seqs = {{.state_slot = slot,
                   .first_token = 0,
                   .n_tokens = n,
                   .start_pos = start,
                   .start_tok = start,
                   .kv_pages = am::KvPageTables(table.data(), 1),
                   .snapshot_slot = snap_slot,
                   .snapshot_tok = snap_tok}};
        return must(m.forward(p, rig->rt(), stream.get()));
    };

    const int ref = rig->states->allocate();
    const int span = rig->states->allocate();
    rig->states->reset(ref, stream);
    rig->states->reset(span, stream);
    std::vector<int32_t> pages_ref = alloc_pages();
    std::vector<int32_t> pages_span = alloc_pages();

    // Reference: chunk-major prefill of the same sequence in two sub-cap chunks.
    constexpr int kC1 = 2050;
    (void)forward_chunk(ref, 0, kC1, pages_ref, false, -1, -1);
    const float* d_ref = forward_chunk(ref, kC1, kT - kC1, pages_ref, false, -1, -1);
    const std::vector<float> ref_logits = read_f32(d_ref, size_t(vocab), stream);

    const float* d_span = forward_chunk(span, 0, kT, pages_span, false, -1, -1);
    const std::vector<float> span_logits = read_f32(d_span, size_t(vocab), stream);
    CHECK(rel_rms_between(span_logits, ref_logits) < 1e-4);

    // Snapshot at cell kSnap inside the second activation sub-chunk, restore, and decode that cell's token.
    const int chunk_slot = rig->states->allocate();
    const int snap_slot = rig->states->allocate();
    const int restore = rig->states->allocate();
    rig->states->reset(chunk_slot, stream);
    rig->states->reset(snap_slot, stream);
    rig->states->reset(restore, stream);
    std::vector<int32_t> pages_chunk = alloc_pages();
    (void)forward_chunk(chunk_slot, 0, kT, pages_chunk, false, snap_slot, kSnap);
    rig->states->copy(restore, snap_slot, stream);

    // Reference state after exactly kSnap tokens, then decode token kSnap on both.
    const int ref_snap = rig->states->allocate();
    rig->states->reset(ref_snap, stream);
    std::vector<int32_t> pages_snap_ref = alloc_pages();
    (void)forward_chunk(ref_snap, 0, kSnap, pages_snap_ref, false, -1, -1);
    const float* d_ref_tok = forward_chunk(ref_snap, kSnap, 1, pages_snap_ref, false, -1, -1);
    const std::vector<float> ref_tok = read_f32(d_ref_tok, size_t(vocab), stream);
    const float* d_rest = forward_chunk(restore, kSnap, 1, pages_chunk, false, -1, -1);
    const std::vector<float> rest_tok = read_f32(d_rest, size_t(vocab), stream);
    CHECK(rel_rms_between(rest_tok, ref_tok) < 1e-4);
}

TEST_CASE("NemoChonk span prefill triggers at 4096 tokens and keeps the full MTP readout") {
    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_nemochonk(dir, /*with_mtp=*/true);
    auto ref = Rig::create(path, /*load_mtp=*/true, am::KvType::F16, /*max_tokens=*/4130, /*max_seqs=*/4,
                           /*max_context=*/32768, /*stream_prefill=*/true);
    auto span = Rig::create(path, /*load_mtp=*/true, am::KvType::F16, /*max_tokens=*/4130, /*max_seqs=*/4,
                            /*max_context=*/32768, /*stream_prefill=*/true);
    am::Nemochonk& mr = *ref->model;
    am::Nemochonk& ms = *span->model;
    REQUIRE(mr.has_mtp());
    REQUIRE(ms.has_mtp());
    CHECK(ms.prefill_step_capacity() == 2065);

    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const int64_t E = ms.config().n_embd;
    const int vocab = ms.config().n_vocab;
    constexpr int64_t kT = 4096; // exactly the span-path minimum: one activation sub-chunk
    std::vector<int32_t> tokens(static_cast<size_t>(kT), 0);
    for (int64_t i = 0; i < kT; ++i)
        tokens[size_t(i)] = int32_t((i * 11 + 5) % 32);
    const int n_pages = int((kT + 1 + 63) / 64);
    auto alloc_pages = [&](Rig& rig) {
        std::vector<int32_t> pages(static_cast<size_t>(n_pages), 0);
        for (int i = 0; i < n_pages; ++i)
            pages[size_t(i)] = rig.kv->allocate();
        return pages;
    };
    auto forward_chunk = [&](Rig& rig, int slot, int64_t start, int64_t n, std::vector<int32_t>& pages) {
        std::array<std::span<const int32_t>, 1> table{std::span<const int32_t>(pages)};
        am::StepPlan p;
        p.tokens = std::span(tokens).subspan(size_t(start), size_t(n));
        p.seqs = {{.state_slot = slot,
                   .first_token = 0,
                   .n_tokens = int(n),
                   .start_pos = start,
                   .start_tok = start,
                   .kv_pages = am::KvPageTables(table.data(), 1)}};
        return must(rig.model->forward(p, rig.rt(), stream.get()));
    };

    const int ref_slot = ref->states->allocate();
    const int span_slot = span->states->allocate();
    ref->states->reset(ref_slot, stream);
    span->states->reset(span_slot, stream);
    std::vector<int32_t> pages_ref = alloc_pages(*ref);
    std::vector<int32_t> pages_span = alloc_pages(*span);

    // Normal chunk-major path as the reference; both chunks stay below the span minimum.
    constexpr int64_t kC1 = 2050;
    (void)forward_chunk(*ref, ref_slot, 0, kC1, pages_ref);
    std::vector<float> h_ref(static_cast<size_t>(kT * E));
    {
        const auto head = read_f32(mr.h_nextn_ptr(), size_t(kC1 * E), stream);
        std::copy(head.begin(), head.end(), h_ref.begin());
    }
    const float* d_ref = forward_chunk(*ref, ref_slot, kC1, kT - kC1, pages_ref);
    const std::vector<float> ref_logits = read_f32(d_ref, size_t(vocab), stream);
    {
        const auto tail = read_f32(mr.h_nextn_ptr(), size_t((kT - kC1) * E), stream);
        std::copy(tail.begin(), tail.end(), h_ref.begin() + size_t(kC1 * E));
    }

    const float* d_span = forward_chunk(*span, span_slot, 0, kT, pages_span);
    const std::vector<float> span_logits = read_f32(d_span, size_t(vocab), stream);
    const std::vector<float> h_span = read_f32(ms.h_nextn_ptr(), size_t(kT * E), stream);
    CHECK(rel_rms_between(span_logits, ref_logits) < 1e-4);
    CHECK(rel_rms_between(h_span, h_ref) < 1e-4);

    // MTP post-prefill consumes the span's last hidden row and matches the chunk-major reference.
    const std::vector<int32_t> next{7};
    std::array<std::span<const int32_t>, 1> ref_table{std::span<const int32_t>(pages_ref)};
    std::array<std::span<const int32_t>, 1> span_table{std::span<const int32_t>(pages_span)};
    am::StepPlan mp_ref;
    mp_ref.tokens = next;
    mp_ref.seqs = {{.state_slot = ref_slot,
                    .first_token = 0,
                    .n_tokens = 1,
                    .start_pos = kT,
                    .start_tok = kT,
                    .kv_pages = am::KvPageTables(ref_table.data(), 1)}};
    am::StepPlan mp_span;
    mp_span.tokens = next;
    mp_span.seqs = {{.state_slot = span_slot,
                     .first_token = 0,
                     .n_tokens = 1,
                     .start_pos = kT,
                     .start_tok = kT,
                     .kv_pages = am::KvPageTables(span_table.data(), 1)}};
    auto h_ref_last = must(am::gpu::DeviceBuffer::create(0, size_t(E) * sizeof(float)));
    am::gpu::copy_async(h_ref_last.data(), h_ref.data() + size_t((kT - 1) * E), size_t(E) * sizeof(float), stream);
    const float* d_mtp_ref = must(mr.mtp_forward(mp_ref, static_cast<const float*>(h_ref_last.data()), ref->rt(),
                                                  stream.get(), true, nullptr));
    const std::vector<float> mtp_ref = read_f32(d_mtp_ref, size_t(vocab), stream);
    const float* d_mtp_span = must(ms.mtp_forward(mp_span, ms.h_nextn_ptr() + size_t((kT - 1) * E), span->rt(),
                                                   stream.get(), true, nullptr));
    const std::vector<float> mtp_span = read_f32(d_mtp_span, size_t(vocab), stream);
    CHECK(rel_rms_between(mtp_span, mtp_ref) < 1e-4);
}

TEST_CASE("NemoChonk span MTP post-prefill slices passes at prefill_step_capacity") {
    am::test::TempDir dir;
    const std::string path = am::test::write_forward_tiny_nemochonk(dir, /*with_mtp=*/true);
    auto rig = Rig::create(path, /*load_mtp=*/true, am::KvType::F16, /*max_tokens=*/4130, /*max_seqs=*/4,
                           /*max_context=*/32768, /*stream_prefill=*/true);
    am::Nemochonk& m = *rig->model;
    REQUIRE(m.has_mtp());
    constexpr int64_t kT = 4130;
    const int64_t cap = m.prefill_step_capacity();
    MESSAGE("prefill_step_capacity ", cap);
    CHECK(cap == 2065); // balanced 4130-token span splits into two 2065-token sub-chunks
    CHECK(m.prefill_moe_tokens(int(kT)) == cap);

    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const int64_t E = m.config().n_embd;
    const int vocab = m.config().n_vocab;
    std::vector<int32_t> tokens(static_cast<size_t>(kT), 0);
    for (int64_t i = 0; i < kT; ++i)
        tokens[size_t(i)] = int32_t((i * 13 + 7) % 32);
    const int n_pages = int((kT + 63) / 64);
    std::vector<int32_t> pages(static_cast<size_t>(n_pages), 0);
    for (int i = 0; i < n_pages; ++i)
        pages[size_t(i)] = rig->kv->allocate();
    const int slot = rig->states->allocate();
    rig->states->reset(slot, stream);
    std::array<std::span<const int32_t>, 1> table{std::span<const int32_t>(pages)};

    am::StepPlan target;
    target.tokens = tokens;
    target.seqs = {{.state_slot = slot,
                    .first_token = 0,
                    .n_tokens = int(kT),
                    .start_pos = 0,
                    .start_tok = 0,
                    .kv_pages = am::KvPageTables(table.data(), 1)}};
    const float* d_logits = must(m.forward(target, rig->rt(), stream.get()));
    (void)read_f32(d_logits, size_t(vocab), stream);
    REQUIRE(m.h_nextn_ptr() != nullptr);

    // mtp_forward does not split internally: reject more tokens than one activation sub-chunk even when the span
    // check would compute a balanced sub-chunk size below the MoE executor limit.
    am::StepPlan too_long;
    too_long.tokens = std::span(tokens).subspan(0, 4129);
    too_long.seqs = {{.state_slot = slot,
                      .first_token = 0,
                      .n_tokens = 4129,
                      .start_pos = 0,
                      .start_tok = 0,
                      .kv_pages = am::KvPageTables(table.data(), 1)}};
    CHECK_FALSE(m.mtp_forward(too_long, m.h_nextn_ptr(), rig->rt(), stream.get(), false, nullptr).ok());

    // Mimic MtpDraft::after_prefill: first token with the zero hidden row, then one post-prefill slice of exactly
    // prefill_step_capacity() tokens.
    auto zero_h = must(am::gpu::DeviceBuffer::create(0, size_t(E) * sizeof(float)));
    const std::vector<float> zeros(size_t(E), 0.0f);
    am::gpu::copy_async(zero_h.data(), zeros.data(), zeros.size() * sizeof(float), stream);
    am::StepPlan p1;
    p1.tokens = std::span(tokens).first(1);
    p1.seqs = {{.state_slot = slot,
                .first_token = 0,
                .n_tokens = 1,
                .start_pos = 0,
                .start_tok = 0,
                .kv_pages = am::KvPageTables(table.data(), 1)}};
    must(m.mtp_forward(p1, static_cast<const float*>(zero_h.data()), rig->rt(), stream.get(), false, nullptr));

    am::StepPlan p2;
    p2.tokens = std::span(tokens).subspan(1, size_t(cap));
    p2.seqs = {{.state_slot = slot,
                .first_token = 0,
                .n_tokens = int(cap),
                .start_pos = 1,
                .start_tok = 1,
                .kv_pages = am::KvPageTables(table.data(), 1)}};
    const float* d_mtp = must(m.mtp_forward(p2, m.h_nextn_ptr(), rig->rt(), stream.get(), true, nullptr));
    const std::vector<float> mtp_logits = read_f32(d_mtp, size_t(vocab), stream);
    for (float v : mtp_logits)
        CHECK(std::isfinite(v));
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

TEST_CASE("NemoChonk MTP uses narrower output.weight and split prepare/enqueue matches mtp_forward") {
    am::test::TempDir dir;
    const std::string target_path = am::test::write_forward_tiny_nemochonk(dir, /*with_mtp=*/false, /*mtp_pre_norm=*/true,
                                                                           /*all_f32=*/true);
    const std::string draft_path = am::test::write_forward_tiny_nemochonk(
        dir, /*with_mtp=*/false, /*mtp_pre_norm=*/true, /*all_f32=*/false, 32, /*mtp_only=*/true,
        /*draft_shared_tensors=*/true);
    auto rig = Rig::create(std::vector<std::string>{target_path, draft_path}, /*load_mtp=*/true, am::KvType::F16, 16, 4,
                           256, false);
    am::Nemochonk& m = *rig->model;
    REQUIRE(m.has_mtp());
    REQUIRE(m.weights().global.output.tensor->type == am::QuantType::F32);
    REQUIRE(m.weights().mtp.output.tensor != nullptr);
    CHECK(m.weights().mtp.output.tensor->type == am::QuantType::Q8_0);

    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const std::vector<int32_t> tokens{1, 2, 3, 4, 5};
    const int slot = rig->states->allocate();
    const int page = rig->kv->allocate();
    rig->states->reset(slot, stream);
    am::ModelRuntime rt = rig->rt();
    must(m.forward(one_seq_plan(std::span(tokens).first(4), slot, 0, 0, page, false), rt, stream.get()));
    const int64_t E = m.config().n_embd;
    const int64_t V = m.config().n_vocab;
    auto d_h = must(am::gpu::DeviceBuffer::create(0, size_t(E) * sizeof(float)));
    auto d_h_in = must(am::gpu::DeviceBuffer::create(0, size_t(E) * sizeof(float)));
    am::gpu::copy_async(d_h_in.data(), m.h_nextn_ptr() + size_t(3 * E), size_t(E) * sizeof(float), stream);

    HeldPlan mp = one_seq_plan(std::span(tokens).subspan(4, 1), slot, 4, 4, page, false);
    const float* d_logits =
        must(m.mtp_forward(mp, static_cast<const float*>(d_h_in.data()), rt, stream.get(), true,
                           static_cast<float*>(d_h.data())));
    const std::vector<float> got_logits = read_f32(d_logits, size_t(V), stream);

    // Confirm logits match mtp.output and differ from global.output.
    auto d_ref_mtp = must(am::gpu::DeviceBuffer::create(0, size_t(V) * sizeof(float)));
    auto d_ref_global = must(am::gpu::DeviceBuffer::create(0, size_t(V) * sizeof(float)));
    const size_t ws_bytes = std::max(
        am::kernels::matmul_workspace_bytes(m.weights().mtp.output.tensor->type, E, 1),
        am::kernels::matmul_workspace_bytes(m.weights().global.output.tensor->type, E, 1));
    auto d_ws = must(am::gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
    am::kernels::matmul(m.weights().mtp.output.view(), static_cast<const float*>(d_h.data()),
                        static_cast<float*>(d_ref_mtp.data()), 1, {d_ws.data(), d_ws.bytes()}, stream.get());
    am::kernels::matmul(m.weights().global.output.view(), static_cast<const float*>(d_h.data()),
                        static_cast<float*>(d_ref_global.data()), 1, {d_ws.data(), d_ws.bytes()}, stream.get());
    const std::vector<float> ref_mtp = read_f32(static_cast<const float*>(d_ref_mtp.data()), size_t(V), stream);
    const std::vector<float> ref_global = read_f32(static_cast<const float*>(d_ref_global.data()), size_t(V), stream);
    CHECK(got_logits == ref_mtp);
    CHECK(rel_rms_between(got_logits, ref_global) > 1e-3);

    // Split prepare_mtp + enqueue_mtp + fence_staging matches mtp_forward bit-exactly.
    const am::StepShape sh = must(m.prepare_mtp(mp, rt, true));
    const float* d_split =
        must(m.enqueue_mtp(sh, static_cast<const float*>(d_h_in.data()), rt, stream.get(), true, nullptr));
    m.fence_staging(stream.get());
    const std::vector<float> split_logits = read_f32(d_split, size_t(V), stream);
    CHECK(split_logits == got_logits);
}

TEST_CASE("NemoChonk MtpDraft graphs T=1 draft and catchup bit-exactly across context buckets") {
    constexpr int64_t kMaxCtx = 70000;
    am::test::TempDir dir;
    const std::string path =
        am::test::write_forward_tiny_nemochonk(dir, /*with_mtp=*/true, /*mtp_pre_norm=*/true, /*all_f32=*/true);
    auto graphed_rig = Rig::create(path, /*load_mtp=*/true, am::KvType::F16, 16, 2, kMaxCtx);
    auto eager_rig = Rig::create(path, /*load_mtp=*/true, am::KvType::F16, 16, 2, kMaxCtx);
    am::Nemochonk& mg = *graphed_rig->model;
    am::Nemochonk& me = *eager_rig->model;
    const int64_t E = mg.config().n_embd;
    const int64_t V = mg.config().n_vocab;
    const int n_cand = std::min(am::kernels::kDraftCandidates, int(V));

    am::gpu::Stream sg = must(am::gpu::Stream::create(0));
    am::gpu::Stream se = must(am::gpu::Stream::create(0));
    am::gpu::Stream* sg_ptr = &sg;
    const am::DraftConfig dcfg{.kind = "mtp", .n_max = 2, .p_min = 0.0f};
    std::unique_ptr<am::nemochonk::MtpDraft> drafter =
        must(am::nemochonk::MtpDraft::create({{.model = &mg, .device = 0}}, dcfg));
    must(drafter->bind({.streams = std::span(&sg_ptr, 1), .max_seqs = 2, .max_step_tokens = 16, .shared_rounds = true}));
    must(drafter->on_admit(0, 0));

    const int n_pages = int((kMaxCtx + 63) / 64);
    std::vector<int32_t> pages_g(static_cast<size_t>(n_pages), 0), pages_e(static_cast<size_t>(n_pages), 0);
    for (int i = 0; i < n_pages; ++i) {
        pages_g[size_t(i)] = graphed_rig->kv->allocate();
        pages_e[size_t(i)] = eager_rig->kv->allocate();
    }
    // Zero-fill KV slabs so the long-bucket indexer scan over cells [0, 65536) sees identical values on both rigs.
    for (Rig* r : {graphed_rig.get(), eager_rig.get()}) {
        const size_t np = size_t(r->kv->n_pages());
        am::gpu::memset_async(r->kv->k_base(0), 0, np * size_t(r->kv->k_page_stride_bytes()), sg);
    }
    sg.sync();
    const std::array<std::span<const int32_t>, 1> tab_g{std::span<const int32_t>(pages_g)};
    const std::array<std::span<const int32_t>, 1> tab_e{std::span<const int32_t>(pages_e)};
    const int slot_g = graphed_rig->states->allocate();
    const int slot_e = eager_rig->states->allocate();
    graphed_rig->states->reset(slot_g, sg);
    eager_rig->states->reset(slot_e, se);

    const am::ModelRuntime rtg = graphed_rig->rt();
    const am::ModelRuntime rte = eager_rig->rt();

    auto e_params = must(am::gpu::PinnedBuffer::create(sizeof(am::kernels::SamplingParams)));
    auto e_id = must(am::gpu::PinnedBuffer::create(sizeof(int32_t)));
    auto e_cands = must(am::gpu::PinnedBuffer::create(size_t(n_cand) * (sizeof(int32_t) + sizeof(float))));
    auto e_ws = must(am::gpu::DeviceBuffer::create(0, am::kernels::draft_sample_workspace_bytes(1, int(V))));
    auto e_h0 = must(am::gpu::DeviceBuffer::create(0, size_t(E) * sizeof(float)));
    auto e_h1 = must(am::gpu::DeviceBuffer::create(0, size_t(E) * sizeof(float)));
    auto* e_cids = static_cast<int32_t*>(e_cands.host());
    auto* e_cq = reinterpret_cast<float*>(e_cids + n_cand);

    const am::kernels::SamplingParams sampling{.temperature = 0.8f, .top_k = 8, .top_p = 0.9f, .seed = 123, .step = 5};

    auto check_bucket = [&](int64_t start_tok, int expected_new_captures) {
        CAPTURE(start_tok);
        std::vector<int32_t> tokens(size_t(start_tok + 16), 1);
        for (int i = 0; i < 16; ++i)
            tokens[size_t(start_tok + i)] = int32_t((i * 5 + 3) % V);

        const std::span<const int32_t> prefill_toks = std::span(tokens).subspan(size_t(start_tok), 4);
        am::StepPlan pg;
        pg.tokens = prefill_toks;
        pg.seqs = {{.state_slot = slot_g,
                    .first_token = 0,
                    .n_tokens = 4,
                    .start_pos = start_tok,
                    .start_tok = start_tok,
                    .kv_pages = tab_g}};
        am::StepPlan pe = pg;
        pe.seqs[0].state_slot = slot_e;
        pe.seqs[0].kv_pages = tab_e;
        graphed_rig->states->reset(slot_g, sg);
        eager_rig->states->reset(slot_e, se);
        must(mg.forward(pg, rtg, sg.get()));
        must(me.forward(pe, rte, se.get()));
        sg.sync();
        se.sync();
        must(drafter->on_admit(0, start_tok));
        must(drafter->on_target_step({.kind = am::TargetStep::Kind::Prefill,
                                      .seq = 0,
                                      .state_slot = slot_g,
                                      .cell = start_tok,
                                      .pos = start_tok,
                                      .n_tokens = 4,
                                      .plan = &pg,
                                      .rts = std::span(&rtg, 1)}));

        // Eager prefill population matching MtpDraft::after_prefill (copy h_nextn_ptr before ep1 overwrites b.x).
        auto zero_h = must(am::gpu::DeviceBuffer::create(0, size_t(E) * sizeof(float)));
        auto e_h_prefill = must(am::gpu::DeviceBuffer::create(0, size_t(3 * E) * sizeof(float)));
        am::gpu::memset_async(zero_h.data(), 0, size_t(E) * sizeof(float), se);
        am::gpu::copy_async(e_h_prefill.data(), me.h_nextn_ptr(), size_t(3 * E) * sizeof(float), se);
        am::gpu::copy_async(e_h0.data(), me.h_nextn_ptr() + size_t(3 * E), size_t(E) * sizeof(float), se);
        am::StepPlan ep1;
        ep1.tokens = prefill_toks.first(1);
        ep1.seqs = {{.state_slot = slot_e,
                     .first_token = 0,
                     .n_tokens = 1,
                     .start_pos = start_tok,
                     .start_tok = start_tok,
                     .kv_pages = tab_e}};
        must(me.mtp_forward(ep1, static_cast<const float*>(zero_h.data()), rte, se.get(), false, nullptr));
        am::StepPlan ep2;
        ep2.tokens = prefill_toks.subspan(1, 3);
        ep2.seqs = {{.state_slot = slot_e,
                     .first_token = 0,
                     .n_tokens = 3,
                     .start_pos = start_tok + 1,
                     .start_tok = start_tok + 1,
                     .kv_pages = tab_e}};
        must(me.mtp_forward(ep2, static_cast<const float*>(e_h_prefill.data()), rte, se.get(), false, nullptr));
        se.sync();

        const uint64_t before_draft = am::gpu::Graph::capture_count();
        std::array<int32_t, 2> st_toks{};
        std::vector<int32_t> st_cids(size_t(2 * n_cand));
        std::vector<float> st_cq(size_t(2 * n_cand));
        am::DraftStaging staging{.tokens = st_toks.data(), .cand_ids = st_cids.data(), .cand_q = st_cq.data(),
                                 .n_cand = n_cand};
        am::DraftQuery q{.seq = 0,
                         .state_slot = slot_g,
                         .n_done = start_tok + 4,
                         .next_pos = start_tok + 4,
                         .max_k = 2,
                         .tokens = tokens,
                         .sampling = sampling,
                         .rts = std::span(&rtg, 1),
                         .map_cells = [&](int64_t) { return am::KvPageTables(tab_g.data(), 1); }};
        const am::Proposal prop1 = drafter->propose(q, staging);
        REQUIRE(prop1.outcome == am::DraftOutcome::Proposed);
        REQUIRE(prop1.n == 2);
        const uint64_t after_draft = am::gpu::Graph::capture_count();
        CHECK(int(after_draft - before_draft) == expected_new_captures);

        // Compare both drafted tokens and full candidate distributions bit-exactly with eager path.
        for (int j = 0; j < 2; ++j) {
            const int32_t in_tok = j == 0 ? tokens[size_t(start_tok + 4)] : *static_cast<const int32_t*>(e_id.host());
            am::StepPlan ed;
            ed.tokens = std::span(&in_tok, 1);
            ed.seqs = {{.state_slot = slot_e,
                        .first_token = 0,
                        .n_tokens = 1,
                        .start_pos = start_tok + 4 + j,
                        .start_tok = start_tok + 4 + j,
                        .kv_pages = tab_e}};
            const am::StepShape sh = must(me.prepare_mtp(ed, rte, true));
            const float* d_logits = must(me.enqueue_mtp(sh, static_cast<const float*>(j == 0 ? e_h0.data() : e_h1.data()),
                                                       rte, se.get(), true, static_cast<float*>(e_h1.data())));
            auto* sp = static_cast<am::kernels::SamplingParams*>(e_params.host());
            *sp = sampling;
            sp->step += uint64_t(j);
            am::kernels::sample_draft(d_logits, 1, int(V),
                                      static_cast<const am::kernels::SamplingParams*>(e_params.device_ptr()),
                                      static_cast<int32_t*>(e_id.device_ptr()), nullptr,
                                      static_cast<int32_t*>(e_cands.device_ptr()),
                                      reinterpret_cast<float*>(static_cast<int32_t*>(e_cands.device_ptr()) + n_cand),
                                      n_cand, e_ws.data(), e_ws.bytes(), se.get());
            me.fence_staging(se.get());
            se.sync();
            CHECK(st_toks[size_t(j)] == *static_cast<const int32_t*>(e_id.host()));
            for (int c = 0; c < n_cand; ++c) {
                CHECK(st_cids[size_t(j * n_cand + c)] == e_cids[c]);
                CHECK(st_cq[size_t(j * n_cand + c)] == e_cq[c]);
            }
        }

        // Replaying the same bucket (catchup + draft) must not capture any additional graph.
        // Re-run mg.forward first because prop1 overwrote mg's shared b.x (h_nextn_ptr()).
        graphed_rig->states->reset(slot_g, sg);
        must(mg.forward(pg, rtg, sg.get()));
        sg.sync();
        must(drafter->on_admit(0, start_tok));
        must(drafter->on_target_step({.kind = am::TargetStep::Kind::Prefill,
                                      .seq = 0,
                                      .state_slot = slot_g,
                                      .cell = start_tok,
                                      .pos = start_tok,
                                      .n_tokens = 4,
                                      .plan = &pg,
                                      .rts = std::span(&rtg, 1)}));
        const am::Proposal prop2 = drafter->propose(q, staging);
        CHECK(prop2.outcome == am::DraftOutcome::Proposed);
        CHECK(am::gpu::Graph::capture_count() == after_draft);
    };

    // Short bucket (<= 65536): captures catchup (during after_prefill) + draft = 2 graphs.
    check_bucket(0, 1);
    // Long bucket (> 65536): captures catchup + draft = 2 graphs; draft adds 1.
    check_bucket(65536, 1);
    CHECK(am::gpu::Graph::capture_count() >= 4);
}
