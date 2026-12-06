// Dense upload, expert store, and Qwen4::forward on the tiny synthetic model.
#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/qwen4.h"
#include "runtime/moe.h"
#include "runtime/state.h"
#include "tiny_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using am::test::must;

namespace {

std::vector<std::byte> read_device(const void* src, size_t bytes, const am::gpu::Stream& stream) {
    std::vector<std::byte> out(bytes);
    am::gpu::copy_async(out.data(), src, bytes, stream);
    stream.sync();
    return out;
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
    CHECK(q.dense_bytes() >= tensor_bytes);
    CHECK(q.dense_bytes() < tensor_bytes + 256 * n_dense);

    const am::ExpertStore store = must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu()));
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
            bank_bytes += t->bytes;
        }
    }
    CHECK(store.bytes() == bank_bytes);
}

namespace {

// Writes a small but matmul-valid synthetic qwen4exp GGUF (n_in multiples of 256, finite weights) for forward tests.
std::string write_forward_tiny_gguf(const am::test::TempDir& dir) {
    constexpr int n_embd = 256, hc = 2, hc_dim = hc * n_embd, hc_rank = 256;
    constexpr int n_head = 4, n_head_kv = 2, head_dim = 64, index_heads = 2, index_dim = 64, ratio = 4;
    constexpr int ssm_conv = 4, ssm_state = 64, ssm_k_heads = 2, ssm_v_heads = 4;
    constexpr int key_dim = ssm_k_heads * ssm_state, value_dim = ssm_v_heads * ssm_state;
    constexpr int conv_dim = 2 * key_dim + value_dim;
    constexpr int n_expert = 4, expert_ffn = 256, shared_ffn = 256, n_vocab = 32;
    constexpr int ple_ngram = 3, ple_heads_per_ngram = 2, ple_heads = 4, ple_dim = 64, ple_conv = 4;
    constexpr int ple_rows = 48;
    const std::vector<bool> gdn = {true, true, true, false};

    am::test::GgufWriter w;
    auto q = [](const char* s) { return std::string("qwen4exp.") + s; };
    w.str("general.architecture", "qwen4exp");
    w.u32(q("block_count"), uint32_t(gdn.size()));
    w.u32(q("context_length"), 4096);
    w.u32(q("embedding_length"), n_embd);
    w.u32(q("attention.head_count"), n_head);
    w.u32(q("attention.head_count_kv"), n_head_kv);
    w.array<int32_t>(q("rope.dimension_sections"), am::GgufType::I32, {3, 3, 2, 0});
    w.scalar<float>(q("rope.freq_base"), am::GgufType::F32, 1e7f);
    w.scalar<float>(q("attention.layer_norm_rms_epsilon"), am::GgufType::F32, 1e-6f);
    w.u32(q("expert_count"), n_expert);
    w.u32(q("expert_used_count"), 2);
    w.u32(q("attention.key_length"), head_dim);
    w.u32(q("attention.value_length"), head_dim);
    w.u32(q("expert_feed_forward_length"), expert_ffn);
    w.u32(q("expert_shared_feed_forward_length"), shared_ffn);
    w.u32(q("ssm.conv_kernel"), ssm_conv);
    w.u32(q("ssm.state_size"), ssm_state);
    w.u32(q("ssm.group_count"), ssm_k_heads);
    w.u32(q("ssm.time_step_rank"), ssm_v_heads);
    w.u32(q("ssm.inner_size"), value_dim);
    std::vector<uint8_t> recurrent;
    std::vector<int32_t> ratios;
    for (bool is_gdn : gdn) {
        recurrent.push_back(is_gdn ? 1 : 0);
        ratios.push_back(is_gdn ? 0 : ratio);
    }
    w.array<uint8_t>(q("attention.recurrent_layers"), am::GgufType::Bool, recurrent);
    w.u32(q("rope.dimension_count"), 16);
    w.u32(q("hyper_connection.count"), hc);
    w.u32(q("hyper_connection.low_rank"), hc_rank);
    w.u32(q("attention.indexer.head_count"), index_heads);
    w.u32(q("attention.indexer.key_length"), index_dim);
    w.u32(q("attention.indexer.top_k"), 64);
    w.array<int32_t>(q("attention.compress_ratios"), am::GgufType::I32, ratios);
    w.array<int32_t>(q("ple.layers"), am::GgufType::I32, {1});
    w.u32(q("ple.ngram_size"), ple_ngram);
    w.u32(q("ple.heads_per_ngram"), ple_heads_per_ngram);
    w.u32(q("ple.conv_kernel"), ple_conv);
    w.u32(q("ple.eos_token_id"), 5);
    w.u32(q("ple.image_token_id"), 6);
    w.u32(q("embedding_length_per_layer_input"), ple_dim);
    w.array<uint64_t>(q("ple.layer_multipliers"), am::GgufType::U64, {3, 5, 7});
    w.array<uint64_t>(q("ple.head_offsets"), am::GgufType::U64, {0, 10, 20, 30});
    w.array<uint64_t>(q("ple.head_vocab_sizes"), am::GgufType::U64, {10, 10, 10, 10});
    std::vector<std::string> toks;
    for (int i = 0; i < n_vocab; ++i)
        toks.push_back("t" + std::to_string(i));
    w.str_array("tokenizer.ggml.tokens", toks);

    using Q = am::QuantType;
    w.tensor("token_embd.weight", Q::Q8_0, {n_embd, n_vocab});
    w.tensor("output.weight", Q::Q8_0, {n_embd, n_vocab});
    w.tensor("output_hc_norm.weight", Q::F32, {hc_dim});
    w.tensor("output_hc_down.weight", Q::Q8_0, {hc_dim, hc_rank});
    w.tensor("output_hc_up.weight", Q::Q8_0, {hc_rank, hc_dim});
    w.tensor("per_layer_token_embd.weight", Q::Q8_0, {ple_dim, ple_rows});
    for (int il = 0; il < int(gdn.size()); ++il) {
        const auto n = [&](const char* part) { return "blk." + std::to_string(il) + "." + part; };
        for (const char* mixer : {"attn", "ffn"}) {
            const std::string hcn = std::string("hc_") + mixer;
            w.tensor(n((hcn + "_norm.weight").c_str()), Q::F32, {hc_dim});
            w.tensor(n((hcn + "_down_inject.weight").c_str()), Q::Q8_0, {hc_dim, hc_rank + hc});
            w.tensor(n((hcn + "_up.weight").c_str()), Q::Q8_0, {hc_rank, hc_dim});
        }
        if (gdn[size_t(il)]) {
            w.tensor(n("attn_qkv_gate.weight"), Q::Q8_0, {n_embd, conv_dim + value_dim});
            w.tensor(n("ssm_beta_alpha.weight"), Q::Q8_0, {n_embd, 2 * ssm_v_heads});
            w.tensor(n("ssm_conv1d.weight"), Q::F32, {ssm_conv, conv_dim});
            w.tensor(n("ssm_dt.bias"), Q::F32, {ssm_v_heads});
            w.tensor(n("ssm_a"), Q::F32, {ssm_v_heads});
            w.tensor(n("ssm_norm.weight"), Q::F32, {ssm_state});
            w.tensor(n("ssm_out.weight"), Q::Q8_0, {value_dim, n_embd});
        } else {
            w.tensor(n("attn_q.weight"), Q::Q8_0, {n_embd, 2 * n_head * head_dim});
            w.tensor(n("attn_k.weight"), Q::Q8_0, {n_embd, n_head_kv * head_dim});
            w.tensor(n("attn_v.weight"), Q::Q8_0, {n_embd, n_head_kv * head_dim});
            w.tensor(n("attn_output.weight"), Q::Q8_0, {n_head * head_dim, n_embd});
            w.tensor(n("attn_q_norm.weight"), Q::F32, {head_dim});
            w.tensor(n("attn_k_norm.weight"), Q::F32, {head_dim});
            w.tensor(n("indexer.q_proj.weight"), Q::BF16, {n_embd, index_heads * index_dim});
            w.tensor(n("indexer.k_proj.weight"), Q::BF16, {n_embd, index_dim});
            w.tensor(n("indexer.q_norm.weight"), Q::F32, {index_dim});
            w.tensor(n("indexer.k_norm.weight"), Q::F32, {index_dim});
        }
        if (il == 1) {
            w.tensor(n("ple_key.weight"), Q::BF16, {ple_heads * ple_dim, hc_dim});
            w.tensor(n("ple_value.weight"), Q::BF16, {ple_heads * ple_dim, n_embd});
            w.tensor(n("ple_norm_key.weight"), Q::F32, {hc_dim});
            w.tensor(n("ple_norm_query.weight"), Q::F32, {hc_dim});
            w.tensor(n("ple_norm_conv.weight"), Q::F32, {hc_dim});
            w.tensor(n("ple_conv1d.weight"), Q::F16, {ple_conv, hc_dim});
        }
        w.tensor(n("ffn_gate_inp.weight"), Q::F32, {n_embd, n_expert});
        w.tensor(n("ffn_gate_inp_shexp.weight"), Q::F32, {n_embd});
        w.tensor(n("ffn_gate_shexp.weight"), Q::Q8_0, {n_embd, shared_ffn});
        w.tensor(n("ffn_up_shexp.weight"), Q::Q8_0, {n_embd, shared_ffn});
        w.tensor(n("ffn_down_shexp.weight"), Q::Q8_0, {shared_ffn, n_embd});
        w.tensor(n("ffn_gate_exps.weight"), Q::Q8_0, {n_embd, expert_ffn, n_expert});
        w.tensor(n("ffn_up_exps.weight"), Q::Q8_0, {n_embd, expert_ffn, n_expert});
        w.tensor(n("ffn_down_exps.weight"), Q::Q8_0, {expert_ffn, n_embd, n_expert});
    }

    // Write once, then overwrite tensor payloads with clean finite small weights.
    const std::string path = dir.file("forward_tiny.gguf");
    std::vector<std::byte> buf = w.bytes();
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    }
    const std::vector<std::string> paths{path};
    const am::GgufModel m = must(am::GgufModel::open(paths));
    for (const am::TensorInfo& ti : m.tensors()) {
        std::byte* dst = buf.data() + ti.file_offset;
        if (ti.type == Q::F32) {
            auto* p = reinterpret_cast<float*>(dst);
            const size_t n = ti.bytes / sizeof(float);
            const bool is_ssm_a = ti.name.ends_with(".ssm_a");
            for (size_t i = 0; i < n; ++i) {
                const float v = is_ssm_a ? -0.5f : (0.02f * float(int((i * 13 + ti.file_offset) % 17) - 8));
                p[i] = (ti.name.find("norm") != std::string::npos) ? (1.0f + v) : v;
            }
        } else if (ti.type == Q::F16) {
            auto* p = reinterpret_cast<uint16_t*>(dst);
            const size_t n = ti.bytes / sizeof(uint16_t);
            for (size_t i = 0; i < n; ++i)
                p[i] = (i % 2 == 0) ? uint16_t(0x211f) : uint16_t(0xa11f); // +/- 0.01
        } else if (ti.type == Q::BF16) {
            auto* p = reinterpret_cast<uint16_t*>(dst);
            const size_t n = ti.bytes / sizeof(uint16_t);
            for (size_t i = 0; i < n; ++i)
                p[i] = (i % 3 == 0) ? uint16_t(0x3c24) : uint16_t(0xbc24); // +/- 0.01
        } else if (ti.type == Q::Q8_0) {
            // Q8_0 block: 2-byte fp16 scale + 32 int8 quants (34 bytes)
            const size_t n_blocks = ti.bytes / 34;
            for (size_t b = 0; b < n_blocks; ++b) {
                std::byte* blk = dst + b * 34;
                const uint16_t scale = 0x1c00; // ~0.0039
                std::memcpy(blk, &scale, 2);
                for (size_t j = 0; j < 32; ++j)
                    blk[2 + j] = std::byte(int8_t(int((b * 7 + j * 5 + ti.file_offset) % 11) - 5));
            }
        }
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    return path;
}

} // namespace

TEST_CASE("Qwen4::forward on tiny model: single-shot vs chunked+decode, validation, and dump_dir") {
    am::gpu::set_device(0);
    must(am::kernels::init());

    am::test::TempDir dir;
    const std::string path = write_forward_tiny_gguf(dir);
    std::vector<std::string> paths{path};
    const am::GgufModel model = must(am::GgufModel::open(paths));
    am::Qwen4 q = must(am::Qwen4::load(model, 0));
    const am::Qwen4Config& c = q.config();
    am::ExpertStore store = must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu()));
    am::MoeExecutor moe = must(am::MoeExecutor::create(store, 0, 16, am::MoeExecutor::cache_floor_bytes(store)));
    am::KvPool kv = must(am::KvPool::create(0, c.kv_geometry(16), 8));
    am::StateSlots states = must(am::StateSlots::create(0, c.state_layout(), 2));
    am::RowStore ple_rows = must(am::RowStore::open(*q.weights().global.ple_table, path, 1));
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));

    const am::ModelRuntime rt{.moe = &moe, .kv = &kv, .states = &states, .ple_rows = &ple_rows};
    const std::vector<int32_t> tokens{1, 2, 3, 4, 7, 8, 9, 10};
    const int64_t T = int64_t(tokens.size());

    // Validation checks
    {
        am::StepPlan bad;
        CHECK(!q.forward(bad, rt, stream.get()));

        const int32_t oob[1] = {c.n_vocab};
        bad.tokens = oob;
        bad.seqs = {
            {.state_slot = 0, .first_token = 0, .n_tokens = 1, .start_pos = 0, .kv_pages = {}, .ple_prev_tokens = {}}};
        CHECK(!q.forward(bad, rt, stream.get()));

        const int32_t ok_tok[1] = {1};
        bad.tokens = ok_tok;
        am::ModelRuntime bad_rt = rt;
        bad_rt.moe = nullptr;
        CHECK(!q.forward(bad, bad_rt, stream.get()));
        CHECK(!q.forward(bad, rt, stream.get())); // missing KV page
    }

    // 1. Single-shot prefill with dump_dir
    const int slot0 = states.allocate();
    const int page0 = kv.allocate();
    REQUIRE(slot0 >= 0);
    REQUIRE(page0 >= 0);
    states.reset(slot0, stream);
    const int32_t pages0[1] = {page0};

    const std::filesystem::path dump_path = std::filesystem::path(dir.file("dump_out"));
    am::StepPlan full_plan;
    full_plan.tokens = tokens;
    full_plan.seqs = {{.state_slot = slot0,
                       .first_token = 0,
                       .n_tokens = int(T),
                       .start_pos = 0,
                       .kv_pages = pages0,
                       .ple_prev_tokens = {}}};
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
    const int32_t pages1[1] = {page1};

    std::vector<float> logits_chunked(size_t(T * c.n_vocab));
    {
        am::StepPlan p;
        p.tokens = std::span(tokens).subspan(0, 4);
        p.seqs = {{.state_slot = slot1,
                   .first_token = 0,
                   .n_tokens = 4,
                   .start_pos = 0,
                   .kv_pages = pages1,
                   .ple_prev_tokens = {}}};
        p.all_logits = true;
        const float* d_out = must(q.forward(p, rt, stream.get()));
        am::gpu::copy_async(logits_chunked.data(), d_out, size_t(4 * c.n_vocab) * sizeof(float), stream);
    }
    const int prev_k = c.ple_ngram - 1;
    for (int pos = 4; pos < int(T); ++pos) {
        am::StepPlan p;
        p.tokens = std::span(tokens).subspan(size_t(pos), 1);
        const int prev_start = std::max(0, pos - prev_k);
        p.seqs = {{
            .state_slot = slot1,
            .first_token = 0,
            .n_tokens = 1,
            .start_pos = pos,
            .kv_pages = pages1,
            .ple_prev_tokens = std::span(tokens).subspan(size_t(prev_start), size_t(pos - prev_start)),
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
        p.seqs = {{.state_slot = slot0,
                   .first_token = 0,
                   .n_tokens = 4,
                   .start_pos = 0,
                   .kv_pages = pages0,
                   .ple_prev_tokens = {}}};
        p.all_logits = true;
        const float* d_out = must(q.forward(p, rt, stream.get()));
        am::gpu::copy_async(logits_4.data(), d_out, logits_4.size() * sizeof(float), stream);
    }
    std::vector<float> logits_211(size_t(4 * c.n_vocab));
    {
        am::StepPlan p;
        p.tokens = std::span(tokens).subspan(0, 2);
        p.seqs = {{.state_slot = slot1,
                   .first_token = 0,
                   .n_tokens = 2,
                   .start_pos = 0,
                   .kv_pages = pages1,
                   .ple_prev_tokens = {}}};
        p.all_logits = true;
        const float* d_out = must(q.forward(p, rt, stream.get()));
        am::gpu::copy_async(logits_211.data(), d_out, size_t(2 * c.n_vocab) * sizeof(float), stream);
    }
    for (int pos = 2; pos < 4; ++pos) {
        am::StepPlan p;
        p.tokens = std::span(tokens).subspan(size_t(pos), 1);
        const int prev_start = std::max(0, pos - prev_k);
        p.seqs = {{
            .state_slot = slot1,
            .first_token = 0,
            .n_tokens = 1,
            .start_pos = pos,
            .kv_pages = pages1,
            .ple_prev_tokens = std::span(tokens).subspan(size_t(prev_start), size_t(pos - prev_start)),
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
