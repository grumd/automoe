// Qwen4::load and ExpertStore::load on the reference file (UD-Q4_K_XL plus the engram PLE table), checked
// against the inventory of tools/gguf_inventory.py. The files come from $AUTOMOE_TEST_MODEL_DIR, as in tools/kld.
#include "../gpu/gpu_test.h"
#include "../support/ram_budget.h"
#include "base/cpu.h"
#include "base/time.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "model/qwen4.h"
#include "runtime/moe.h"

#include <cstdlib>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <format>
#include <map>
#include <random>
#include <string>
#include <vector>

using am::test::must;

namespace {

std::vector<std::string> reference_paths() {
    const char* env = std::getenv("AUTOMOE_TEST_MODEL_DIR");
    const std::filesystem::path dir =
        env != nullptr && *env != '\0'
            ? std::filesystem::path(env)
            : std::filesystem::path("<hf-hub>/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/"
                                    "85a51187d937d87d799be9a10fa30732ee31432c");
    std::vector<std::string> paths{(dir / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf").string(),
                                   (dir / "engram" / "Qwen4-35B-A3B-engram-Q8_0.gguf_file").string()};
    for (const std::string& p : paths)
        if (!std::filesystem::exists(p))
            FAIL("reference model file not found: ", p, " (set AUTOMOE_TEST_MODEL_DIR to the Qwen4-35B-A3B-GGUF snapshot)");
    return paths;
}

// The first and last 4 KiB of a dense tensor in VRAM equal the mapped file bytes.
void check_ends(const am::DenseWeight& w, const am::gpu::Stream& stream) {
    REQUIRE(w.tensor != nullptr);
    CAPTURE(w.tensor->name);
    const size_t n = std::min<size_t>(4096, w.tensor->bytes);
    for (size_t offset : {size_t(0), size_t(w.tensor->bytes - n)}) {
        std::vector<std::byte> got(n);
        am::gpu::copy_async(got.data(), static_cast<const std::byte*>(w.data) + offset, n, stream);
        stream.sync();
        CHECK(std::memcmp(got.data(), w.tensor->data + offset, n) == 0);
    }
}

} // namespace

TEST_CASE("the reference model loads as the inventory describes") {
    const std::vector<std::string> paths = reference_paths();
    const am::GgufModel model = must(am::GgufModel::open(paths));

    const am::Qwen4Config c = must(am::Qwen4Config::from_gguf(model));
    CHECK(c.n_layer == 40);
    CHECK(c.has_mtp);
    CHECK(c.n_embd == 2048);
    CHECK(c.n_vocab == 248320);
    CHECK(c.n_ctx_train == 1048576);
    CHECK(c.rms_eps == doctest::Approx(1e-6));
    CHECK(c.hc_count == 4);
    CHECK(c.hc_rank == 256);
    CHECK(c.n_head == 16);
    CHECK(c.n_head_kv == 2);
    CHECK(c.head_dim == 256);
    CHECK(c.rope_base == doctest::Approx(1e7));
    CHECK(c.rope_dims == 64);
    CHECK(c.rope_sections == std::array{11, 11, 10, 0});
    CHECK(c.index_n_head == 4);
    CHECK(c.index_head_dim == 128);
    CHECK(c.index_top_k == 2048);
    CHECK(c.index_compress_ratio == 4);
    CHECK(c.ssm_conv_kernel == 4);
    CHECK(c.ssm_inner == 4096);
    CHECK(c.ssm_state == 128);
    CHECK(c.ssm_n_v_head == 32);
    CHECK(c.ssm_n_k_head == 16);
    CHECK(c.n_expert == 256);
    CHECK(c.n_expert_used == 8);
    CHECK(c.expert_ffn == 512);
    CHECK(c.shared_ffn == 512);
    CHECK(c.ple_ngram == 3);
    CHECK(c.ple_heads_per_ngram == 8);
    CHECK(c.ple_conv_kernel == 4);
    CHECK(c.ple_head_dim == 128);
    CHECK(c.ple_eos_token == 248044);
    CHECK(c.ple_image_token == 248056);
    CHECK(c.ple_multipliers == std::vector<uint64_t>{23703573157769, 20109073645365, 8052911324071});
    REQUIRE(c.ple_head_offsets.size() == 16);
    CHECK(c.ple_head_offsets[1] == 10000019);
    CHECK(c.ple_head_offsets[15] == 150002747);
    REQUIRE(c.ple_head_vocab.size() == 16);
    CHECK(c.ple_head_vocab[0] == 10000019);
    CHECK(c.ple_head_vocab[15] == 10000339);
    for (int il = 0; il < c.n_layer; ++il) {
        CAPTURE(il);
        CHECK(c.layers[size_t(il)].mixer == (il % 4 == 3 ? am::MixerKind::Qsa : am::MixerKind::Gdn));
        CHECK(c.layers[size_t(il)].ple == (il == 1));
    }
    const am::KvGeometry kv = c.kv_geometry(64);
    CHECK(kv.n_attn_layers == 10);
    CHECK(kv.bytes_per_token == 2560);
    CHECK(c.state_bytes_per_slot() == 66158592);

    const am::Stopwatch dense_timer;
    const am::Qwen4 q = must(am::Qwen4::load(model, 0));
    const double dense_ms = dense_timer.elapsed_ms();
    const am::Qwen4Weights& w = q.weights();
    CHECK(w.global.ple_table->name == "per_layer_token_embd.weight");
    CHECK(w.global.ple_table->type == am::QuantType::Q8_0); // the engram table, not the inline IQ4_NL one

    // Every dense trunk tensor: the moe descs and the PLE table are the only tensors left out.
    uint64_t tensor_bytes = 0;
    size_t n_bound = 0;
    for (const am::TensorInfo& t : model.tensors()) {
        const bool mtp = t.name.starts_with("blk.40.");
        const bool expert = t.name.ends_with("_exps.weight");
        if (!mtp && !expert && t.name != "per_layer_token_embd.weight") {
            tensor_bytes += t.bytes;
            ++n_bound;
        }
    }
    CHECK(tensor_bytes == 2723262976);
    CHECK(q.dense_bytes() >= tensor_bytes);
    CHECK(q.dense_bytes() < tensor_bytes + 256 * n_bound);

    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    check_ends(w.global.token_embd, stream);             // embeddings
    check_ends(w.global.output, stream);                 // LM head
    check_ends(w.layers[0].gdn.qkv_gate, stream);        // GDN
    check_ends(w.layers[39].qsa.q, stream);              // QSA
    check_ends(w.layers[3].qsa.index_q, stream);         // QSA indexer
    check_ends(w.layers[1].ple.key, stream);             // PLE
    check_ends(w.layers[20].hc_ffn.down_inject, stream); // HC
    check_ends(w.layers[39].ffn.shared_down, stream);    // shared expert

    // The router and the shared-expert scale as one 257-row F32 matmul: its bytes are ffn_gate_inp, then
    // ffn_gate_inp_shexp, as in the file.
    for (const int il : {0, 39}) {
        CAPTURE(il);
        const am::FfnWeights& f = w.layers[size_t(il)].ffn;
        const am::kernels::WeightView v = f.router_and_shared_scale();
        CHECK(v.type == am::QuantType::F32);
        CHECK(v.n_in == 2048);
        CHECK(v.n_out == 257);
        CHECK(v.row_bytes == 8192);
        const am::TensorInfo* router = model.tensor(std::format("blk.{}.ffn_gate_inp.weight", il));
        const am::TensorInfo* shared = model.tensor(std::format("blk.{}.ffn_gate_inp_shexp.weight", il));
        REQUIRE(router != nullptr);
        REQUIRE(shared != nullptr);
        std::vector<std::byte> want(router->data, router->data + router->bytes);
        want.insert(want.end(), shared->data, shared->data + shared->bytes);
        REQUIRE(want.size() == v.row_bytes * uint64_t(v.n_out));
        std::vector<std::byte> got(want.size());
        am::gpu::copy_async(got.data(), v.data, got.size(), stream);
        stream.sync();
        CHECK(got == want);
    }

    const am::Stopwatch expert_timer;
    const am::ExpertStore store =
        must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
    const double expert_ms = expert_timer.elapsed_ms();
    REQUIRE(q.moe_layers().size() == 40);
    CHECK(store.bytes() == 21390950400);

    // Three pools by (gate/up, down) type, with the inventory's per-expert bytes.
    std::map<std::pair<am::QuantType, am::QuantType>, std::pair<uint64_t, int>> pools;
    for (const am::MoeLayerDesc& d : q.moe_layers()) {
        const am::ExpertStore::LayerBanks& b = store.host_banks(d.layer);
        CHECK(b.gate.n_matrices == 256);
        CHECK(b.up.n_matrices == 256);
        CHECK(b.down.n_matrices == 256);
        auto& [bytes, layers] = pools[{b.gate.type, b.down.type}];
        bytes = b.gate.matrix_bytes + b.up.matrix_bytes + b.down.matrix_bytes;
        ++layers;
    }
    using am::QuantType;
    const std::map<std::pair<QuantType, QuantType>, std::pair<uint64_t, int>> expected = {
        {{QuantType::Q4_K, QuantType::Q5_K}, {1900544, 16}},
        {{QuantType::Q4_K, QuantType::Q6_K}, {2039808, 8}},
        {{QuantType::Q5_K, QuantType::Q6_K}, {2301952, 16}},
    };
    CHECK(pools == expected);

    // Three random experts: gate, up and down bytes equal the file's at the computed offsets.
    std::mt19937 rng(10);
    for (int i = 0; i < 3; ++i) {
        const am::MoeLayerDesc& d = q.moe_layers()[rng() % 40];
        const int64_t e = int64_t(rng() % 256);
        CAPTURE(d.layer);
        CAPTURE(e);
        const am::ExpertStore::LayerBanks& b = store.host_banks(d.layer);
        const std::pair<const am::kernels::BankView*, const am::TensorInfo*> parts[] = {
            {&b.gate, d.gate}, {&b.up, d.up}, {&b.down, d.down}};
        for (const auto& [view, t] : parts) {
            const uint64_t offset = uint64_t(e) * view->matrix_bytes;
            CHECK(std::memcmp(static_cast<const std::byte*>(view->data) + offset, t->data + offset,
                              view->matrix_bytes) == 0);
        }
    }
    MESSAGE("dense load ", dense_ms, " ms, expert store load ", expert_ms, " ms");
}
