// The DFlash2 draft forward against the llama.cpp fixtures. Both draft quants x three prompts:
// injection, every block activation, the selector lattice and the greedy proposals.
//
// The acceptance is the reference's own attention-path spread, not a fixed activation bound: llama.cpp's draft
// attention runs through its flash-attention MMA kernel with an F16 PV accumulator, while an independent kernel
// accumulates fp32. Running the fixture dumper with only the draft's flash attention disabled
// (DFLASH_DRAFT_FA_OFF=1, target kept on -fa on) changes the same tensors by the per-tensor rel-RMS in
// reference_spread() below (max over q8_0/q4_k_m x short/2k/8k). A draft activation is within the reference's
// noise floor when its error is at most that spread (x kSpreadFactor for a third implementation's own rounding).

#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/gguf_writer.h"
#include "../support/ram_budget.h"
#include "base/cpu.h"
#include "base/time.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/dflash_draft.h"
#include "model/dflash_weights.h"
#include "model/qwen4.h"
#include "runtime/moe.h"
#include "runtime/state.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <vector>

using namespace am;
using am::test::DumpReader;
using am::test::must;

namespace {

namespace fs = std::filesystem;

// A third attention implementation's rounding may sit slightly outside the two-path reference spread; 25% covers
// the measured worst case (Vcur-4 Q4_K_M, 1.02x) with margin.
constexpr double kSpreadFactor = 1.25;
constexpr double kReassociationFloor = 1e-5; // zero-spread tensors: fp32 reassociation only
constexpr double kInjectionBound = 1e-5;   // inp_g_embeddings (rule c)
constexpr double kKvInjectionBound = 2.5e-5; // K/V injected: q8_1/mmq reassociation on 1835+ row chunks
constexpr double kProposalQBound = 2e-2;

bool is_kv_injected(const std::string& name) {
    return name.starts_with("Kcur_injected-") || name.starts_with("Vcur_injected-");
}

// Reference's own draft-attention fa-on/fa-off spread, rel-RMS, max over q8_0/q4_k_m x short/2k/8k. Measured with:
//   DFLASH_DRAFT_FA_OFF=1 <dflash_dump> ... -fa on ... --spec-type draft-dflash2 (target unchanged)
// against $AUTOMOE_TEST_DATA/dflash/<quant>/<prompt>. Injection is bit-identical (0); the block divergence starts
// at attn_conv_out and grows through the residual chain.
double reference_spread(const std::string& name) {
    static const std::map<std::string, double> kSpread = {
        {"inp_g_embeddings", 0.0000e+00},  {"Kcur_injected-0", 0.0000e+00}, {"Vcur_injected-0", 0.0000e+00},
        {"Kcur_injected-1", 0.0000e+00},   {"Vcur_injected-1", 0.0000e+00}, {"Kcur_injected-2", 0.0000e+00},
        {"Vcur_injected-2", 0.0000e+00},   {"Kcur_injected-3", 0.0000e+00}, {"Vcur_injected-3", 0.0000e+00},
        {"Kcur_injected-4", 0.0000e+00},   {"Vcur_injected-4", 0.0000e+00}, {"inp_noise_embd", 0.0000e+00},
        {"noise_norm-0", 0.0000e+00},      {"attn_conv_in-0", 0.0000e+00},  {"Qcur-0", 0.0000e+00},
        {"Kcur-0", 0.0000e+00},            {"Vcur-0", 0.0000e+00},          {"attn_conv_out-0", 4.7523e-04},
        {"ffn_inp-0", 4.7523e-04},         {"ffn_norm-0", 9.6592e-04},      {"ffn_conv_in-0", 5.0505e-03},
        {"ffn_out-0", 9.4357e-03},         {"ffn_conv_out-0", 3.1515e-03},  {"l_out-0", 2.2198e-03},
        {"noise_norm-1", 3.8146e-03},      {"attn_conv_in-1", 1.0082e-02},  {"Qcur-1", 7.2043e-03},
        {"Kcur-1", 8.4939e-03},            {"Vcur-1", 1.1699e-02},          {"attn_conv_out-1", 8.1824e-03},
        {"ffn_inp-1", 2.2681e-03},         {"ffn_norm-1", 2.8759e-03},      {"ffn_conv_in-1", 1.2027e-02},
        {"ffn_out-1", 1.8267e-02},         {"ffn_conv_out-1", 8.5517e-03},  {"l_out-1", 2.8673e-03},
        {"noise_norm-2", 6.3496e-03},      {"attn_conv_in-2", 1.5908e-02},  {"Qcur-2", 1.2324e-02},
        {"Kcur-2", 1.3277e-02},            {"Vcur-2", 1.7506e-02},          {"attn_conv_out-2", 8.7299e-03},
        {"ffn_inp-2", 3.1375e-03},         {"ffn_norm-2", 3.5297e-03},      {"ffn_conv_in-2", 1.7492e-02},
        {"ffn_out-2", 1.8777e-02},         {"ffn_conv_out-2", 1.0602e-02},  {"l_out-2", 4.6541e-03},
        {"noise_norm-3", 8.7919e-03},      {"attn_conv_in-3", 2.4317e-02},  {"Qcur-3", 1.6461e-02},
        {"Kcur-3", 2.0568e-02},            {"Vcur-3", 2.7759e-02},          {"attn_conv_out-3", 6.7850e-03},
        {"ffn_inp-3", 4.2767e-03},         {"ffn_norm-3", 4.2679e-03},      {"ffn_conv_in-3", 1.7304e-02},
        {"ffn_out-3", 2.3686e-02},         {"ffn_conv_out-3", 1.8038e-02},  {"l_out-3", 6.8409e-03},
        {"noise_norm-4", 9.6184e-03},      {"attn_conv_in-4", 2.3830e-02},  {"Qcur-4", 1.6457e-02},
        {"Kcur-4", 1.8095e-02},            {"Vcur-4", 2.5092e-02},          {"attn_conv_out-4", 1.4400e-02},
        {"ffn_inp-4", 6.6454e-03},         {"ffn_norm-4", 3.8609e-03},      {"ffn_conv_in-4", 2.0064e-02},
        {"ffn_out-4", 1.9082e-02},         {"ffn_conv_out-4", 1.1925e-02},  {"l_out-4", 1.7603e-02},
        {"result_norm", 1.3198e-02},       {"result_output", 1.8508e-02},   {"dflash2_lattice", 1.2174e-01},
    };
    const auto it = kSpread.find(name);
    return it != kSpread.end() ? it->second : -1.0;
}

struct Metrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

Metrics compare(const float* got, const float* ref, size_t n) {
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = double(got[i]) - double(ref[i]);
        sum_diff2 += d * d;
        sum_ref2 += double(ref[i]) * double(ref[i]);
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double denom = std::sqrt(sum_ref2);
    return {denom > 0.0 ? std::sqrt(sum_diff2) / denom : std::sqrt(sum_diff2), max_abs};
}

// One tap of the target scratch [rows][n_taps][n_embd] against a fixture tap [n_embd, T] at rows [ref_row0, ...).
Metrics compare_tap(const float* got, int64_t row_stride, int64_t tap, const std::vector<float>& ref,
                    int64_t ref_row0, int64_t rows, int64_t n_embd) {
    double sum_diff2 = 0.0;
    double sum_ref2 = 0.0;
    double max_abs = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        const float* g = got + r * row_stride + tap * n_embd;
        const float* f = ref.data() + (ref_row0 + r) * n_embd;
        for (int64_t i = 0; i < n_embd; ++i) {
            const double d = double(g[i]) - double(f[i]);
            sum_diff2 += d * d;
            sum_ref2 += double(f[i]) * double(f[i]);
            max_abs = std::max(max_abs, std::abs(d));
        }
    }
    const double denom = std::sqrt(sum_ref2);
    return {denom > 0.0 ? std::sqrt(sum_diff2) / denom : std::sqrt(sum_diff2), max_abs};
}

// One tensor's worst metrics over a whole run, and where.
struct TensorWorst {
    double rel_rms = 0.0;
    double max_abs = 0.0;
    std::string where;
};

void tally(std::map<std::string, TensorWorst>& all, const std::string& key, const float* got, const float* ref,
           size_t n, const std::string& where) {
    const Metrics m = compare(got, ref, n);
    TensorWorst& w = all[key];
    if (m.rel_rms > w.rel_rms) {
        w.rel_rms = m.rel_rms;
        w.max_abs = m.max_abs;
        w.where = where;
    }
}

std::vector<float> download(const gpu::DeviceBuffer& buf, size_t n, const gpu::Stream& stream) {
    std::vector<float> v(n);
    if (n > 0)
        gpu::copy_async(v.data(), buf.data(), n * sizeof(float), stream);
    stream.sync();
    return v;
}

std::map<std::string, std::string> read_kv(const fs::path& path) {
    std::map<std::string, std::string> kv;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        const size_t at = line.find(": ");
        if (at != std::string::npos)
            kv[line.substr(0, at)] = line.substr(at + 2);
    }
    return kv;
}

struct ProposalRow {
    int token = 0;
    int predecessor = 0;
    float q_max = 0.0f;
    std::vector<int32_t> ids;
    std::vector<float> scores;
    std::vector<float> q;
};

std::vector<ProposalRow> read_proposals(const fs::path& path) {
    std::vector<ProposalRow> rows;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::string a;
        iss >> a;
        if (a == "#") {
            std::string b;
            int pos = 0;
            if (!(iss >> b >> pos) || b != "position")
                continue;
            rows.emplace_back();
            std::string key;
            while (iss >> key) {
                if (key == "token")
                    iss >> rows.back().token;
                else if (key == "predecessor")
                    iss >> rows.back().predecessor;
                else if (key == "q_max")
                    iss >> rows.back().q_max;
            }
        } else if (a == "cand" && !rows.empty()) {
            int k = 0;
            int32_t id = 0;
            float score = 0.0f;
            float q = 0.0f;
            iss >> k >> id >> score >> q;
            rows.back().ids.push_back(id);
            rows.back().scores.push_back(score);
            rows.back().q.push_back(q);
        }
    }
    return rows;
}

bool same_proposal(const DflashProposal& a, const DflashProposal& b) {
    return a.tokens == b.tokens && a.cand_ids == b.cand_ids &&
           std::memcmp(a.cand_q.data(), b.cand_q.data(), a.cand_q.size() * sizeof(float)) == 0 &&
           std::memcmp(a.token_p.data(), b.token_p.data(), a.token_p.size() * sizeof(float)) == 0;
}

struct Variant {
    const char* name;
    const char* dir;
};

// One prompt's fixture dump buffers. Device buffers are sized for one block or one injection chunk.
struct PromptDump {
    DflashDump dump{};
    std::optional<gpu::DeviceBuffer> g;
    std::vector<gpu::DeviceBuffer> k, v;
    std::vector<gpu::DeviceBuffer> layers;
    std::vector<DflashLayerDump> layer_dump;
    std::optional<gpu::DeviceBuffer> inp_noise, result, logits, lattice;
    std::vector<float*> k_ptrs, v_ptrs;

    static PromptDump create(const DflashConfig& c, int max_inject) {
        const auto alloc = [](size_t n) {
            return must(gpu::DeviceBuffer::create(0, std::max<size_t>(n * sizeof(float), 1)));
        };
        const int B = c.block_size;
        PromptDump p;
        p.g.emplace(alloc(size_t(max_inject) * size_t(c.n_embd)));
        p.layer_dump.resize(size_t(c.n_layer));
        for (int il = 0; il < c.n_layer; ++il) {
            p.k.push_back(alloc(size_t(max_inject) * size_t(c.kv_dim())));
            p.v.push_back(alloc(size_t(max_inject) * size_t(c.kv_dim())));
            p.k_ptrs.push_back(static_cast<float*>(p.k.back().data()));
            p.v_ptrs.push_back(static_cast<float*>(p.v.back().data()));

            DflashLayerDump& ld = p.layer_dump[size_t(il)];
            const size_t widths[12] = {size_t(c.n_embd), size_t(c.n_embd), size_t(c.q_dim()), size_t(c.kv_dim()),
                                       size_t(c.kv_dim()), size_t(c.n_embd), size_t(c.n_embd), size_t(c.n_embd),
                                       size_t(c.n_embd), size_t(c.n_embd), size_t(c.n_embd), size_t(c.n_embd)};
            float* ptrs[12] = {ld.noise_norm,   ld.attn_conv_in, ld.q,          ld.k,           ld.v,
                               ld.attn_conv_out, ld.ffn_inp,     ld.ffn_norm,   ld.ffn_conv_in, ld.ffn_out,
                               ld.ffn_conv_out,  ld.l_out};
            for (int j = 0; j < 12; ++j) {
                p.layers.push_back(alloc(size_t(B) * widths[j]));
                ptrs[j] = static_cast<float*>(p.layers.back().data());
            }
            ld.noise_norm = ptrs[0];
            ld.attn_conv_in = ptrs[1];
            ld.q = ptrs[2];
            ld.k = ptrs[3];
            ld.v = ptrs[4];
            ld.attn_conv_out = ptrs[5];
            ld.ffn_inp = ptrs[6];
            ld.ffn_norm = ptrs[7];
            ld.ffn_conv_in = ptrs[8];
            ld.ffn_out = ptrs[9];
            ld.ffn_conv_out = ptrs[10];
            ld.l_out = ptrs[11];
        }
        p.inp_noise.emplace(alloc(size_t(B) * size_t(c.n_embd)));
        p.result.emplace(alloc(size_t(B) * size_t(c.n_embd)));
        p.logits.emplace(alloc(size_t(B) * size_t(c.n_vocab)));
        p.lattice.emplace(alloc(size_t(c.n_embd) * size_t(B)));
        p.dump.g = static_cast<float*>(p.g->data());
        p.dump.k_injected = p.k_ptrs.data();
        p.dump.v_injected = p.v_ptrs.data();
        p.dump.inp_noise = static_cast<float*>(p.inp_noise->data());
        p.dump.layers = p.layer_dump.data();
        p.dump.result_norm = static_cast<float*>(p.result->data());
        p.dump.logits = static_cast<float*>(p.logits->data());
        p.dump.lattice = static_cast<float*>(p.lattice->data());
        return p;
    }
};

} // namespace

TEST_CASE("dflash draft forward matches the llama.cpp fixtures") {
    const fs::path fixtures = test::data_root() / "dflash";
    if (!fs::is_directory(fixtures)) {
        MESSAGE("[SKIP] no dflash fixtures under ", fixtures.string());
        return;
    }
    const char* model_env = std::getenv("AUTOMOE_TEST_MODEL_DIR");
    if (model_env == nullptr || *model_env == '\0') {
        MESSAGE("[SKIP] AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const fs::path model_dir(model_env);
    if (!fs::is_directory(model_dir))
        FAIL("AUTOMOE_TEST_MODEL_DIR is not a directory: ", model_dir.string());

    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    // The target itself: UD-Q4_K_XL plus the BF16 PLE table the dumps used. Its taps and shared head are
    // target-only, so they are checked once, before the two draft variants. The 8k prompt is only run past the tap
    // window: a causal prefix's rows do not depend on what follows it.
    const fs::path target_part = model_dir / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    const fs::path target_engram = model_dir / "engram" / "Qwen4-35B-A3B-engram-BF16.gguf_file";
    if (!fs::exists(target_part))
        FAIL("reference target not found: ", target_part.string());
    if (!fs::exists(target_engram))
        FAIL("BF16 PLE table not found: ", target_engram.string());
    std::vector<std::string> target_paths{target_part.string(), target_engram.string()};
    const GgufModel target_model = must(GgufModel::open(target_paths));
    Qwen4 target = must(Qwen4::load(target_model, 0));

    const auto head_run = read_kv(fixtures / "q8_0" / "short" / "run.txt");
    std::vector<int32_t> tap_layers;
    {
        std::istringstream ls(head_run.at("target_layers"));
        int32_t il = 0;
        while (ls >> il)
            tap_layers.push_back(il);
    }
    REQUIRE(tap_layers.size() == 5);
    const int tap_window = std::stoi(head_run.at("sliding_window"));
    const int block = std::stoi(head_run.at("block_size"));
    const int mask_id = std::stoi(head_run.at("mask_token_id"));
    const int64_t target_n_embd = target.config().n_embd;

    must(target.enable_dflash_taps(tap_layers, tap_window));
    CHECK(target.dflash_bytes() ==
          size_t(tap_window) * tap_layers.size() * size_t(target_n_embd) * sizeof(float));
    CHECK(target.dflash_bytes() == size_t(80) << 20); // 2048 x 5 x 2048 fp32
    CHECK(target.dflash_taps() != nullptr);
    CHECK(target.dense_bytes() >= target.dflash_bytes()); // the memory plan's dense figure includes the scratch

    constexpr int kTargetMaxTokens = 4096; // covers the 8k prompt's past-window prefix (tap_window + 123 rows)
    must(target.reserve({.max_tokens = kTargetMaxTokens,
                         .max_seqs = 1,
                         .max_context = kTargetMaxTokens,
                         .max_logit_rows = block,
                         .page_tokens = 64}));
    ExpertStore target_store =
        must(ExpertStore::load(target.moe_layers(), detect_cpu(), am::test::default_ram_budget()));
    MoeExecutor target_moe =
        must(MoeExecutor::create(target_store, 0, kTargetMaxTokens, MoeExecutor::cache_floor_bytes(target_store)));
    KvPool target_kv = must(KvPool::create(0, target.config().kv_geometry(64), kTargetMaxTokens / 64));
    StateSlots target_states = must(StateSlots::create(0, target.config().state_layout(), 2));
    RowStore target_ple = must(RowStore::open(*target.weights().global.ple_table, target_engram.string(), 4));
    const ModelRuntime target_rt{
        .moe = &target_moe, .kv = &target_kv, .states = &target_states, .ple_rows = &target_ple};
    const int target_slot = target_states.allocate();
    REQUIRE(target_slot >= 0);
    std::vector<int32_t> target_pages(size_t(kTargetMaxTokens / 64));
    std::iota(target_pages.begin(), target_pages.end(), 0);

    const char* target_prompts[] = {"short", "2k", "8k"};
    // The target's own taps track llama.cpp's `layer_inp` within the target's text-path divergence (the same
    // cumulative rounding layer_parity bounds at 0.2 on the logits); the reduction itself is checked bit-exactly
    // against our own l_last below.
    const double kTapBound = 0.2;
    struct TargetTaps {
        std::vector<float> taps; // [rows][5][n_embd]
        int64_t tokens = 0;      // the rows the target actually ran
        int64_t pos0 = 0;        // the first row's global position
        int64_t n = 0;           // kept rows
    };
    std::map<std::string, TargetTaps> captured;
    am::test::TempDir target_tmp;
    const std::string short_dump_dir = target_tmp.file("short_target_dump");
    for (const char* prompt : target_prompts) {
        CAPTURE(prompt);
        const fs::path dir = fixtures / "q8_0" / prompt;
        const DumpReader dump = must(DumpReader::open(dir));
        const auto run = read_kv(dir / "run.txt");
        const int64_t T = dump.n_tokens();
        const int64_t used = std::string_view(prompt) == "8k" ? std::min<int64_t>(T, tap_window + 123) : T;
        target_states.reset(target_slot, stream);
        const StepPlan plan{
            .tokens = std::span(dump.tokens()).first(size_t(used)),
            .seqs = {{.state_slot = target_slot,
                      .first_token = 0,
                      .n_tokens = int(used),
                      .start_pos = 0,
                      .kv_pages = target_pages,
                      .ple_prev_tokens = {}}},
            .all_logits = false};
        must(target.forward(plan, target_rt, stream.get(),
                            std::string_view(prompt) == "short" ? short_dump_dir.c_str() : nullptr));

        const int64_t n_keep = std::min<int64_t>(used, tap_window);
        const int64_t ref_row0 = used - n_keep;
        const size_t tap_row = size_t(tap_layers.size()) * size_t(target_n_embd);
        std::vector<float> taps(size_t(n_keep) * tap_row);
        gpu::copy_async(taps.data(), target.dflash_taps(), taps.size() * sizeof(float), stream);
        stream.sync();
        captured[prompt] = TargetTaps{taps, used, ref_row0, n_keep};
        double worst_tap = 0.0;
        for (size_t k = 0; k < tap_layers.size(); ++k) {
            const std::string name = "layer_inp-" + std::to_string(tap_layers[k]);
            const std::vector<float> ref = dump.read_f32(name);
            REQUIRE(ref.size() == size_t(T * target_n_embd));
            const Metrics m =
                compare_tap(taps.data(), int64_t(tap_row), int64_t(k), ref, ref_row0, n_keep, target_n_embd);
            worst_tap = std::max(worst_tap, m.rel_rms);
            MESSAGE(prompt, " ", name, ": rel-RMS ", m.rel_rms);
            CHECK_MESSAGE(m.rel_rms <= kTapBound, prompt, " ", name, " rel-RMS ", m.rel_rms);
        }
        MESSAGE(prompt, ": taps ", n_keep, " rows from ", ref_row0, "/", T, ", worst rel-RMS ", worst_tap);

        if (std::string_view(prompt) == "short") {
            const DumpReader dr = must(DumpReader::open(short_dump_dir));
            const auto& ti = dr.info("layer_inp-20");
            CHECK(ti.ne[0] == target_n_embd);
            CHECK(ti.ne[1] == n_keep);
            // The dump is the scratch's tap 0 compacted, bit for bit.
            std::vector<float> t0(size_t(n_keep * target_n_embd));
            for (int64_t t = 0; t < n_keep; ++t)
                std::copy_n(taps.data() + size_t(t) * tap_row, size_t(target_n_embd),
                            t0.data() + size_t(t) * target_n_embd);
            CHECK(compare(dr.read_f32("layer_inp-20").data(), t0.data(), t0.size()).max_abs == 0.0);
            // Every tap is the fp32 mean of the four residual streams entering that block (our own l_last of the
            // previous layer), i.e. the fixture's convention, to fp32 reassociation.
            for (size_t k = 0; k < tap_layers.size(); ++k) {
                const std::vector<float> l =
                    dr.read_f32("l_last-" + std::to_string(tap_layers[k] - 1)); // [n_embd, hc, T]
                REQUIRE(l.size() == size_t(n_keep) * target_n_embd * target.config().hc_count);
                std::vector<float> mean(size_t(n_keep * target_n_embd));
                for (int64_t t = 0; t < n_keep; ++t)
                    for (int64_t c = 0; c < target_n_embd; ++c) {
                        double acc = 0.0;
                        for (int64_t s = 0; s < target.config().hc_count; ++s)
                            acc += double(l[size_t((t * target.config().hc_count + s) * target_n_embd + c)]);
                        mean[size_t(t * target_n_embd + c)] = float(acc / target.config().hc_count);
                    }
                const Metrics m =
                    compare_tap(taps.data(), int64_t(tap_row), int64_t(k), mean, 0, n_keep, target_n_embd);
                CHECK_MESSAGE(m.rel_rms <= 1e-6, "layer_inp-", tap_layers[k], " is not the residual stream mean: ",
                              m.rel_rms);
            }
        }
        // The shared head against the same fixture: the 8 block embeddings and the target's projection of the
        // fixture's result_norm (logit_scale is 1.0 and there is no final softcap).
        const int anchor = std::stoi(run.at("anchor"));
        std::vector<int32_t> ids_host(size_t(block), mask_id);
        ids_host[0] = anchor;
        const std::vector<float> h_host = dump.read_f32("result_norm");
        const std::vector<float> emb_ref = dump.read_f32("inp_noise_embd");
        const std::vector<float> logits_ref = dump.read_f32("result_output");
        REQUIRE(h_host.size() == size_t(block * target_n_embd));
        REQUIRE(emb_ref.size() == h_host.size());
        REQUIRE(logits_ref.size() == size_t(block) * size_t(target.config().n_vocab));
        const gpu::DeviceBuffer d_ids = must(gpu::DeviceBuffer::create(0, size_t(block) * sizeof(int32_t)));
        const gpu::DeviceBuffer d_h = must(gpu::DeviceBuffer::create(0, h_host.size() * sizeof(float)));
        const gpu::DeviceBuffer d_emb = must(gpu::DeviceBuffer::create(0, emb_ref.size() * sizeof(float)));
        gpu::copy_async(d_ids.data(), ids_host.data(), size_t(block) * sizeof(int32_t), stream);
        gpu::copy_async(d_h.data(), h_host.data(), h_host.size() * sizeof(float), stream);
        target.embed_tokens(static_cast<const int32_t*>(d_ids.data()), static_cast<float*>(d_emb.data()), block,
                            stream.get());
        const float* d_logits = must(target.project_logits(static_cast<const float*>(d_h.data()), block, target_rt,
                                                           stream.get()));
        std::vector<float> emb(size_t(block * target_n_embd));
        std::vector<float> logits(logits_ref.size());
        gpu::copy_async(emb.data(), d_emb.data(), emb.size() * sizeof(float), stream);
        gpu::copy_async(logits.data(), d_logits, logits.size() * sizeof(float), stream);
        stream.sync();
        const Metrics me = compare(emb.data(), emb_ref.data(), emb.size());
        const Metrics ml = compare(logits.data(), logits_ref.data(), logits.size());
        MESSAGE(prompt, ": embed_tokens rel-RMS ", me.rel_rms, ", project_logits rel-RMS ", ml.rel_rms);
        CHECK_MESSAGE(me.rel_rms <= 1e-6, prompt, ": embed_tokens rel-RMS ", me.rel_rms);
        CHECK_MESSAGE(ml.rel_rms <= 1e-5, prompt, ": project_logits rel-RMS ", ml.rel_rms);
    }

    const Variant variants[] = {{"Q8_0", "q8_0"}, {"Q4_K_M", "q4_k_m"}};
    const char* prompts[] = {"short", "2k", "8k"};
    const int max_inject = 2048;

    for (const Variant& variant : variants) {
        const fs::path draft_file = model_dir / "MTP" / (std::string("dflash-Qwen4-35B-A3B-") + variant.name + ".gguf");
        if (!fs::exists(draft_file))
            FAIL("draft model not found: ", draft_file.string());
        CAPTURE(std::string(variant.name));
        std::vector<std::string> draft_paths{draft_file.string()};
        const GgufModel draft_model = must(GgufModel::open(draft_paths));
        const DflashDraft draft = must(DflashDraft::load(draft_model));
        const DflashConfig& c = draft.config();
        const int B = c.block_size;
        const int n_pos = B - 1;
        const size_t n_embd = size_t(c.n_embd);
        const size_t kv_dim = size_t(c.kv_dim());
        const size_t top_k = size_t(c.selector_top_k);

        DflashModel model = must(DflashModel::create(draft, {0, 1, max_inject}));
        model.set_head(must(DflashHead::create(target, target_rt, B, c.n_vocab)));
        MESSAGE(std::string(variant.name), ": ring ", double(model.ring_bytes()) / (1024.0 * 1024.0), " MiB (",
                model.max_seqs(), " seqs x ", model.ring_tokens(), " tokens), weights ",
                double(model.weight_bytes()) / (1024.0 * 1024.0), " MiB, scratch ",
                double(model.scratch_bytes()) / (1024.0 * 1024.0), " MiB");

        std::map<std::string, TensorWorst> tensors;
        double worst_proposal_q = 0.0;
        int proposal_token_mismatches = 0;
        double worst_lattice_score = 0.0;
        int lattice_id_mismatches = 0;

        for (const char* prompt : prompts) {
            const fs::path dir = fixtures / variant.dir / prompt;
            if (!fs::is_directory(dir))
                FAIL("fixture not found: ", dir.string());
            CAPTURE(prompt);
            const DumpReader dump = must(DumpReader::open(dir));
            const auto run = read_kv(dir / "run.txt");
            const int anchor = std::stoi(run.at("anchor"));
            const int64_t T = dump.n_tokens();
            REQUIRE(T > 0);
            const std::string at = std::string(prompt);

            PromptDump pd = PromptDump::create(c, max_inject);
            model.set_dump(pd.dump);

            const std::vector<float> features = dump.read_f32("inp_target_features");
            REQUIRE(features.size() == size_t(T * c.tap_dim()));
            const gpu::DeviceBuffer d_features =
                must(gpu::DeviceBuffer::create(0, features.size() * sizeof(float)));
            gpu::copy_async(d_features.data(), features.data(), features.size() * sizeof(float), stream);

            const std::vector<float> ref_g = dump.read_f32("inp_g_embeddings");
            std::vector<std::vector<float>> ref_k, ref_v;
            for (int il = 0; il < c.n_layer; ++il) {
                ref_k.push_back(dump.read_f32("Kcur_injected-" + std::to_string(il)));
                ref_v.push_back(dump.read_f32("Vcur_injected-" + std::to_string(il)));
            }

            for (int64_t first = 0; first < T; first += max_inject) {
                const int n = int(std::min<int64_t>(max_inject, T - first));
                must(model.after_step(0, first, n, first, static_cast<const float*>(d_features.data()), stream.get()));
                const std::string chunk = at + "@" + std::to_string(first);
                const std::vector<float> g = download(*pd.g, size_t(n) * n_embd, stream);
                tally(tensors, "inp_g_embeddings", g.data(), ref_g.data() + first * n_embd, g.size(), chunk);
                for (int il = 0; il < c.n_layer; ++il) {
                    const std::vector<float> k = download(pd.k[size_t(il)], size_t(n) * kv_dim, stream);
                    const std::vector<float> v = download(pd.v[size_t(il)], size_t(n) * kv_dim, stream);
                    tally(tensors, "Kcur_injected-" + std::to_string(il), k.data(),
                          ref_k[size_t(il)].data() + first * kv_dim, k.size(), chunk);
                    tally(tensors, "Vcur_injected-" + std::to_string(il), v.data(),
                          ref_v[size_t(il)].data() + first * kv_dim, v.size(), chunk);
                }
            }

            const kernels::SamplingParams greedy;
            DflashProposal proposal;
            must(model.draft(0, T, anchor, n_pos, greedy, 0.0f, proposal, stream.get()));
            stream.sync();
            REQUIRE(proposal.tokens.size() == size_t(n_pos));

            {
                const std::vector<float> got = download(*pd.inp_noise, size_t(B) * n_embd, stream);
                const std::vector<float> ref = dump.read_f32("inp_noise_embd");
                tally(tensors, "inp_noise_embd", got.data(), ref.data(), got.size(), at);
            }
            for (int il = 0; il < c.n_layer; ++il) {
                const DflashLayerDump& ld = pd.layer_dump[size_t(il)];
                const struct {
                    const char* name;
                    const float* dev;
                    size_t width;
                } layer_tensors[] = {
                    {"noise_norm", ld.noise_norm, n_embd},
                    {"attn_conv_in", ld.attn_conv_in, n_embd},
                    {"Qcur", ld.q, size_t(c.q_dim())},
                    {"Kcur", ld.k, kv_dim},
                    {"Vcur", ld.v, kv_dim},
                    {"attn_conv_out", ld.attn_conv_out, n_embd},
                    {"ffn_inp", ld.ffn_inp, n_embd},
                    {"ffn_norm", ld.ffn_norm, n_embd},
                    {"ffn_conv_in", ld.ffn_conv_in, n_embd},
                    {"ffn_out", ld.ffn_out, n_embd},
                    {"ffn_conv_out", ld.ffn_conv_out, n_embd},
                    {"l_out", ld.l_out, n_embd},
                };
                for (const auto& t : layer_tensors) {
                    const std::string name = std::string(t.name) + "-" + std::to_string(il);
                    std::vector<float> host(size_t(B) * t.width);
                    gpu::copy_async(host.data(), t.dev, host.size() * sizeof(float), stream);
                    stream.sync();
                    const std::vector<float> ref = dump.read_f32(name);
                    tally(tensors, name, host.data(), ref.data(), host.size(), at);
                }
            }
            {
                const std::vector<float> got = download(*pd.result, size_t(B) * n_embd, stream);
                const std::vector<float> ref = dump.read_f32("result_norm");
                tally(tensors, "result_norm", got.data(), ref.data(), got.size(), at);
            }
            {
                std::vector<float> got = download(*pd.logits, size_t(B) * size_t(c.n_vocab), stream);
                const std::vector<float> ref = dump.read_f32("result_output");
                REQUIRE(ref.size() == got.size());
                const float scale = c.logit_scale > 0.0f ? c.logit_scale : 1.0f;
                const float cap = c.selector_softcap_post ? 0.0f : c.final_logit_softcapping;
                for (float& x : got) {
                    x *= scale;
                    if (cap > 0.0f)
                        x = cap * std::tanh(x / cap);
                }
                tally(tensors, "result_output", got.data(), ref.data(), got.size(), at);
            }
            {
                // Informational: the lattice's candidate sets move with the near-boundary logits; the walk's
                // proposals are what the draft consumes.
                const std::vector<float> got = download(*pd.lattice, n_embd * size_t(B), stream);
                const std::vector<float> ref = dump.read_f32("dflash2_lattice");
                REQUIRE(ref.size() == got.size());
                int id_mismatches = 0;
                std::vector<float> got_scores, ref_scores;
                for (int p = 1; p <= n_pos; ++p) {
                    for (size_t k = 0; k < top_k; ++k) {
                        const size_t ix = size_t(p) * n_embd + k;
                        if (int32_t(std::lround(got[ix])) != int32_t(std::lround(ref[ix])))
                            ++id_mismatches;
                    }
                    const size_t base = size_t(p) * n_embd + top_k;
                    got_scores.insert(got_scores.end(), got.begin() + std::ptrdiff_t(base),
                                      got.begin() + std::ptrdiff_t(base + top_k * top_k));
                    ref_scores.insert(ref_scores.end(), ref.begin() + std::ptrdiff_t(base),
                                      ref.begin() + std::ptrdiff_t(base + top_k * top_k));
                }
                lattice_id_mismatches += id_mismatches;
                const Metrics sm = compare(got_scores.data(), ref_scores.data(), got_scores.size());
                worst_lattice_score = std::max(worst_lattice_score, sm.rel_rms);
                const Metrics whole = compare(got.data(), ref.data(), got.size());
                MESSAGE(at, ": lattice ids off ", id_mismatches, ", score rel-RMS ", sm.rel_rms, ", whole ",
                        whole.rel_rms, " (reference spread ", reference_spread("dflash2_lattice"), ")");
            }

            // The greedy proposals: ids exactly, q within the reference's noise.
            const std::vector<ProposalRow> rows = read_proposals(dir / "proposals.txt");
            REQUIRE(rows.size() == size_t(n_pos));
            REQUIRE(proposal.tokens.size() == rows.size());
            for (size_t j = 0; j < rows.size(); ++j) {
                if (proposal.tokens[j] != rows[j].token)
                    ++proposal_token_mismatches;
                CHECK_MESSAGE(proposal.tokens[j] == rows[j].token, at, " proposal ", j + 1, ": got ",
                              proposal.tokens[j], ", fixture ", rows[j].token);
                const double qd = std::abs(double(proposal.token_p[j]) - double(rows[j].q_max));
                worst_proposal_q = std::max(worst_proposal_q, qd);
                CHECK_MESSAGE(qd <= kProposalQBound, at, " proposal ", j + 1, " q ", proposal.token_p[j], " vs ",
                              rows[j].q_max);
                for (size_t k = 0; k < top_k; ++k) {
                    const bool chosen = proposal.cand_ids[j * top_k + k] == proposal.tokens[j];
                    CHECK(proposal.cand_q[j * top_k + k] == (chosen ? 1.0f : 0.0f));
                }
            }

            // Determinism: the same call twice gives bit-identical proposals.
            DflashProposal again;
            must(model.draft(0, T, anchor, n_pos, greedy, 0.0f, again, stream.get()));
            stream.sync();
            CHECK(same_proposal(proposal, again));

            // p_min stops the walk before the first row whose max q is below it: just above the first row's q
            // yields nothing, just below yields that row.
            REQUIRE(proposal.token_p[0] < 1.0f);
            const float q0 = proposal.token_p[0];
            DflashProposal gated;
            must(model.draft(0, T, anchor, n_pos, greedy, std::min(1.0f, q0 + 1e-3f), gated, stream.get()));
            stream.sync();
            CHECK(gated.tokens.empty());
            must(model.draft(0, T, anchor, n_pos, greedy, q0 - 1e-3f, gated, stream.get()));
            stream.sync();
            CHECK(gated.tokens.size() >= 1);
            CHECK(gated.tokens[0] == proposal.tokens[0]);

            kernels::SamplingParams sampled;
            sampled.temperature = 1.0f;
            sampled.seed = 1234;
            sampled.step = 0;
            DflashProposal s0, s1;
            must(model.draft(0, T, anchor, n_pos, sampled, 0.0f, s0, stream.get()));
            stream.sync();
            must(model.draft(0, T, anchor, n_pos, sampled, 0.0f, s1, stream.get()));
            stream.sync();
            CHECK(same_proposal(s0, s1));
            CHECK(s0.tokens.size() == size_t(n_pos));
            CHECK(s0.cand_q.size() == size_t(n_pos) * top_k);
            for (size_t j = 0; j < s0.tokens.size(); ++j) {
                float sum = 0.0f;
                for (size_t k = 0; k < top_k; ++k)
                    sum += s0.cand_q[j * top_k + k];
                CHECK_MESSAGE(std::abs(sum - 1.0f) < 1e-5f, at, " sampled row ", j, " sums to ", sum);
            }
            // The sampled q is the lattice softmax at the predecessor the draw walked from.
            for (size_t j = 0; j < s0.tokens.size(); ++j) {
                size_t chosen = top_k;
                for (size_t k = 0; k < top_k; ++k)
                    if (s0.cand_ids[j * top_k + k] == s0.tokens[j])
                        chosen = k;
                REQUIRE(chosen < top_k);
                size_t pred = 0;
                if (j > 0)
                    for (size_t k = 0; k < top_k; ++k)
                        if (s0.cand_ids[(j - 1) * top_k + k] == s0.tokens[j - 1])
                            pred = k;
                std::vector<float> host_score(top_k);
                gpu::copy_async(host_score.data(),
                                static_cast<const float*>(pd.lattice->data()) +
                                    (std::ptrdiff_t(j) + 1) * std::ptrdiff_t(n_embd) +
                                    std::ptrdiff_t(top_k) + std::ptrdiff_t(pred * top_k),
                                top_k * sizeof(float), stream);
                stream.sync();
                const int best = int(std::max_element(host_score.begin(), host_score.end()) - host_score.begin());
                double denom = 0.0;
                for (size_t k = 0; k < top_k; ++k)
                    denom += std::exp(double(host_score[k] - host_score[size_t(best)]));
                for (size_t k = 0; k < top_k; ++k) {
                    const float q = float(std::exp(double(host_score[k] - host_score[size_t(best)])) / denom);
                    CHECK_MESSAGE(std::abs(q - s0.cand_q[j * top_k + k]) < 1e-4f, at, " sampled q row ", j,
                                  " candidate ", k);
                }
            }

            // The target's own taps through the same draft: for the prompts that ran whole, the reference proposals
            // must still come out (the 8k run only covered a prefix, so its fixture proposals do not apply).
            const auto cap = captured.find(prompt);
            if (cap != captured.end() && cap->second.tokens == T) {
                const TargetTaps& ct = cap->second;
                gpu::copy_async(d_features.data(), ct.taps.data(), ct.taps.size() * sizeof(float), stream);
                must(model.reset_slot(0, stream.get()));
                must(model.after_step(0, ct.pos0, int(ct.n), 0, static_cast<const float*>(d_features.data()),
                                      stream.get()));
                DflashProposal from_target;
                must(model.draft(0, T, anchor, n_pos, greedy, 0.0f, from_target, stream.get()));
                stream.sync();
                REQUIRE(from_target.tokens.size() == proposal.tokens.size());
                int mismatches = 0;
                for (size_t j = 0; j < from_target.tokens.size(); ++j)
                    mismatches += from_target.tokens[j] != proposal.tokens[j];
                // Informational for 0085: the draft sees the target's own rounding here; the fixture-tap run above
                // is the exact reference. The taps are within the target's text-path error, so a few near-boundary
                // greedy ids move.
                MESSAGE(at, ": proposals from our target taps off ", mismatches, "/", from_target.tokens.size());
            }
            if (std::strcmp(prompt, "8k") == 0) {
                DflashModel timed_model = must(DflashModel::create(draft, {0, 1, max_inject}));
                timed_model.set_head(must(DflashHead::create(target, target_rt, B, c.n_vocab)));
                const Stopwatch injection_timer;
                for (int64_t first = 0; first < T; first += max_inject) {
                    const int n = int(std::min<int64_t>(max_inject, T - first));
                    must(timed_model.after_step(0, first, n, first, static_cast<const float*>(d_features.data()),
                                                stream.get()));
                }
                stream.sync();
                const double injection_ms = injection_timer.elapsed_ms();
                DflashProposal timed;
                must(timed_model.draft(0, T, anchor, n_pos, greedy, 0.0f, timed, stream.get()));
                const DflashTiming& timing = timed_model.timing();
                MESSAGE(std::string(variant.name), "/8k: injection ", injection_ms, " ms total (", injection_ms / 4.0,
                        " ms/chunk of 2048), block ", timing.block_ms, " ms, selector ", timing.selector_ms, " ms");
            }
        }

        // Acceptance: injection and every block activation within the reference's own attention-path spread,
        // proposals exact, q within kProposalQBound, and deterministic proposals. The raw ratios stay in the log.
        double worst_ratio = 0.0;
        std::string worst_tensor;
        double worst_kv = 0.0;
        std::string worst_kv_name;
        for (const auto& [name, w] : tensors) {
            if (is_kv_injected(name))
                continue; // the explicit loop below
            const double spread = reference_spread(name);
            if (spread < 0.0)
                continue;
            const double bound = name == "inp_g_embeddings"
                                     ? kInjectionBound
                                     : std::max(spread, kReassociationFloor) * kSpreadFactor;
            const double ratio = w.rel_rms / bound;
            if (ratio > worst_ratio) {
                worst_ratio = ratio;
                worst_tensor = name + " " + w.where;
            }
            CHECK_MESSAGE(w.rel_rms <= bound, std::string(variant.name), ": ", name, " rel-RMS ", w.rel_rms,
                          " exceeds the reference spread ", spread, " x ", kSpreadFactor);
        }
        CHECK_MESSAGE(tensors["inp_g_embeddings"].rel_rms <= kInjectionBound, std::string(variant.name),
                      ": inp_g_embeddings rel-RMS ", tensors["inp_g_embeddings"].rel_rms);
        for (int il = 0; il < c.n_layer; ++il) {
            for (const std::string& name :
                 {std::string("Kcur_injected-") + std::to_string(il), std::string("Vcur_injected-") + std::to_string(il)}) {
                CHECK_MESSAGE(tensors[name].rel_rms <= kKvInjectionBound, std::string(variant.name), ": ", name,
                              " rel-RMS ", tensors[name].rel_rms);
                if (tensors[name].rel_rms > worst_kv) {
                    worst_kv = tensors[name].rel_rms;
                    worst_kv_name = name;
                }
            }
        }
        CHECK_MESSAGE(proposal_token_mismatches == 0, std::string(variant.name), ": ",
                      proposal_token_mismatches, " greedy proposal ids differ");
        CHECK_MESSAGE(worst_proposal_q <= kProposalQBound, std::string(variant.name), ": proposal q max-abs ",
                      worst_proposal_q);
        MESSAGE(std::string(variant.name), ": worst error/bound ", worst_ratio, " at ", worst_tensor,
                ", worst K/V injection ", worst_kv, " (", worst_kv_name, "), proposal tokens off ",
                proposal_token_mismatches, ", q ", worst_proposal_q, ", lattice ids off ", lattice_id_mismatches,
                ", lattice score rel ", worst_lattice_score);
    }
}