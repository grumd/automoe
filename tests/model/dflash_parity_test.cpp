// The DFlash2 draft forward against the llama.cpp fixtures. Both draft quants x three prompts:
// injection (inp_g_embeddings, Kcur_injected/Vcur_injected), every block activation, result_norm, result_output and
// the selector lattice, then the greedy proposals and their q. The target's token_embd and output are uploaded
// straight from the reference GGUF, which is what 0084's Qwen4 services will provide.

#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "base/time.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/dflash_draft.h"
#include "model/dflash_weights.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using namespace am;
using am::test::DumpReader;
using am::test::must;

namespace {

namespace fs = std::filesystem;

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

// One tensor's worst metrics over a whole run, and where.
struct TensorWorst {
    double rel_rms = 0.0;
    double max_abs = 0.0;
    std::string where;
};

void tally(TensorWorst& w, const float* got, const float* ref, size_t n, const std::string& where) {
    const Metrics m = compare(got, ref, n);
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
    double bound;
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
            float* ptrs[12] = {ld.noise_norm,   ld.attn_conv_in, ld.q,          ld.k,         ld.v,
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
    MESSAGE("activation parity is limited by llama.cpp's F16 flash-attention accumulation: its own -fa off vs "
            "-fa on differs by 1.7e-2 (l_out-0) and 1.2e-1 (l_out-4) on the same fixtures, while an fp32-accumulating "
            "kernel is 12x closer than that at layer 0");

    // The target's token_embd and output, uploaded as 0084's Qwen4 views will be.
    const fs::path target_part = model_dir / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    if (!fs::exists(target_part))
        FAIL("reference target not found: ", target_part.string());
    std::vector<std::string> target_paths{target_part.string()};
    const GgufModel target_model = must(GgufModel::open(target_paths));
    const TensorInfo* te = target_model.tensor("token_embd.weight");
    const TensorInfo* out = target_model.tensor("output.weight");
    REQUIRE(te != nullptr);
    REQUIRE(out != nullptr);
    const gpu::DeviceBuffer te_buf = must(gpu::DeviceBuffer::create(0, te->bytes));
    const gpu::DeviceBuffer out_buf = must(gpu::DeviceBuffer::create(0, out->bytes));
    gpu::copy_async(te_buf.data(), te->data, te->bytes, stream);
    gpu::copy_async(out_buf.data(), out->data, out->bytes, stream);
    stream.sync();
    const kernels::WeightView te_view{te_buf.data(), te->type, te->ne[0], te->ne[1],
                                      row_bytes(*quant_info(te->type), te->ne[0])};
    const kernels::WeightView out_view{out_buf.data(), out->type, out->ne[0], out->ne[1],
                                       row_bytes(*quant_info(out->type), out->ne[0])};
    MESSAGE("target head: token_embd ", quant_info(te->type)->name, " ", te->ne[0], "x", te->ne[1], ", output ",
            quant_info(out->type)->name, " ", out->ne[0], "x", out->ne[1]);

    const Variant variants[] = {{"Q8_0", "q8_0", 2e-3}, {"Q4_K_M", "q4_k_m", 3e-3}};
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
        model.set_head(must(DflashHead::create(te_view, out_view, 0, 0, c.n_vocab, B)));
        MESSAGE(std::string(variant.name), ": ring ", double(model.ring_bytes()) / (1024.0 * 1024.0), " MiB (", model.max_seqs(),
                " seqs x ", model.ring_tokens(), " tokens), weights ",
                double(model.weight_bytes()) / (1024.0 * 1024.0), " MiB, scratch ",
                double(model.scratch_bytes()) / (1024.0 * 1024.0), " MiB");

        double worst_activation = 0.0;
        std::string worst_where;
        double worst_proposal_q = 0.0;
        int proposal_token_mismatches = 0;
        double worst_lattice = 0.0;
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

            std::vector<TensorWorst> layer_worst(size_t(c.n_layer));
            TensorWorst w_g, w_noise, w_result, w_logits;

            for (int64_t first = 0; first < T; first += max_inject) {
                const int n = int(std::min<int64_t>(max_inject, T - first));
                must(model.after_step(0, first, n, first, static_cast<const float*>(d_features.data()), stream.get()));
                const std::string chunk = at + "@" + std::to_string(first);
                const std::vector<float> g = download(*pd.g, size_t(n) * n_embd, stream);
                tally(w_g, g.data(), ref_g.data() + first * n_embd, g.size(), "g " + chunk);
                for (int il = 0; il < c.n_layer; ++il) {
                    const std::vector<float> k = download(pd.k[size_t(il)], size_t(n) * kv_dim, stream);
                    const std::vector<float> v = download(pd.v[size_t(il)], size_t(n) * kv_dim, stream);
                    tally(layer_worst[size_t(il)], k.data(), ref_k[size_t(il)].data() + first * kv_dim, k.size(),
                          "Kcur_injected-" + std::to_string(il) + " " + chunk);
                    tally(layer_worst[size_t(il)], v.data(), ref_v[size_t(il)].data() + first * kv_dim, v.size(),
                          "Vcur_injected-" + std::to_string(il) + " " + chunk);
                }
            }

            const kernels::SamplingParams greedy;
            DflashProposal proposal;
            must(model.draft(0, T, anchor, n_pos, greedy, 0.0f, proposal, stream.get()));
            stream.sync();

            // Every block activation.
            REQUIRE(proposal.tokens.size() == size_t(n_pos));
            {
                const std::vector<float> got = download(*pd.inp_noise, size_t(B) * n_embd, stream);
                const std::vector<float> ref = dump.read_f32("inp_noise_embd");
                tally(w_noise, got.data(), ref.data(), got.size(), "inp_noise_embd " + at);
            }
            for (int il = 0; il < c.n_layer; ++il) {
                const DflashLayerDump& ld = pd.layer_dump[size_t(il)];
                const struct {
                    const char* name;
                    const float* dev;
                    size_t width;
                } tensors[] = {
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
                for (const auto& t : tensors) {
                    const std::string name = std::string(t.name) + "-" + std::to_string(il);
                    std::vector<float> host(size_t(B) * t.width);
                    gpu::copy_async(host.data(), t.dev, host.size() * sizeof(float), stream);
                    stream.sync();
                    const std::vector<float> ref = dump.read_f32(name);
                    tally(layer_worst[size_t(il)], host.data(), ref.data(), host.size(), name + " " + at);
                }
            }
            {
                const std::vector<float> got = download(*pd.result, size_t(B) * n_embd, stream);
                const std::vector<float> ref = dump.read_f32("result_norm");
                tally(w_result, got.data(), ref.data(), got.size(), "result_norm " + at);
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
                tally(w_logits, got.data(), ref.data(), got.size(), "result_output " + at);
            }
            {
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
                    std::vector<int32_t> ids(top_k);
                    for (size_t k = 0; k < top_k; ++k)
                        ids[k] = int32_t(std::lround(got[size_t(p) * n_embd + k]));
                    CHECK(std::is_sorted(ids.begin(), ids.end()));
                    const size_t base = size_t(p) * n_embd + top_k;
                    got_scores.insert(got_scores.end(), got.begin() + std::ptrdiff_t(base),
                                      got.begin() + std::ptrdiff_t(base + top_k * top_k));
                    ref_scores.insert(ref_scores.end(), ref.begin() + std::ptrdiff_t(base),
                                      ref.begin() + std::ptrdiff_t(base + top_k * top_k));
                }
                lattice_id_mismatches += id_mismatches;
                CHECK_MESSAGE(id_mismatches == 0, at, ": ", id_mismatches, " lattice candidate ids differ");
                const Metrics m = compare(got_scores.data(), ref_scores.data(), got_scores.size());
                worst_lattice = std::max(worst_lattice, m.rel_rms);
                CHECK_MESSAGE(m.rel_rms <= 1e-2, at, ": lattice scores rel-RMS ", m.rel_rms);
                MESSAGE(at, ": lattice scores rel-RMS ", m.rel_rms, " max-abs ", m.max_abs);
            }

            // The greedy proposals: ids exactly, q_max and the one-hot candidate q as the driver reports them.
            const std::vector<ProposalRow> rows = read_proposals(dir / "proposals.txt");
            REQUIRE(rows.size() == size_t(n_pos));
            REQUIRE(proposal.tokens.size() == rows.size());
            CHECK(proposal.cand_ids.size() == rows.size() * top_k);
            CHECK(proposal.cand_q.size() == rows.size() * top_k);
            for (size_t j = 0; j < rows.size(); ++j) {
                if (proposal.tokens[j] != rows[j].token)
                    ++proposal_token_mismatches;
                CHECK_MESSAGE(proposal.tokens[j] == rows[j].token, at, " proposal ", j + 1, ": got ",
                              proposal.tokens[j], ", fixture ", rows[j].token);
                for (size_t k = 0; k < top_k; ++k) {
                    CHECK(proposal.cand_ids[j * top_k + k] == rows[j].ids[k]);
                    const bool chosen = proposal.cand_ids[j * top_k + k] == proposal.tokens[j];
                    CHECK(proposal.cand_q[j * top_k + k] == (chosen ? 1.0f : 0.0f));
                }
                CHECK(proposal.token_p[j] > 0.0f);
                const double qd = std::abs(double(proposal.token_p[j]) - double(rows[j].q_max));
                worst_proposal_q = std::max(worst_proposal_q, qd);
                CHECK_MESSAGE(qd <= 1e-2, at, " proposal ", j + 1, " q ", proposal.token_p[j], " vs ",
                              rows[j].q_max);
            }

            // Determinism: the same call twice gives bit-identical proposals, and the lattice order is canonical.
            DflashProposal again;
            must(model.draft(0, T, anchor, n_pos, greedy, 0.0f, again, stream.get()));
            stream.sync();
            CHECK(same_proposal(proposal, again));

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
                for (size_t k = 0; k < top_k; ++k) {
                    CHECK(s0.cand_ids[j * top_k + k] == rows[j].ids[k]);
                    sum += s0.cand_q[j * top_k + k];
                }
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

            // The first violating activation decides; collect the worst per layer and assert once.
            double prompt_worst = 0.0;
            std::string prompt_where;
            const auto note = [&](const TensorWorst& w) {
                if (w.rel_rms <= prompt_worst)
                    return;
                prompt_worst = w.rel_rms;
                prompt_where = w.where;
            };
            for (const TensorWorst& w : layer_worst)
                note(w);
            for (const TensorWorst* w : {&w_g, &w_noise, &w_result, &w_logits})
                note(*w);
            if (prompt_worst > worst_activation) {
                worst_activation = prompt_worst;
                worst_where = prompt_where;
            }
            MESSAGE(at, ": worst ", prompt_where, " rel-RMS ", prompt_worst, " (bound ", variant.bound, ")");

            if (std::strcmp(prompt, "8k") == 0) {
                DflashModel timed_model = must(DflashModel::create(draft, {0, 1, max_inject}));
                timed_model.set_head(must(DflashHead::create(te_view, out_view, 0, 0, c.n_vocab, B)));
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

        CHECK_MESSAGE(worst_activation <= variant.bound, std::string(variant.name), ": worst activation ",
                      worst_where, " rel-RMS ", worst_activation, " exceeds ", variant.bound);
        CHECK_MESSAGE(worst_lattice <= 1e-2, std::string(variant.name), ": lattice scores rel-RMS ", worst_lattice);
        CHECK_MESSAGE(worst_proposal_q <= 1e-2, std::string(variant.name), ": proposal q max-abs ",
                      worst_proposal_q);
        MESSAGE(std::string(variant.name), ": worst activation ", worst_where, " rel-RMS ", worst_activation,
                ", lattice ids off ", lattice_id_mismatches, ", worst lattice rel-RMS ", worst_lattice,
                ", proposal tokens off ", proposal_token_mismatches, ", worst proposal q ", worst_proposal_q);
    }
}