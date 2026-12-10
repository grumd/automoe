// Dumps llama.cpp's DFlash2 reference path for the draft parity tests: the five target layer taps, the injected
// target features and K/V, the draft block activations, the selector lattice and the greedy proposals.
// Built against an existing llama.cpp build by tools/fixtures/CMakeLists.txt, never by the main build.
//
// usage: dflash_dump --out DIR --prompt FILE -- <llama.cpp common args with -m target -md draft>
//
// The llama.cpp arguments must load the target (for example -m model.gguf --ple engram.gguf_file -ngl 99 -ot
// exps=CPU) and the DFlash2 draft (-md draft.gguf --spec-type draft-dflash2 --spec-draft-n-max 7). The run is the
// public speculative path: common_speculative_process() injects the target taps after every target batch and
// common_speculative_draft() runs the [anchor, MASK x n] block and walks the selector lattice.
//
// Writes DIR/tensors.bin, DIR/index.txt, DIR/tokens.txt, DIR/prompt.txt, DIR/proposals.txt and DIR/run.txt, in the
// format of tools/fixtures/README.md. Run it with GGML_CUDA_DISABLE_FUSION=1 and LLAMA_DFLASH_DEV=0: the callback
// stops the graph at every dumped node, and the host feature path keeps llama_get_embeddings_layer_inp() available.

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include "log.h"
#include "speculative.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Entry {
    std::string name;
    bool is_i32 = false;
    int axis = 0; // outermost non-trivial axis: token rows for the taps, block positions for the block
    int64_t ne[4] = {1, 1, 1, 1};
    std::vector<int64_t> rows; // global token positions along `axis`; empty for tensors without a token axis
    std::vector<float> data;
};

// One llama_process call's worth of graph names. Calls accumulate into the same entries along the token axis.
struct Dump {
    std::regex names;
    std::string leaf_name; // an input leaf to dump as well (the scheduler only visits computed nodes)
    ggml_tensor* leaf = nullptr;
    bool leaf_dumped = false;
    bool token_rows = true;
    int64_t row0 = 0;
    int64_t row_n = 0;
    std::vector<Entry> entries;
    std::map<std::string, size_t> by_name;
    std::map<std::string, int> seen; // per call: a name can label several nodes
    std::vector<uint8_t> raw;
    bool failed = false;
    int64_t non_finite = 0;
    int64_t n_values = 0;

    void begin_call(int64_t first, int64_t n, bool token_rows_) {
        row0 = first;
        row_n = n;
        token_rows = token_rows_;
        seen.clear();
        leaf = nullptr;
        leaf_dumped = false;
    }

    bool matches(const std::string& name) const {
        // llama.cpp names graph nodes `name` or `name-il`; scheduler copies and views carry `#` or spaces
        static const std::regex plain(R"(^[A-Za-z_.0-9]+(-[0-9]+)?$)");
        return std::regex_match(name, plain) && std::regex_search(name, names);
    }
};

std::string ranges(const std::vector<int64_t>& rows) {
    std::string s;
    for (size_t i = 0; i < rows.size();) {
        size_t j = i;
        while (j + 1 < rows.size() && rows[j + 1] == rows[j] + 1) {
            ++j;
        }
        s += (s.empty() ? "" : ",") + std::to_string(rows[i]) + "-" + std::to_string(rows[j]);
        i = j + 1;
    }
    return s;
}

// `name` overrides the graph name, for input leaves the scheduler copied under a backend-prefixed name
bool dump_tensor(Dump& st, ggml_tensor* t, const char* name = nullptr) {
    const bool is_i32 = t->type == GGML_TYPE_I32;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16 && !is_i32) {
        LOG_ERR("%s: %s has unsupported type %s\n", __func__, t->name, ggml_type_name(t->type));
        return false;
    }

    int axis = 3;
    while (axis > 0 && t->ne[axis] == 1) {
        --axis;
    }

    std::vector<int64_t> keep, rows;
    if (st.token_rows) {
        if (t->ne[axis] != st.row_n) {
            LOG_ERR("%s: %s has %lld rows, expected %lld\n", __func__, t->name, (long long)t->ne[axis],
                    (long long)st.row_n);
            return false;
        }
        for (int64_t i = 0; i < st.row_n; ++i) {
            keep.push_back(i);
            rows.push_back(st.row0 + i);
        }
    } else {
        for (int64_t i = 0; i < t->ne[axis]; ++i) {
            keep.push_back(i);
        }
    }

    std::string dump_name = name != nullptr ? name : t->name;
    const int n = st.seen[dump_name]++;
    if (n > 0) {
        dump_name += "#" + std::to_string(n);
    }
    auto it = st.by_name.find(dump_name);
    if (it == st.by_name.end()) {
        it = st.by_name.emplace(dump_name, st.entries.size()).first;
        Entry e;
        e.name = dump_name;
        e.is_i32 = is_i32;
        e.axis = axis;
        for (int d = 0; d < 4; ++d) {
            e.ne[d] = d == axis ? 0 : t->ne[d];
        }
        st.entries.push_back(std::move(e));
    }
    Entry& e = st.entries[it->second];
    bool same = e.axis == axis && e.is_i32 == is_i32;
    for (int d = 0; d < 4; ++d) {
        same = same && (d == axis || e.ne[d] == t->ne[d]);
    }
    if (!same) {
        LOG_ERR("%s: %s changes shape or type between calls\n", __func__, dump_name.c_str());
        return false;
    }

    st.raw.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, st.raw.data(), 0, st.raw.size());

    int64_t ne[4] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    ne[axis] = (int64_t)keep.size();
    e.data.reserve(e.data.size() + (size_t)(ne[0] * ne[1] * ne[2] * ne[3]));
    int64_t idx[4];
    for (idx[3] = 0; idx[3] < ne[3]; ++idx[3]) {
        for (idx[2] = 0; idx[2] < ne[2]; ++idx[2]) {
            for (idx[1] = 0; idx[1] < ne[1]; ++idx[1]) {
                for (idx[0] = 0; idx[0] < ne[0]; ++idx[0]) {
                    size_t off = 0;
                    for (int d = 0; d < 4; ++d) {
                        off += (size_t)(d == axis ? keep[idx[d]] : idx[d]) * t->nb[d];
                    }
                    const uint8_t* p = st.raw.data() + off;
                    float v;
                    switch (t->type) {
                    case GGML_TYPE_F16:
                        v = ggml_fp16_to_fp32(*(const ggml_fp16_t*)p);
                        break;
                    case GGML_TYPE_BF16:
                        v = ggml_bf16_to_fp32(*(const ggml_bf16_t*)p);
                        break;
                    default:
                        std::memcpy(&v, p, 4);
                        break; // f32, and i32 with its bits kept
                    }
                    if (!std::isfinite(v)) {
                        ++st.non_finite;
                    }
                    e.data.push_back(v);
                }
            }
        }
    }
    e.ne[axis] += ne[axis];
    e.rows.insert(e.rows.end(), rows.begin(), rows.end());
    st.n_values += ne[0] * ne[1] * ne[2] * ne[3];
    return true;
}

// the scheduler copies the input leaf to the device and names the copy "<backend>#inp_target_features#<id>"
ggml_tensor* find_leaf(ggml_tensor* t, const char* name, std::set<ggml_tensor*>& seen) {
    if (t == nullptr || !seen.insert(t).second) {
        return nullptr;
    }
    if (t->op == GGML_OP_NONE && std::strstr(t->name, name) != nullptr) {
        return t;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (ggml_tensor* r = find_leaf(t->src[i], name, seen)) {
            return r;
        }
    }
    return nullptr;
}

// the draft context has one eval callback for both its graphs: the injection batch and the noise block
struct DraftCb {
    Dump* active = nullptr;
};

bool eval_cb_impl(Dump& st, ggml_tensor* t, bool ask) {
    if (ask) {
        // the input leaf is not a computed node: find it from the first node and read it once the inputs are set
        if (!st.leaf_name.empty() && st.leaf == nullptr) {
            std::set<ggml_tensor*> seen;
            st.leaf = find_leaf(t, st.leaf_name.c_str(), seen);
            if (st.leaf != nullptr) {
                return true;
            }
        }
        return st.matches(t->name);
    }
    if (st.leaf != nullptr && !st.leaf_dumped) {
        if (!dump_tensor(st, st.leaf, st.leaf_name.c_str())) {
            st.failed = true;
            return false;
        }
        st.leaf_dumped = true;
    }
    if (!st.matches(t->name)) {
        return true;
    }
    if (!dump_tensor(st, t)) {
        st.failed = true;
        return false;
    }
    return true;
}

bool eval_cb(ggml_tensor* t, bool ask, void* user_data) {
    return eval_cb_impl(*(Dump*)user_data, t, ask);
}

bool draft_cb(ggml_tensor* t, bool ask, void* user_data) {
    auto& cb = *(DraftCb*)user_data;
    return eval_cb_impl(*cb.active, t, ask);
}

// appends a tensor built by the dumper (not read from the graph), e.g. the canonicalized selector lattice
bool dump_values(Dump& st, const std::string& name, const int64_t ne[4], const std::vector<float>& data) {
    Entry e;
    e.name = name;
    e.axis = 1;
    int64_t want = 1;
    for (int d = 0; d < 4; ++d) {
        e.ne[d] = ne[d];
        want *= ne[d];
    }
    if ((int64_t)data.size() != want) {
        LOG_ERR("%s: %s has %zu values, expected %lld\n", __func__, name.c_str(), data.size(), (long long)want);
        return false;
    }
    for (float v : data) {
        if (!std::isfinite(v)) {
            ++st.non_finite;
        }
    }
    st.n_values += want;
    st.by_name[name] = st.entries.size();
    e.data = data;
    st.entries.push_back(std::move(e));
    return true;
}

bool read_file(const std::string& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    std::stringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

std::string meta_str(const llama_model* model, const char* key, const char* fallback) {
    char buf[4096] = {};
    if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) < 0) {
        return fallback;
    }
    return buf;
}

bool write_dump(const std::vector<Dump*>& dumps, const std::string& dir, int64_t n_tokens) {
    std::FILE* bin = std::fopen((dir + "/tensors.bin").c_str(), "wb");
    std::FILE* index = std::fopen((dir + "/index.txt").c_str(), "w");
    if (!bin || !index) {
        LOG_ERR("cannot open outputs in %s\n", dir.c_str());
        return false;
    }
    std::fprintf(index, "# dflash_dump index: name type ne0 ne1 ne2 ne3 offset rows\n");
    std::fprintf(index, "# n_tokens %lld\n", (long long)n_tokens);
    uint64_t offset = 0;
    int64_t non_finite = 0, n_values = 0;
    bool ok = true;
    for (Dump* d : dumps) {
        non_finite += d->non_finite;
        n_values += d->n_values;
        for (const Entry& e : d->entries) {
            const size_t nbytes = e.data.size() * sizeof(float);
            ok = ok && std::fwrite(e.data.data(), 1, nbytes, bin) == nbytes;
            bool all = e.rows.empty() || (int64_t)e.rows.size() == n_tokens;
            std::fprintf(index, "%s %s %lld %lld %lld %lld %llu %s\n", e.name.c_str(), e.is_i32 ? "i32" : "f32",
                         (long long)e.ne[0], (long long)e.ne[1], (long long)e.ne[2], (long long)e.ne[3],
                         (unsigned long long)offset, all ? "all" : ranges(e.rows).c_str());
            offset += nbytes;
        }
    }
    ok = std::fclose(bin) == 0 && ok;
    ok = std::fclose(index) == 0 && ok;
    LOG_INF("dumped %lld f32 values, %llu bytes, %lld non-finite\n", (long long)n_values, (unsigned long long)offset,
            (long long)non_finite);
    return ok && non_finite == 0;
}

int64_t count_entries(const Dump& d) {
    return (int64_t)d.entries.size();
}

} // namespace

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string out_dir, prompt_path;
    int i = 1;
    for (; i < argc && std::strcmp(argv[i], "--") != 0; i += 2) {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", argv[i]);
            return 1;
        }
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--out") {
            out_dir = v;
        } else if (a == "--prompt") {
            prompt_path = v;
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 1;
        }
    }
    if (out_dir.empty() || prompt_path.empty() || i >= argc) {
        std::fprintf(stderr, "usage: %s --out DIR --prompt FILE -- <llama args>\n", argv[0]);
        return 1;
    }
    std::string cmdline;
    for (int j = 0; j < argc; ++j) {
        cmdline += (j ? " " : "") + std::string(argv[j]);
    }

    // common_params_parse sees argv[0] followed by the llama.cpp arguments
    std::vector<char*> largv = {argv[0]};
    for (int j = i + 1; j < argc; ++j) {
        largv.push_back(argv[j]);
    }

    Dump target_dump, inject_dump, block_dump;
    target_dump.names = std::regex("^layer_inp-0$"); // replaced once the draft's target_layer_ids are known
    target_dump.token_rows = true;
    inject_dump.names = std::regex("^(inp_g_embeddings|Kcur_injected|Vcur_injected)-?[0-9]*$");
    inject_dump.leaf_name = "inp_target_features";
    inject_dump.token_rows = true;
    block_dump.names =
        std::regex("^inp_noise_embd$|^(noise_norm|attn_conv_in|Qcur|Kcur|Vcur|attn_conv_out|ffn_inp|ffn_norm|"
                   "ffn_conv_in|ffn_out|ffn_conv_out|l_out)-[0-9]+$|^result_norm$|^result_output$");
    block_dump.token_rows = false;
    DraftCb draft_cb_state;

    common_params params;
    common_init();
    if (!common_params_parse((int)largv.size(), largv.data(), params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }
    params.warmup = false;
    params.cb_eval = eval_cb;
    params.cb_eval_user_data = &target_dump;

    std::string prompt;
    if (!read_file(prompt_path, prompt)) {
        LOG_ERR("cannot read the prompt file %s\n", prompt_path.c_str());
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    auto init = common_init_from_params(params);
    llama_model* model_tgt = init->model();
    llama_context* ctx_tgt = init->context();
    if (!model_tgt || !ctx_tgt) {
        LOG_ERR("failed to init the target\n");
        return 1;
    }
    if (!params.speculative.has_dft()) {
        LOG_ERR("pass the DFlash2 draft with -md FILE and --spec-type draft-dflash2\n");
        return 1;
    }

    // the draft context of common_speculative_init_from_params(), with our eval callback attached
    common_params spec_params = common_base_params_to_speculative(params);
    auto mparams_dft = common_model_params_to_llama(spec_params);
    auto cparams_dft = common_context_params_to_llama(spec_params);
    // Measurement only: keep the target on its -fa setting and change only the draft's attention path.
    if (std::getenv("DFLASH_DRAFT_FA_OFF") != nullptr) {
        cparams_dft.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    cparams_dft.n_ctx = llama_n_ctx(ctx_tgt);
    cparams_dft.ctx_other = ctx_tgt;
    cparams_dft.cb_eval = draft_cb;
    cparams_dft.cb_eval_user_data = &draft_cb_state;
    llama_model* model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams_dft);
    if (model_dft == nullptr) {
        LOG_ERR("failed to load the draft %s\n", params.speculative.draft.mparams.path.c_str());
        return 1;
    }
    llama_context* ctx_dft = llama_init_from_model(model_dft, cparams_dft);
    if (ctx_dft == nullptr) {
        LOG_ERR("failed to create the draft context\n");
        return 1;
    }

    const int32_t* target_layers = llama_model_target_layer_ids(model_dft);
    const uint32_t n_target_layers = llama_model_target_layer_ids_n(model_dft);
    if (target_layers == nullptr || n_target_layers == 0) {
        LOG_ERR("the draft has no dflash.target_layers\n");
        return 1;
    }
    {
        std::string re = "^layer_inp-(";
        for (uint32_t k = 0; k < n_target_layers; ++k) {
            re += (k ? "|" : "") + std::to_string(target_layers[k]);
        }
        re += ")$";
        target_dump.names = std::regex(re);
    }

    const int block_size = std::atoi(meta_str(model_dft, "dflash.block_size", "16").c_str());
    const int top_k = llama_model_dflash_selector_top_k(model_dft);
    const llama_vocab* vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab* vocab_dft = llama_model_get_vocab(model_dft);
    const llama_token mask_id = llama_vocab_mask(vocab_dft);
    const int n_embd_dft = llama_model_n_embd(model_dft);
    const int64_t n_vocab = llama_vocab_n_tokens(vocab_tgt);
    if (top_k <= 0 || block_size <= 1 || mask_id == LLAMA_TOKEN_NULL || n_embd_dft <= 0) {
        LOG_ERR("bad draft metadata: block %d, top_k %d, mask %d, n_embd %d\n", block_size, top_k, (int)mask_id,
                n_embd_dft);
        return 1;
    }
    const int n_draft = block_size - 1;

    const std::vector<llama_token> tokens =
        common_tokenize(vocab_tgt, prompt, llama_vocab_get_add_bos(vocab_tgt), true);
    const int64_t n_tokens = (int64_t)tokens.size();
    if (n_tokens == 0 || n_tokens + block_size > (int64_t)llama_n_ctx(ctx_tgt)) {
        LOG_ERR("%lld tokens: the prompt plus the %d-token block must fit the context (%u)\n", (long long)n_tokens,
                block_size, llama_n_ctx(ctx_tgt));
        return 1;
    }

    params.speculative.draft.ctx_tgt = ctx_tgt;
    params.speculative.draft.ctx_dft = ctx_dft;
    common_speculative* spec = common_speculative_init(params.speculative, 1);
    if (spec == nullptr) {
        LOG_ERR("failed to init the speculative driver\n");
        return 1;
    }
    if (common_speculative_n_max(spec) != n_draft) {
        LOG_ERR("n_max %d, the draft block yields %d (pass --spec-draft-n-max %d)\n", common_speculative_n_max(spec),
                n_draft, n_draft);
        return 1;
    }

    // target prefill in ubatches; the driver injects each ubatch's taps into the draft ring
    common_batch batch(ctx_tgt);
    const int64_t n_ubatch = llama_n_ubatch(ctx_tgt);
    std::string slices;
    for (int64_t first = 0; first < n_tokens; first += n_ubatch) {
        const int64_t n = std::min(n_ubatch, n_tokens - first);
        batch.clear();
        for (int64_t p = first; p < first + n; ++p) {
            batch.add(tokens[p], (llama_pos)p, 0, p + 1 == n_tokens);
        }
        target_dump.begin_call(first, n, true);
        const int rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        llama_synchronize(ctx_tgt);
        if (rc != 0 || target_dump.failed) {
            LOG_ERR("target decode failed (rc %d)\n", rc);
            return 1;
        }
        inject_dump.begin_call(first, n, true);
        draft_cb_state.active = &inject_dump;
        if (!common_speculative_process(spec, batch)) {
            LOG_ERR("target feature injection failed\n");
            return 1;
        }
        if (inject_dump.failed || inject_dump.leaf == nullptr) {
            LOG_ERR("injection dump failed (leaf %s)\n", inject_dump.leaf == nullptr ? "missing" : "dumped");
            return 1;
        }
        slices += (slices.empty() ? "" : " ") + std::to_string(first) + "-" + std::to_string(first + n - 1);
    }

    // greedy anchor: the pending token at position n_tokens, as the server's temp-0 sampler would pick it
    const float* logits = llama_get_logits_ith(ctx_tgt, -1);
    if (logits == nullptr) {
        LOG_ERR("no logits from the target prefill\n");
        return 1;
    }
    llama_token anchor = 0;
    float anchor_logit = logits[0], second_logit = -INFINITY;
    for (int64_t v = 1; v < n_vocab; ++v) {
        if (logits[v] > anchor_logit) {
            second_logit = anchor_logit;
            anchor_logit = logits[v];
            anchor = (llama_token)v;
        } else if (logits[v] > second_logit) {
            second_logit = logits[v];
        }
    }

    common_speculative_begin(spec, 0, tokens);

    // one [anchor, MASK x n_draft] block at n_tokens .. n_tokens + n_draft
    llama_tokens proposals;
    auto& dp = common_speculative_get_draft_params(spec, 0);
    dp.drafting = true;
    dp.pos0 = (llama_pos)n_tokens;
    dp.id_last = anchor;
    dp.prompt = &tokens;
    dp.result = &proposals;
    block_dump.begin_call(0, block_size, false);
    draft_cb_state.active = &block_dump;
    common_speculative_draft(spec);
    if (block_dump.failed) {
        LOG_ERR("draft block dump failed\n");
        return 1;
    }
    if ((int)proposals.size() != n_draft) {
        LOG_ERR("the draft returned %zu proposals, expected %d\n", proposals.size(), n_draft);
        return 1;
    }

    // The lattice the walk read: [n_embd, block_size] f32, row i = candidate ids (top_k) + scores (top_k^2).
    // llama.cpp's ggml_top_k leaves the candidates unordered and the order varies run to run, so sort each block
    // position's candidates by token id and permute its score block consistently (the previous position's order
    // gives the score columns). The greedy token of every position is unchanged; the dump becomes reproducible.
    const float* lattice = llama_get_embeddings_nextn(ctx_dft);
    if (lattice == nullptr) {
        LOG_ERR("no selector lattice from the draft\n");
        return 1;
    }
    std::vector<float> canon((size_t)n_embd_dft * block_size, 0.0f);
    std::vector<int> canon_prev(top_k); // previous position's old index for each canonical index
    for (int pos = 1; pos <= n_draft; ++pos) {
        const float* src = lattice + (size_t)pos * n_embd_dft;
        std::vector<int> order(top_k);
        for (int k = 0; k < top_k; ++k) {
            order[k] = k;
        }
        std::sort(order.begin(), order.end(), [src](int a, int b) { return src[a] < src[b]; });
        float* dst = canon.data() + (size_t)pos * n_embd_dft;
        for (int k = 0; k < top_k; ++k) {
            dst[k] = src[order[k]];
        }
        for (int pred = 0; pred < top_k; ++pred) {
            // position 1 has no predecessor candidate set: all its score columns are the same repeated row
            for (int succ = 0; succ < top_k; ++succ) {
                const int col = pos == 1 ? 0 : canon_prev[pred];
                dst[top_k + pred * top_k + succ] = src[top_k + col * top_k + order[succ]];
            }
        }
        canon_prev = order;
    }
    {
        const int64_t ne[4] = {n_embd_dft, block_size, 1, 1};
        if (!dump_values(block_dump, "dflash2_lattice", ne, canon)) {
            return 1;
        }
    }

    std::string proposals_txt;
    {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "# llama.cpp common_speculative_impl_draft_dflash2 greedy walk of dflash2_lattice\n"
                      "# anchor %d pos0 %lld n_draft %d top_k %d block_size %d mask %d\n"
                      "# position <i> token <id> predecessor <p> q_max <q> ; q = softmax(scores .. / 1.0) over the "
                      "top_k candidates\n",
                      (int)anchor, (long long)n_tokens, n_draft, top_k, block_size, (int)mask_id);
        proposals_txt += buf;
    }
    {
        int predecessor = 0;
        for (int pos = 1; pos <= n_draft; ++pos) {
            const float* row = canon.data() + (size_t)pos * n_embd_dft;
            const float* scores = row + top_k + (size_t)predecessor * top_k;
            int best = 0;
            for (int k = 1; k < top_k; ++k) {
                if (scores[k] > scores[best]) {
                    best = k;
                }
            }
            const llama_token token = (llama_token)row[best];
            if (token != proposals[pos - 1]) {
                LOG_ERR("walk mismatch at position %d: lattice %d, driver %d\n", pos, (int)token,
                        (int)proposals[pos - 1]);
                return 1;
            }
            std::vector<float> q(top_k);
            double sum = 0.0;
            for (int k = 0; k < top_k; ++k) {
                q[k] = std::exp(scores[k] - scores[best]);
                sum += q[k];
            }
            char buf[256];
            std::snprintf(buf, sizeof(buf), "# position %d token %d predecessor %d q_max %.9g\n", pos, (int)token, best,
                          q[best] / sum);
            proposals_txt += buf;
            for (int k = 0; k < top_k; ++k) {
                std::snprintf(buf, sizeof(buf), "cand %d %d %.9g %.9g\n", k, (int)row[k], scores[k], q[k] / sum);
                proposals_txt += buf;
            }
            predecessor = best;
        }
    }

    if (!write_dump({&target_dump, &inject_dump, &block_dump}, out_dir, n_tokens)) {
        return 1;
    }

    {
        std::ofstream tok(out_dir + "/tokens.txt");
        for (size_t p = 0; p < tokens.size(); ++p) {
            tok << tokens[p] << (p + 1 < tokens.size() ? " " : "\n");
        }
    }
    {
        std::ofstream out(out_dir + "/prompt.txt", std::ios::binary);
        out.write(prompt.data(), (std::streamsize)prompt.size());
    }
    {
        std::ofstream out(out_dir + "/proposals.txt");
        out << proposals_txt;
    }

    std::ofstream run(out_dir + "/run.txt");
    run << "command: " << cmdline << "\n";
    for (const char* var :
         {"CUDA_VISIBLE_DEVICES", "GGML_CUDA_DISABLE_FUSION", "GGML_CUDA_DISABLE_GRAPHS", "LLAMA_DFLASH_DEV"}) {
        if (const char* v = std::getenv(var)) {
            run << "env: " << var << "=" << v << "\n";
        }
    }
    run << "llama.cpp: " << llama_build_info() << " (commit " << llama_commit() << ")\n";
    run << "model paths:";
    for (const std::string& p : params.model.get_paths()) {
        run << " " << p;
    }
    run << "\n";
    run << "draft: " << params.speculative.draft.mparams.path << "\n";
    run << "n_tokens: " << n_tokens << "\n";
    run << "context tokens: " << n_tokens << "-" << n_tokens + block_size - 1 << " (anchor + " << n_draft << " MASK)\n";
    run << "n_ctx: " << llama_n_ctx(ctx_tgt) << "\n";
    run << "n_batch: " << llama_n_batch(ctx_tgt) << "\n";
    run << "n_ubatch: " << n_ubatch << "\n";
    run << "decoded as ubatches (one llama_process + injection call each): " << slices << "\n";
    run << "flash_attn: " << llama_flash_attn_type_name(params.flash_attn_type) << "\n";
    run << "threads: " << llama_n_threads(ctx_tgt) << " / batch " << llama_n_threads_batch(ctx_tgt) << "\n";
    run << "target_layers:";
    for (uint32_t k = 0; k < n_target_layers; ++k) {
        run << " " << target_layers[k];
    }
    run << "\n";
    run << "block_size: " << block_size << "\n";
    run << "selector_top_k: " << top_k << "\n";
    run << "mask_token_id: " << (int)mask_id << "\n";
    run << "draft_causal: " << meta_str(model_dft, "dflash.attention.causal", "?") << "\n";
    run << "sliding_window: " << meta_str(model_dft, "dflash.attention.sliding_window", "?") << "\n";
    run << "rope_dimension_count: " << meta_str(model_dft, "dflash.rope.dimension_count", "?") << "\n";
    run << "rope_freq_base: " << meta_str(model_dft, "dflash.rope.freq_base", "?") << "\n";
    // the integer arrays (rope_sections, sliding_window_pattern) are not exposed by the C API; see the reference doc
    run << "conv_kernel_size: " << meta_str(model_dft, "dflash.conv_kernel_size", "?") << "\n";
    run << "conv_group_size: " << meta_str(model_dft, "dflash.conv_group_size", "?") << "\n";
    run << "selector_rank: " << meta_str(model_dft, "dflash.selector_rank", "?") << "\n";
    run << "anchor: " << (int)anchor << " token " << common_token_to_piece(vocab_tgt, anchor) << "\n";
    run << "anchor_logit: " << anchor_logit << "\n";
    run << "anchor_top2_gap: " << anchor_logit - second_logit << "\n";
    run << "proposals:";
    for (llama_token id : proposals) {
        run << " " << (int)id;
    }
    run << "\n";
    run << "dumped tensors: " << count_entries(target_dump) << " target, " << count_entries(inject_dump) << " inject, "
        << count_entries(block_dump) << " block\n";
    for (size_t d = 0; d < ggml_backend_dev_count(); ++d) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        run << "device " << d << ": " << ggml_backend_dev_name(dev) << " (" << ggml_backend_dev_description(dev)
            << ")\n";
    }

    std::string proposal_ids;
    for (llama_token id : proposals) {
        proposal_ids += (proposal_ids.empty() ? "" : " ") + std::to_string(id);
    }
    LOG_INF("target %lld tokens in %s, anchor %d, proposals %s\n", (long long)n_tokens, slices.c_str(), (int)anchor,
            proposal_ids.c_str());

    llama_perf_context_print(ctx_tgt);
    common_speculative_free(spec);
    llama_free(ctx_dft);
    llama_model_free(model_dft);
    llama_backend_free();
    return 0;
}
