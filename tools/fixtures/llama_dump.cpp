// Dumps named llama.cpp graph tensors of one prompt evaluation as raw f32/i32, for the per-layer parity tests.
// Built against an existing llama.cpp build by tools/fixtures/CMakeLists.txt, never by the main build.
//
// usage: llama_dump --out DIR --prompt FILE [--names REGEX] [--outputs N] [--edge K] -- <llama.cpp common args>
//
// Writes DIR/tensors.bin, DIR/index.txt, DIR/tokens.txt and DIR/run.txt (format in tools/fixtures/README.md).
//   --names   ECMAScript regex searched in the full tensor name (`l_last-3`); default: every cb() name
//   --outputs logits for the last N positions only; 0 (default) = every position
//   --edge    keep only the first K and last K token rows of per-token tensors (0 = all rows)
// The prompt is decoded in slices of n_ubatch tokens. With more than one slice, only per-token tensors (token axis
// outermost) can be dumped; their rows are concatenated across slices.

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Entry {
    std::string name;
    bool is_i32 = false;
    int axis = 0; // outermost non-trivial axis: tokens for per-token tensors, outputs for logits
    int64_t ne[4] = {1, 1, 1, 1};
    std::vector<int64_t> rows; // global token positions along `axis`; empty for tensors without a token axis
    std::vector<float> data;
};

struct DumpState {
    std::regex names;
    int64_t n_tokens = 0;
    int64_t edge = 0;
    int64_t out_first = 0; // first position that has logits
    int64_t ub_first = 0;  // first position of the slice being decoded
    int64_t ub_n = 0;      // tokens in that slice
    bool sliced = false;   // more than one slice
    std::vector<Entry> entries;
    std::map<std::string, size_t> by_name;
    std::map<std::string, int> seen; // per slice: a name can label several nodes (Kcur before and after RoPE)
    std::vector<uint8_t> raw;
    bool failed = false;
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

bool dump_tensor(DumpState& st, ggml_tensor* t) {
    const bool is_i32 = t->type == GGML_TYPE_I32;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16 && !is_i32) {
        LOG_ERR("%s: %s has unsupported type %s\n", __func__, t->name, ggml_type_name(t->type));
        return false;
    }

    int axis = 3;
    while (axis > 0 && t->ne[axis] == 1) {
        --axis;
    }

    // keep[i]: index along `axis` in this slice; rows[i]: its global position (no rows: no token axis)
    std::vector<int64_t> keep, rows;
    const int64_t first = std::max(st.out_first, st.ub_first);
    const int64_t n_out = std::max<int64_t>(0, st.ub_first + st.ub_n - first);
    if (std::strcmp(t->name, "result_output") == 0) {
        if (t->ne[axis] != n_out && !(n_out == 0 && ggml_nelements(t) == 0)) {
            LOG_ERR("%s: result_output has %lld rows, expected %lld\n", __func__, (long long)t->ne[axis],
                    (long long)n_out);
            return false;
        }
        if (n_out == 0) {
            return true; // a slice without outputs
        }
        for (int64_t i = 0; i < t->ne[axis]; ++i) {
            keep.push_back(i);
            rows.push_back(first + i);
        }
    } else if (t->ne[axis] == st.ub_n) {
        for (int64_t i = 0; i < st.ub_n; ++i) {
            const int64_t p = st.ub_first + i;
            if (st.edge == 0 || 2 * st.edge >= st.n_tokens || p < st.edge || p >= st.n_tokens - st.edge) {
                keep.push_back(i);
                rows.push_back(p);
            }
        }
    } else if (st.sliced) {
        LOG_ERR("%s: %s has no token axis and the prompt spans several slices\n", __func__, t->name);
        return false;
    } else if (n_out < st.ub_n && t->ne[axis] == n_out) {
        // likely cropped to the output rows (result_norm), which only result_output is labeled for
        LOG_ERR("%s: %s looks cropped to the %lld output rows; dump it with --outputs 0\n", __func__, t->name,
                (long long)n_out);
        return false;
    } else {
        for (int64_t i = 0; i < t->ne[axis]; ++i) {
            keep.push_back(i);
        }
    }

    std::string name = t->name;
    const int n = st.seen[name]++;
    if (n > 0) {
        name += "#" + std::to_string(n);
    }
    auto it = st.by_name.find(name);
    if (it == st.by_name.end()) {
        it = st.by_name.emplace(name, st.entries.size()).first;
        Entry e;
        e.name = name;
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
        LOG_ERR("%s: %s changes shape or type between slices\n", __func__, name.c_str());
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
                    e.data.push_back(v);
                }
            }
        }
    }
    e.ne[axis] += ne[axis];
    e.rows.insert(e.rows.end(), rows.begin(), rows.end());
    return true;
}

bool eval_cb(ggml_tensor* t, bool ask, void* user_data) {
    auto& st = *(DumpState*)user_data;
    // llama.cpp names graph nodes `name` or `name-il`; scheduler copies and views carry `#` or spaces
    static const std::regex cb_name(R"(^[A-Za-z_.]+(-[0-9]+)?$)");
    const bool want = std::regex_match(t->name, cb_name) && std::regex_search(t->name, st.names);
    if (ask) {
        return want;
    }
    if (want && !dump_tensor(st, t)) {
        st.failed = true;
        return false;
    }
    return true;
}

bool write_dump(const DumpState& st, const std::string& dir) {
    std::FILE* bin = std::fopen((dir + "/tensors.bin").c_str(), "wb");
    std::FILE* index = std::fopen((dir + "/index.txt").c_str(), "w");
    if (!bin || !index) {
        LOG_ERR("cannot open outputs in %s\n", dir.c_str());
        return false;
    }
    std::fprintf(index, "# llama_dump index: name type ne0 ne1 ne2 ne3 offset rows\n");
    std::fprintf(index, "# n_tokens %lld\n", (long long)st.n_tokens);
    uint64_t offset = 0;
    bool ok = true;
    for (const Entry& e : st.entries) {
        const size_t nbytes = e.data.size() * sizeof(float);
        ok = ok && std::fwrite(e.data.data(), 1, nbytes, bin) == nbytes;
        bool all = e.rows.empty() || (int64_t)e.rows.size() == st.n_tokens;
        std::fprintf(index, "%s %s %lld %lld %lld %lld %llu %s\n", e.name.c_str(), e.is_i32 ? "i32" : "f32",
                     (long long)e.ne[0], (long long)e.ne[1], (long long)e.ne[2], (long long)e.ne[3],
                     (unsigned long long)offset, all ? "all" : ranges(e.rows).c_str());
        offset += nbytes;
    }
    ok = std::fclose(bin) == 0 && ok;
    ok = std::fclose(index) == 0 && ok;
    LOG_INF("dumped %zu tensors, %llu bytes\n", st.entries.size(), (unsigned long long)offset);
    return ok;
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

} // namespace

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string out_dir, prompt_path, names = ".";
    int64_t n_outputs = 0, edge = 0;
    int i = 1;
    for (; i < argc && std::strcmp(argv[i], "--") != 0; i += 2) {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", argv[i]);
            return 1;
        }
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--out")
            out_dir = v;
        else if (a == "--prompt")
            prompt_path = v;
        else if (a == "--names")
            names = v;
        else if (a == "--outputs")
            n_outputs = std::stoll(v);
        else if (a == "--edge")
            edge = std::stoll(v);
        else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 1;
        }
    }
    if (out_dir.empty() || prompt_path.empty() || i >= argc) {
        std::fprintf(stderr,
                     "usage: %s --out DIR --prompt FILE [--names REGEX] [--outputs N] [--edge K] -- <llama args>\n",
                     argv[0]);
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

    common_params params;
    common_init();
    if (!common_params_parse((int)largv.size(), largv.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    std::string prompt;
    if (!read_file(prompt_path, prompt)) {
        LOG_ERR("cannot read the prompt file %s\n", prompt_path.c_str());
        return 1;
    }

    DumpState st;
    st.names = std::regex(names);
    st.edge = edge;

    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval = eval_cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;

    auto init = common_init_from_params(params);
    llama_model* model = init->model();
    llama_context* ctx = init->context();
    if (!model || !ctx) {
        LOG_ERR("failed to init\n");
        return 1;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    const std::vector<llama_token> tokens = common_tokenize(vocab, prompt, llama_vocab_get_add_bos(vocab), true);
    st.n_tokens = (int64_t)tokens.size();
    const int64_t n_ubatch = llama_n_ubatch(ctx);
    if (st.n_tokens == 0 || st.n_tokens > (int64_t)llama_n_ctx(ctx)) {
        LOG_ERR("%lld tokens: the prompt must fit the context (%u)\n", (long long)st.n_tokens, llama_n_ctx(ctx));
        return 1;
    }
    if (n_outputs <= 0 || n_outputs > st.n_tokens) {
        n_outputs = st.n_tokens;
    }
    st.out_first = st.n_tokens - n_outputs;
    st.sliced = st.n_tokens > n_ubatch;

    // layer_inp nodes exist only when requested; unmasked h_nextn keeps the last layer uncropped (all rows)
    const int n_layer = llama_model_n_layer(model); // trunk layers, without the MTP block
    for (int il = 0; il < n_layer; ++il) {
        if (std::regex_search("layer_inp-" + std::to_string(il), st.names)) {
            llama_set_embeddings_layer_inp(ctx, il, true);
        }
    }
    llama_set_embeddings_nextn(ctx, true, false);

    std::string slices;
    common_batch batch(ctx);
    const auto t0 = std::chrono::steady_clock::now();
    for (st.ub_first = 0; st.ub_first < st.n_tokens; st.ub_first += n_ubatch) {
        st.ub_n = std::min(n_ubatch, st.n_tokens - st.ub_first);
        st.seen.clear();
        batch.clear();
        for (int64_t p = st.ub_first; p < st.ub_first + st.ub_n; ++p) {
            batch.add(tokens[p], (llama_pos)p, 0, p >= st.out_first);
        }
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        llama_synchronize(ctx);
        if (rc != 0 || st.failed) {
            LOG_ERR("decode failed (rc %d)\n", rc);
            return 1;
        }
        slices +=
            (slices.empty() ? "" : " ") + std::to_string(st.ub_first) + "-" + std::to_string(st.ub_first + st.ub_n - 1);
    }
    // timing stays out of run.txt so that every output file is reproducible byte for byte
    LOG_INF("decode with dumping: %.2f s\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (!write_dump(st, out_dir)) {
        return 1;
    }

    std::ofstream tok(out_dir + "/tokens.txt");
    for (size_t p = 0; p < tokens.size(); ++p) {
        tok << tokens[p] << (p + 1 < tokens.size() ? " " : "\n");
    }

    std::ofstream run(out_dir + "/run.txt");
    run << "command: " << cmdline << "\n";
    for (const char* var : {"CUDA_VISIBLE_DEVICES", "GGML_CUDA_DISABLE_FUSION", "GGML_CUDA_DISABLE_GRAPHS"}) {
        if (const char* v = std::getenv(var)) {
            run << "env: " << var << "=" << v << "\n";
        }
    }
    run << "llama.cpp: " << llama_build_info() << " (commit " << llama_commit() << ")\n";
    run << "n_tokens: " << st.n_tokens << "\n";
    run << "logits for positions: " << st.out_first << "-" << st.n_tokens - 1 << "\n";
    run << "n_ctx: " << llama_n_ctx(ctx) << "\n";
    run << "n_batch: " << llama_n_batch(ctx) << "\n";
    run << "n_ubatch: " << n_ubatch << "\n";
    run << "decoded as ubatches (one llama_process call each): " << slices << "\n";
    run << "flash_attn: " << llama_flash_attn_type_name(params.flash_attn_type) << "\n";
    run << "threads: " << llama_n_threads(ctx) << " / batch " << llama_n_threads_batch(ctx) << "\n";
    for (size_t d = 0; d < ggml_backend_dev_count(); ++d) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        run << "device " << d << ": " << ggml_backend_dev_name(dev) << " (" << ggml_backend_dev_description(dev)
            << ")\n";
    }
    run << "layers: " << n_layer << " trunk + " << llama_model_n_layer_nextn(model) << " MTP\n";

    llama_perf_context_print(ctx);
    llama_backend_free();
    return 0;
}
