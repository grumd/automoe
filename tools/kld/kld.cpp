// Top-K reference records and KLD scores against them. Format: tools/kld/README.md.
// Built against an existing llama.cpp build by tools/kld/CMakeLists.txt, never by the main build.
//
// usage: kld record --corpus FILE.ids --out PREFIX --k K -- <llama.cpp common args>
//        kld score  --ref PREFIX --out FILE.json [--k K] -- <llama.cpp common args>
//
// record runs the model teacher-forced over every sequence of the corpus and writes PREFIX.bin and PREFIX.txt.
// score runs a candidate over the same tokens and writes per-part and per-sequence statistics; --k scores against
// the first K of the stored entries only (the K validation).

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "llama.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Sequence {
    std::string label;
    std::vector<llama_token> tokens;
    int64_t first = 0;  // first position whose next-token distribution is recorded
    int64_t gen = 0;    // first generated token (tokens.size() if none)
    uint64_t offset = 0; // byte offset of the sequence in PREFIX.bin

    int64_t n_records() const { return std::max<int64_t>(0, (int64_t)tokens.size() - 1 - first); }
};

// Statistics of one candidate position against its reference record.
struct Score {
    double kld = 0;
    double nll = 0;      // -log q of the actual next token
    bool same_top = false;
    bool generated = false; // the next token was sampled by the reference (chat transcripts)
    int64_t pos = 0;
};

std::string join_args(int argc, char** argv) {
    std::string s;
    for (int i = 0; i < argc; ++i) {
        s += (i ? " " : "") + std::string(argv[i]);
    }
    return s;
}

std::string env_lines() {
    std::string s;
    for (const char* var : {"CUDA_VISIBLE_DEVICES", "GGML_CUDA_DISABLE_FUSION", "GGML_CUDA_DISABLE_GRAPHS"}) {
        if (const char* v = std::getenv(var)) {
            s += std::string("env ") + var + "=" + v + "\n";
        }
    }
    return s;
}

// Model outputs must be finite: a NaN would make the top-K order and every statistic meaningless.
bool all_finite(const float* l, int n) {
    for (int j = 0; j < n; ++j) {
        if (!std::isfinite(l[j])) {
            return false;
        }
    }
    return true;
}

// Writes `data` to path.tmp, then renames it to path, so a stopped run leaves no partial file.
bool write_file(const std::string& path, const std::string& data) {
    {
        std::ofstream f(path + ".tmp", std::ios::binary);
        f << data;
        f.close();
        if (!f) {
            LOG_ERR("cannot write %s.tmp\n", path.c_str());
            return false;
        }
    }
    if (std::rename((path + ".tmp").c_str(), path.c_str()) != 0) {
        LOG_ERR("cannot rename %s.tmp\n", path.c_str());
        return false;
    }
    return true;
}

// Runs `fn(i, n)` on n_threads threads over [0, n), static interleaved partition.
void parallel_for(int64_t n, const std::function<void(int, int64_t)>& fn) {
    const int n_threads = (int)std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (int t = 0; t < n_threads; ++t) {
        pool.emplace_back([&, t] {
            for (int64_t i = t; i < n; i += n_threads) {
                fn(t, i);
            }
        });
    }
    for (auto& th : pool) {
        th.join();
    }
}

// Decodes one sequence from an empty memory in slices of n_batch tokens, with outputs for the positions
// first..n-2. After each slice, `on_logits(pos0, n, logits)` gets the logits of positions pos0..pos0+n-1.
bool decode_sequence(llama_context* ctx, const Sequence& seq,
                     const std::function<void(int64_t, int64_t, const std::vector<const float*>&)>& on_logits) {
    llama_memory_clear(llama_get_memory(ctx), true);
    const int64_t n = (int64_t)seq.tokens.size();
    const int64_t n_batch = llama_n_batch(ctx);
    common_batch batch(ctx);
    std::vector<const float*> rows;
    for (int64_t b = 0; b < n; b += n_batch) {
        const int64_t m = std::min(n_batch, n - b);
        batch.clear();
        int64_t out0 = -1;
        for (int64_t p = b; p < b + m; ++p) {
            const bool out = p >= seq.first && p < n - 1;
            if (out && out0 < 0) {
                out0 = p;
            }
            batch.add(seq.tokens[p], (llama_pos)p, 0, out);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("%s: decode failed at position %lld\n", seq.label.c_str(), (long long)b);
            return false;
        }
        if (out0 < 0) {
            continue;
        }
        rows.clear();
        for (int64_t p = out0; p < std::min(b + m, n - 1); ++p) {
            rows.push_back(llama_get_logits_ith(ctx, (int32_t)(p - b)));
        }
        on_logits(out0, (int64_t)rows.size(), rows);
    }
    return true;
}

struct Model {
    common_params params;
    common_init_result_ptr init;
    llama_context* ctx = nullptr;
    int n_vocab = 0;
};

bool load_model(int argc, char** argv, int first_arg, Model& m) {
    std::vector<char*> largv = {argv[0]};
    for (int j = first_arg; j < argc; ++j) {
        largv.push_back(argv[j]);
    }
    common_init();
    if (!common_params_parse((int)largv.size(), largv.data(), m.params, LLAMA_EXAMPLE_COMMON)) {
        return false;
    }
    llama_backend_init();
    llama_numa_init(m.params.numa);
    m.params.warmup = false;
    m.init = common_init_from_params(m.params);
    m.ctx = m.init->context();
    if (!m.init->model() || !m.ctx) {
        LOG_ERR("failed to load the model\n");
        return false;
    }
    m.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m.init->model()));
    return true;
}

bool fits_context(const Model& m, const std::vector<Sequence>& seqs) {
    for (const Sequence& s : seqs) {
        if ((int64_t)s.tokens.size() > (int64_t)llama_n_ctx(m.ctx)) {
            LOG_ERR("%s: %zu tokens do not fit the context (%u)\n", s.label.c_str(), s.tokens.size(),
                    llama_n_ctx(m.ctx));
            return false;
        }
    }
    return true;
}

void progress(const char* what, size_t i, size_t n, const Sequence& s, double seconds, int64_t done, int64_t total,
              double elapsed) {
    LOG_INF("%s %zu/%zu %s: %zu tokens in %.1f s (%.0f tok/s); %lld/%lld tokens, ETA %.0f s\n", what, i + 1, n,
            s.label.c_str(), s.tokens.size(), seconds, (double)s.tokens.size() / seconds, (long long)done,
            (long long)total, elapsed / (double)done * (double)(total - done));
}

// ----------------------------------------------------------------------------------------------------- record

// corpus file: one sequence per line, `label first gen id id ...`
bool read_corpus(const std::string& path, std::vector<Sequence>& seqs) {
    std::ifstream in(path);
    if (!in) {
        LOG_ERR("cannot open %s\n", path.c_str());
        return false;
    }
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        Sequence s;
        ss >> s.label >> s.first >> s.gen;
        for (llama_token t; ss >> t;) {
            s.tokens.push_back(t);
        }
        if (!ss.eof() || s.tokens.size() < 2 || s.first < 0 || s.gen > (int64_t)s.tokens.size()) {
            LOG_ERR("%s: bad line for sequence %s\n", path.c_str(), s.label.c_str());
            return false;
        }
        seqs.push_back(std::move(s));
    }
    return !seqs.empty();
}

int record(int argc, char** argv, int first_arg, const std::string& corpus, const std::string& prefix, int k) {
    std::vector<Sequence> seqs;
    Model m;
    if (!read_corpus(corpus, seqs) || !load_model(argc, argv, first_arg, m) || !fits_context(m, seqs)) {
        return 1;
    }
    const int n_vocab = m.n_vocab;
    if (k < 1 || k > n_vocab) {
        LOG_ERR("--k must be in 1..%d\n", n_vocab);
        return 1;
    }
    for (const Sequence& s : seqs) {
        for (llama_token t : s.tokens) {
            if (t < 0 || t >= n_vocab) {
                LOG_ERR("%s: token %d is outside the vocabulary\n", s.label.c_str(), t);
                return 1;
            }
        }
    }
    const size_t rec_bytes = 8 + 8 * (size_t)k;

    const std::string bin_tmp = prefix + ".bin.tmp";
    std::FILE* bin = std::fopen(bin_tmp.c_str(), "wb");
    if (!bin) {
        LOG_ERR("cannot open %s\n", bin_tmp.c_str());
        return 1;
    }
    std::vector<std::vector<int32_t>> idx(std::max(1u, std::thread::hardware_concurrency()));
    std::vector<uint8_t> out;
    uint64_t offset = 0;
    int64_t done = 0, total = 0;
    for (const Sequence& s : seqs) {
        total += (int64_t)s.tokens.size();
    }
    std::atomic<bool> bad_logits = false;
    const auto t_start = std::chrono::steady_clock::now();
    for (size_t si = 0; si < seqs.size(); ++si) {
        Sequence& s = seqs[si];
        const auto t0 = std::chrono::steady_clock::now();
        s.offset = offset;
        bool written = std::fwrite(s.tokens.data(), 4, s.tokens.size(), bin) == s.tokens.size();
        offset += 4 * s.tokens.size();
        const bool ok = decode_sequence(m.ctx, s, [&](int64_t pos0, int64_t n, const std::vector<const float*>& rows) {
            out.assign((size_t)n * rec_bytes, 0);
            parallel_for(n, [&](int t, int64_t i) {
                const float* l = rows[i];
                if (!all_finite(l, n_vocab)) {
                    bad_logits = true;
                    return;
                }
                std::vector<int32_t>& ix = idx[t];
                float mx = l[0];
                for (int j = 1; j < n_vocab; ++j) {
                    mx = std::max(mx, l[j]);
                }
                double sum = 0;
                for (int j = 0; j < n_vocab; ++j) {
                    sum += std::exp(l[j] - mx);
                }
                // top K by logit, ties to the lower id, so the stored set is well defined
                ix.resize(n_vocab);
                std::iota(ix.begin(), ix.end(), 0);
                auto before = [l](int32_t a, int32_t b) { return l[a] > l[b] || (l[a] == l[b] && a < b); };
                if (k < n_vocab) {
                    std::nth_element(ix.begin(), ix.begin() + k, ix.end(), before);
                }
                std::sort(ix.begin(), ix.begin() + k, before);
                double rest = 0;
                for (int j = k; j < n_vocab; ++j) {
                    rest += std::exp(l[ix[j]] - mx);
                }
                const double lse = mx + std::log(sum);
                uint8_t* r = out.data() + (size_t)i * rec_bytes;
                const int32_t next = s.tokens[pos0 + i + 1];
                std::memcpy(r, &next, 4);
                std::memcpy(r + 4, ix.data(), 4 * (size_t)k);
                float* lp = (float*)(r + 4 + 4 * (size_t)k);
                for (int j = 0; j < k; ++j) {
                    lp[j] = (float)((double)l[ix[j]] - lse);
                }
                lp[k] = rest > 0 ? (float)std::log(rest / sum) : -std::numeric_limits<float>::infinity();
            });
            written = written && std::fwrite(out.data(), 1, out.size(), bin) == out.size();
        });
        offset += (uint64_t)s.n_records() * rec_bytes;
        if (!ok || !written || bad_logits) {
            LOG_ERR("%s: %s\n", s.label.c_str(), bad_logits ? "non-finite logits" : "failed");
            return 1;
        }
        done += (int64_t)s.tokens.size();
        const auto now = std::chrono::steady_clock::now();
        progress("record", si, seqs.size(), s, std::chrono::duration<double>(now - t0).count(), done, total,
                 std::chrono::duration<double>(now - t_start).count());
    }
    if (std::fclose(bin) != 0) {
        LOG_ERR("cannot write %s\n", bin_tmp.c_str());
        return 1;
    }

    std::string part = corpus.substr(corpus.find_last_of('/') + 1);
    part = part.substr(0, part.find('.'));
    std::ostringstream h;
    h << "automoe-kld 1\n"
      << "part " << part << "\n"
      << "n_vocab " << n_vocab << "\n"
      << "k " << k << "\n"
      << "record_bytes " << rec_bytes << "\n"
      << "n_seq " << seqs.size() << "\n"
      << "model " << m.params.model.path << "\n"
      << "command " << join_args(argc, argv) << "\n"
      << env_lines() << "llama.cpp " << llama_build_info() << " (commit " << llama_commit() << ")\n";
    for (const Sequence& s : seqs) {
        h << "seq " << s.label << " " << s.tokens.size() << " " << s.first << " " << s.gen << " " << s.offset << "\n";
    }
    // the header last: its presence marks a finished part
    if (std::rename(bin_tmp.c_str(), (prefix + ".bin").c_str()) != 0) {
        LOG_ERR("cannot rename %s\n", bin_tmp.c_str());
        return 1;
    }
    if (!write_file(prefix + ".txt", h.str())) {
        return 1;
    }
    LOG_INF("record: %lld tokens in %.1f s\n", (long long)total,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
    llama_perf_context_print(m.ctx);
    return 0;
}

// ------------------------------------------------------------------------------------------------------ score

struct Reference {
    std::map<std::string, std::string> keys;
    int n_vocab = 0;
    int k = 0;
    size_t rec_bytes = 0;
    std::vector<Sequence> seqs;
};

bool read_reference(const std::string& prefix, Reference& ref) {
    std::ifstream h(prefix + ".txt");
    std::string line;
    if (!h || !std::getline(h, line) || line != "automoe-kld 1") {
        LOG_ERR("%s.txt is not an automoe-kld 1 header\n", prefix.c_str());
        return false;
    }
    std::vector<int64_t> lengths;
    while (std::getline(h, line)) {
        const size_t sp = line.find(' ');
        const std::string key = line.substr(0, sp), value = sp == std::string::npos ? "" : line.substr(sp + 1);
        if (key == "seq") {
            std::istringstream ss(value);
            Sequence s;
            int64_t n = 0;
            ss >> s.label >> n >> s.first >> s.gen >> s.offset;
            lengths.push_back(n);
            ref.seqs.push_back(std::move(s));
        } else if (key != "env") {
            ref.keys[key] = value;
        }
    }
    ref.n_vocab = std::stoi(ref.keys["n_vocab"]);
    ref.k = std::stoi(ref.keys["k"]);
    ref.rec_bytes = std::stoull(ref.keys["record_bytes"]);
    if (ref.rec_bytes != 8 + 8 * (size_t)ref.k || ref.seqs.size() != std::stoull(ref.keys["n_seq"])) {
        LOG_ERR("%s.txt: inconsistent header\n", prefix.c_str());
        return false;
    }
    std::ifstream bin(prefix + ".bin", std::ios::binary);
    for (size_t i = 0; i < ref.seqs.size(); ++i) {
        Sequence& s = ref.seqs[i];
        s.tokens.resize(lengths[i]);
        bin.seekg((std::streamoff)s.offset);
        if (!bin.read((char*)s.tokens.data(), 4 * lengths[i])) {
            LOG_ERR("%s.bin: cannot read the tokens of %s\n", prefix.c_str(), s.label.c_str());
            return false;
        }
    }
    return true;
}

double percentile(const std::vector<double>& sorted, double f) {
    const double p = f * (double)(sorted.size() - 1);
    const size_t i = (size_t)p;
    const double w = p - (double)i;
    return (1 - w) * sorted[i] + w * sorted[std::min(i + 1, sorted.size() - 1)];
}

nlohmann::ordered_json stats(const std::vector<const Score*>& v) {
    nlohmann::ordered_json j;
    const size_t n = v.size();
    j["n"] = n;
    if (n == 0) {
        return j;
    }
    std::vector<double> kld;
    double sum = 0, sum2 = 0, nll = 0;
    size_t same = 0, n_nll = 0;
    for (const Score* s : v) {
        kld.push_back(s->kld);
        sum += s->kld;
        sum2 += s->kld * s->kld;
        same += s->same_top;
        if (!s->generated) {
            nll += s->nll;
            ++n_nll;
        }
    }
    std::sort(kld.begin(), kld.end());
    const double mean = sum / (double)n;
    const double var = n > 1 ? std::max(0.0, (sum2 - (double)n * mean * mean) / (double)(n - 1)) : 0.0;
    j["kld_mean"] = mean;
    j["kld_stderr"] = std::sqrt(var / (double)n);
    j["kld_median"] = percentile(kld, 0.5);
    j["kld_p90"] = percentile(kld, 0.9);
    j["kld_p99"] = percentile(kld, 0.99);
    j["kld_p999"] = percentile(kld, 0.999);
    j["kld_max"] = kld.back();
    j["same_top"] = (double)same / (double)n;
    if (n_nll > 0) {
        j["ppl"] = std::exp(nll / (double)n_nll);
        j["ppl_n"] = n_nll;
    }
    return j;
}

int score(int argc, char** argv, int first_arg, const std::string& prefix, const std::string& out_path, int k) {
    Reference ref;
    Model m;
    if (!read_reference(prefix, ref) || !load_model(argc, argv, first_arg, m) || !fits_context(m, ref.seqs)) {
        return 1;
    }
    if (m.n_vocab != ref.n_vocab) {
        LOG_ERR("the reference has %d tokens in its vocabulary, the candidate %d\n", ref.n_vocab, m.n_vocab);
        return 1;
    }
    if (k == 0) {
        k = ref.k;
    }
    if (k < 1 || k > ref.k) {
        LOG_ERR("--k must be in 1..%d\n", ref.k);
        return 1;
    }
    const int n_vocab = m.n_vocab;
    const int kf = ref.k;
    std::ifstream bin(prefix + ".bin", std::ios::binary);
    std::vector<std::vector<uint8_t>> mark(std::max(1u, std::thread::hardware_concurrency()),
                                           std::vector<uint8_t>(n_vocab, 0));
    std::vector<std::vector<Score>> scores(ref.seqs.size());
    std::vector<uint8_t> recs;
    std::atomic<bool> bad = false, bad_logits = false;
    int64_t done = 0, total = 0;
    for (const Sequence& s : ref.seqs) {
        total += (int64_t)s.tokens.size();
    }
    const auto t_start = std::chrono::steady_clock::now();
    for (size_t si = 0; si < ref.seqs.size(); ++si) {
        const Sequence& s = ref.seqs[si];
        const auto t0 = std::chrono::steady_clock::now();
        recs.resize((size_t)s.n_records() * ref.rec_bytes);
        bin.seekg((std::streamoff)(s.offset + 4 * s.tokens.size()));
        if (!bin.read((char*)recs.data(), (std::streamsize)recs.size())) {
            LOG_ERR("%s.bin: cannot read the records of %s\n", prefix.c_str(), s.label.c_str());
            return 1;
        }
        std::vector<Score>& sc = scores[si];
        sc.resize(s.n_records());
        const bool ok = decode_sequence(m.ctx, s, [&](int64_t pos0, int64_t n, const std::vector<const float*>& rows) {
            parallel_for(n, [&](int t, int64_t i) {
                const float* l = rows[i];
                const int64_t pos = pos0 + i;
                const uint8_t* r = recs.data() + (size_t)(pos - s.first) * ref.rec_bytes;
                int32_t next;
                std::memcpy(&next, r, 4);
                const int32_t* ids = (const int32_t*)(r + 4);
                const float* lp = (const float*)(r + 4 + 4 * (size_t)kf);
                if (next != s.tokens[pos + 1]) {
                    bad = true;
                    return;
                }
                if (!all_finite(l, n_vocab)) {
                    bad_logits = true;
                    return;
                }
                float mx = l[0];
                int32_t top = 0;
                for (int j = 1; j < n_vocab; ++j) {
                    if (l[j] > mx) {
                        mx = l[j];
                        top = j;
                    }
                }
                std::vector<uint8_t>& mk = mark[t];
                for (int i2 = 0; i2 < k; ++i2) {
                    mk[ids[i2]] = 1;
                }
                double sum = 0, q_rest = 0;
                for (int j = 0; j < n_vocab; ++j) {
                    const double e = std::exp(l[j] - mx);
                    sum += e;
                    q_rest += mk[j] ? 0.0 : e;
                }
                const double lse = mx + std::log(sum);
                q_rest = std::max(q_rest / sum, std::numeric_limits<double>::min());
                // reference rest bucket for the first k entries: the stored rest plus the entries beyond k
                double p_rest = std::exp((double)lp[kf]);
                for (int i2 = k; i2 < kf; ++i2) {
                    p_rest += std::exp((double)lp[i2]);
                }
                double kld = 0;
                for (int i2 = 0; i2 < k; ++i2) {
                    mk[ids[i2]] = 0;
                    const double logp = lp[i2], logq = (double)l[ids[i2]] - lse;
                    kld += std::exp(logp) * (logp - logq);
                }
                if (p_rest > 0) {
                    kld += p_rest * (std::log(p_rest) - std::log(q_rest));
                }
                Score& o = sc[pos - s.first];
                o.kld = kld;
                o.nll = lse - (double)l[next];
                o.same_top = top == ids[0];
                o.generated = pos + 1 >= s.gen;
                o.pos = pos;
            });
        });
        if (!ok || bad || bad_logits) {
            LOG_ERR("%s: %s\n", s.label.c_str(),
                    bad ? "the records do not match the tokens" : bad_logits ? "non-finite logits" : "decode failed");
            return 1;
        }
        done += (int64_t)s.tokens.size();
        const auto now = std::chrono::steady_clock::now();
        progress("score", si, ref.seqs.size(), s, std::chrono::duration<double>(now - t0).count(), done, total,
                 std::chrono::duration<double>(now - t_start).count());
    }

    nlohmann::ordered_json j;
    j["part"] = ref.keys["part"];
    j["reference"] = prefix;
    j["reference_model"] = ref.keys["model"];
    j["k"] = k;
    j["model"] = m.params.model.path;
    j["command"] = join_args(argc, argv);
    j["env"] = env_lines();
    j["llama.cpp"] = std::string(llama_build_info()) + " (commit " + llama_commit() + ")";

    std::vector<const Score*> all, prompt, gen;
    bool long_seqs = false;
    for (size_t si = 0; si < scores.size(); ++si) {
        for (const Score& s : scores[si]) {
            all.push_back(&s);
            (s.generated ? gen : prompt).push_back(&s);
        }
        long_seqs = long_seqs || ref.seqs[si].tokens.size() > 4096;
    }
    j["all"] = stats(all);
    if (!gen.empty()) {
        j["prompt"] = stats(prompt);
        j["generated"] = stats(gen);
    }
    if (long_seqs) {
        // depth = the position of the predicting token
        const int64_t edges[] = {0, 4096, 16384, 32768, 65536, 131072};
        for (size_t b = 0; b + 1 < std::size(edges); ++b) {
            std::vector<const Score*> v;
            for (const Score* s : all) {
                if (s->pos >= edges[b] && s->pos < edges[b + 1]) {
                    v.push_back(s);
                }
            }
            j["depth"][std::to_string(edges[b] / 1024) + "k-" + std::to_string(edges[b + 1] / 1024) + "k"] = stats(v);
        }
    }
    for (size_t si = 0; si < scores.size(); ++si) {
        std::vector<const Score*> v;
        for (const Score& s : scores[si]) {
            v.push_back(&s);
        }
        nlohmann::ordered_json js = stats(v);
        js["label"] = ref.seqs[si].label;
        j["sequences"].push_back(js);
    }
    if (!write_file(out_path, j.dump(1) + "\n")) {
        return 1;
    }
    const auto& a = j["all"];
    LOG_INF("score %s: %zu positions, KLD mean %.6f +/- %.6f, median %.6f, p99 %.6f, max %.4f, same top %.4f\n",
            j["part"].get<std::string>().c_str(), all.size(), a["kld_mean"].get<double>(),
            a["kld_stderr"].get<double>(), a["kld_median"].get<double>(), a["kld_p99"].get<double>(),
            a["kld_max"].get<double>(), a["same_top"].get<double>());
    llama_perf_context_print(m.ctx);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");
    const std::string usage = std::string("usage: ") + argv[0] +
                              " record --corpus FILE.ids --out PREFIX --k K -- <llama.cpp args>\n"
                              "       " + argv[0] +
                              " score --ref PREFIX --out FILE.json [--k K] -- <llama.cpp args>\n";
    if (argc < 2) {
        std::fputs(usage.c_str(), stderr);
        return 1;
    }
    const std::string mode = argv[1];
    std::string corpus, prefix, out;
    int k = 0;
    int i = 2;
    for (; i < argc && std::strcmp(argv[i], "--") != 0; i += 2) {
        if (i + 1 >= argc) {
            std::fputs(usage.c_str(), stderr);
            return 1;
        }
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--corpus") {
            corpus = v;
        } else if (a == "--out") {
            out = v;
        } else if (a == "--ref") {
            prefix = v;
        } else if (a == "--k") {
            k = std::stoi(v);
        } else {
            std::fprintf(stderr, "unknown option %s\n%s", a.c_str(), usage.c_str());
            return 1;
        }
    }
    if (i >= argc) {
        std::fputs(usage.c_str(), stderr);
        return 1;
    }
    if (mode == "record" && !corpus.empty() && !out.empty() && k > 0) {
        return record(argc, argv, i + 1, corpus, out, k);
    }
    if (mode == "score" && !prefix.empty() && !out.empty()) {
        return score(argc, argv, i + 1, prefix, out, k);
    }
    std::fputs(usage.c_str(), stderr);
    return 1;
}
