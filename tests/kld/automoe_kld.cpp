// End-to-end KLD evaluation binary for automoe against the BF16 top-2048 reference.
// Reuses the exact binary reference format and KLD scoring math from tools/kld/kld.cpp.
//
// Usage:
//   automoe_kld --model <gguf> [--ple <engram.gguf>] --mmproj <mmproj.gguf> --ref <prefix> --out <file.json>
//               [--chunk N] [--device D]
//               [--cache-mib N] [--kv-cache-type f16|q8_0]
//   automoe_kld --model <gguf> [--ple <engram.gguf>] --data-dir <kld_dir> --out-dir <dir> [--parts p1,p2,...] [--chunk
//   N] [--device D] [--cache-mib N] [--kv-cache-type f16|q8_0]
//   automoe_kld --model <gguf> [--ple <engram.gguf>] --corpus <file.ids> --out <prefix> [--k N] [--chunk N]
//               [--device D] [--cache-mib N] [--kv-cache-type f16|q8_0]
// --cache-mib sets the VRAM expert cache; the default is all VRAM left after the model, KV/state and step workspace
// (with fixed headroom; pass `--cache-mib` to cap it explicitly).
// --corpus records an automoe-kld 1 reference: one `.ids` sequence per line, `label first gen id ...`.

#include "../support/page_tables.h"
#include "../support/ram_budget.h"
#include "../support/text_view.h"
#include "base/cpu.h"
#include "base/log.h"
#include "gguf/gguf.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "model/gemma4/gemma4.h"
#include "model/nemochonk/nemochonk.h"
#include "model/qwen4/qwen4.h"
#include "model/vision_image.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"
#include "runtime/state_slots.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

// One image's span in a vision sequence: cells [image_start, image_start + n_image) hold the tower's
// embeddings; the token ids stored for them are <|image_pad|> (PLE hashes that id).
struct Media {
    int64_t image_start = 0;
    int32_t n_image = 0;
    int32_t nx = 0;
    int32_t ny = 0;
    std::string sha256;
    std::string path;
};

struct Sequence {
    std::string label;
    std::vector<int32_t> tokens;
    int64_t first = 0;
    int64_t gen = 0;
    uint64_t offset = 0;
    std::optional<Media> media;
    std::vector<int32_t> positions; // 4 per token (t, y, x, z), vision sequences only

    int64_t n_records() const { return std::max<int64_t>(0, int64_t(tokens.size()) - 1 - first); }
    int64_t records_offset() const {
        return int64_t(offset) + 4 * int64_t(tokens.size()) + (media ? 16 * int64_t(tokens.size()) : 0);
    }
};

struct Reference {
    std::map<std::string, std::string> keys;
    int n_vocab = 0;
    int k = 0;
    size_t rec_bytes = 0;
    std::vector<Sequence> seqs;
};

struct Score {
    double kld = 0.0;
    double nll = 0.0;
    bool same_top = false;
    bool generated = false;
    int64_t pos = 0;
};

bool all_finite(const float* l, int n) {
    for (int j = 0; j < n; ++j) {
        if (!std::isfinite(l[j]))
            return false;
    }
    return true;
}

bool write_file(const std::string& path, const std::string& data) {
    std::error_code ec;
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty())
        std::filesystem::create_directories(parent, ec);
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary);
        f << data;
        f.close();
        if (!f) {
            std::fprintf(stderr, "error: cannot write %s\n", tmp.c_str());
            return false;
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::fprintf(stderr, "error: cannot rename %s -> %s\n", tmp.c_str(), path.c_str());
        return false;
    }
    return true;
}

bool read_reference(const std::string& prefix, Reference& ref) {
    std::ifstream h(prefix + ".txt");
    std::string line;
    if (!h || !std::getline(h, line) || line != "automoe-kld 1") {
        std::fprintf(stderr, "error: %s.txt is not an automoe-kld 1 header\n", prefix.c_str());
        return false;
    }
    std::vector<int64_t> lengths;
    std::map<std::string, Media> media;
    while (std::getline(h, line)) {
        const size_t sp = line.find(' ');
        const std::string key = line.substr(0, sp);
        const std::string value = sp == std::string::npos ? "" : line.substr(sp + 1);
        if (key == "seq") {
            std::istringstream ss(value);
            Sequence s;
            int64_t n = 0;
            ss >> s.label >> n >> s.first >> s.gen >> s.offset;
            lengths.push_back(n);
            ref.seqs.push_back(std::move(s));
        } else if (key == "media") {
            std::istringstream ss(value);
            Media md;
            std::string label;
            ss >> label >> md.image_start >> md.n_image >> md.nx >> md.ny >> md.sha256;
            std::getline(ss, md.path);
            if (!md.path.empty() && md.path.front() == ' ')
                md.path.erase(md.path.begin());
            media[label] = std::move(md);
        } else if (key != "env") {
            ref.keys[key] = value;
        }
    }
    ref.n_vocab = std::stoi(ref.keys["n_vocab"]);
    ref.k = std::stoi(ref.keys["k"]);
    ref.rec_bytes = std::stoull(ref.keys["record_bytes"]);
    if (ref.rec_bytes != 8 + 8 * size_t(ref.k) || ref.seqs.size() != std::stoull(ref.keys["n_seq"])) {
        std::fprintf(stderr, "error: %s.txt: inconsistent header\n", prefix.c_str());
        return false;
    }
    std::ifstream bin(prefix + ".bin", std::ios::binary);
    for (size_t i = 0; i < ref.seqs.size(); ++i) {
        Sequence& s = ref.seqs[i];
        s.tokens.resize(size_t(lengths[i]));
        bin.seekg(std::streamoff(s.offset));
        if (!bin.read(reinterpret_cast<char*>(s.tokens.data()), std::streamsize(4 * lengths[i]))) {
            std::fprintf(stderr, "error: %s.bin: cannot read tokens of %s\n", prefix.c_str(), s.label.c_str());
            return false;
        }
        if (auto it = media.find(s.label); it != media.end()) {
            s.media = it->second;
            s.positions.resize(size_t(4 * lengths[i]));
            if (!bin.read(reinterpret_cast<char*>(s.positions.data()), std::streamsize(4 * s.positions.size()))) {
                std::fprintf(stderr, "error: %s.bin: cannot read positions of %s\n", prefix.c_str(), s.label.c_str());
                return false;
            }
        }
    }
    return true;
}

double percentile(const std::vector<double>& sorted, double f) {
    const double p = f * double(sorted.size() - 1);
    const size_t i = size_t(p);
    const double w = p - double(i);
    return (1.0 - w) * sorted[i] + w * sorted[std::min(i + 1, sorted.size() - 1)];
}

nlohmann::ordered_json compute_stats(const std::vector<const Score*>& v) {
    nlohmann::ordered_json j;
    const size_t n = v.size();
    j["n"] = n;
    if (n == 0)
        return j;
    std::vector<double> kld;
    kld.reserve(n);
    double sum = 0.0, sum2 = 0.0, nll = 0.0;
    size_t same = 0, n_nll = 0;
    for (const Score* s : v) {
        kld.push_back(s->kld);
        sum += s->kld;
        sum2 += s->kld * s->kld;
        same += s->same_top ? 1u : 0u;
        if (!s->generated) {
            nll += s->nll;
            ++n_nll;
        }
    }
    std::sort(kld.begin(), kld.end());
    const double mean = sum / double(n);
    const double var = n > 1 ? std::max(0.0, (sum2 - double(n) * mean * mean) / double(n - 1)) : 0.0;
    j["kld_mean"] = mean;
    j["kld_stderr"] = std::sqrt(var / double(n));
    j["kld_median"] = percentile(kld, 0.5);
    j["kld_p90"] = percentile(kld, 0.9);
    j["kld_p99"] = percentile(kld, 0.99);
    j["kld_p999"] = percentile(kld, 0.999);
    j["kld_max"] = kld.back();
    j["same_top"] = double(same) / double(n);
    if (n_nll > 0) {
        j["ppl"] = std::exp(nll / double(n_nll));
        j["ppl_n"] = n_nll;
    }
    return j;
}

std::string join_args(int argc, char** argv) {
    std::string s;
    for (int i = 0; i < argc; ++i)
        s += (i ? " " : "") + std::string(argv[i]);
    return s;
}

std::vector<std::byte> read_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return {};
    std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<std::byte> out(data.size());
    std::memcpy(out.data(), data.data(), data.size());
    return out;
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty())
            out.push_back(item);
    }
    return out;
}

// One sequence per line: `label first gen id ...`, the corpus format used by tools/kld.
bool read_ids_corpus(const std::string& path, std::vector<Sequence>& seqs) {
    std::ifstream in(path);
    if (!in) {
        std::fprintf(stderr, "error: cannot open %s\n", path.c_str());
        return false;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty())
            continue;
        std::istringstream ss(line);
        Sequence s;
        ss >> s.label >> s.first >> s.gen;
        for (int32_t t = 0; ss >> t;)
            s.tokens.push_back(t);
        if (!ss.eof() || s.tokens.size() < 2 || s.first < 0 || s.gen < 0 || s.gen > int64_t(s.tokens.size()) ||
            s.first > int64_t(s.tokens.size()) - 2) {
            std::fprintf(stderr, "error: %s: bad line for sequence %s\n", path.c_str(), s.label.c_str());
            return false;
        }
        seqs.push_back(std::move(s));
    }
    if (seqs.empty()) {
        std::fprintf(stderr, "error: %s: no sequences\n", path.c_str());
        return false;
    }
    return true;
}

void parallel_for_tid(int n_threads, int64_t n, const std::function<void(int, int64_t)>& fn) {
    if (n <= 0)
        return;
    const int nt = int(std::min<int64_t>(std::max(1, n_threads), n));
    if (nt == 1) {
        for (int64_t i = 0; i < n; ++i)
            fn(0, i);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(size_t(nt - 1));
    for (int t = 1; t < nt; ++t) {
        workers.emplace_back([&, t] {
            for (int64_t i = t; i < n; i += nt)
                fn(t, i);
        });
    }
    for (int64_t i = 0; i < n; i += nt)
        fn(0, i);
    for (std::thread& w : workers)
        w.join();
}

struct PartJob {
    std::string ref_prefix;
    std::string out_path;
    Reference ref;
};

// Per-sequence logical page tables over a fixed KvPool per table. The full table grows to the context; windowed
// tables recycle pages behind their window after each committed chunk (the engine's B1 rule), so a long Gemma KLD
// sequence fits without mapping every cell of every table.
struct KldPages {
    const am::KvLayout* layout = nullptr;
    int page_tokens = 0;
    int chunk_tokens = 1;
    std::vector<am::KvPool>* pools = nullptr;
    std::vector<std::vector<int32_t>> logical;
    std::vector<int> freed;

    static int pages_for(int64_t cells, int p) { return int((std::max<int64_t>(cells, 0) + p - 1) / p); }

    void init(const am::KvLayout& l, int p, int chunk, std::vector<am::KvPool>& kv) {
        layout = &l;
        page_tokens = p;
        chunk_tokens = chunk;
        pools = &kv;
        logical.assign(l.size(), {});
        freed.assign(l.size(), 0);
    }
    void release_all() {
        for (size_t t = 0; t < logical.size(); ++t)
            for (int32_t id : logical[t])
                if (id >= 0)
                    pools->at(t).release(id);
        logical.assign(logical.size(), {});
        freed.assign(freed.size(), 0);
    }
    bool grow(int64_t cells) {
        for (size_t t = 0; t < logical.size(); ++t) {
            const int need = pages_for(cells, page_tokens);
            while (int(logical[t].size()) < need) {
                const int id = pools->at(t).allocate();
                if (id < 0)
                    return false;
                logical[t].push_back(id);
            }
        }
        return true;
    }
    void reclaim(int64_t cells) {
        for (size_t t = 0; t < logical.size(); ++t) {
            if ((*layout)[t].window <= 0)
                continue;
            const int first = int(std::max<int64_t>(0, cells - (*layout)[t].window + 1) / page_tokens);
            const size_t stop = std::min(size_t(first), logical[t].size());
            for (size_t i = size_t(freed[t]); i < stop; ++i) {
                if (logical[t][i] >= 0) {
                    pools->at(t).release(logical[t][i]);
                    logical[t][i] = -1;
                }
            }
            freed[t] = std::max(freed[t], int(stop));
        }
    }
    std::vector<std::span<const int32_t>> tables() const {
        std::vector<std::span<const int32_t>> out(logical.size());
        for (size_t t = 0; t < logical.size(); ++t)
            out[t] = logical[t];
        return out;
    }
};

} // namespace

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string model_path;
    std::string ple_path;
    std::string mmproj_path;
    std::string ref_prefix;
    std::string out_path;
    std::string data_dir;
    std::string out_dir;
    std::string corpus_path;
    std::string parts_csv = "wiki,code,text,chat,long";
    int chunk_size = 4096;
    int record_k = 2048;
    int device = 0;
    size_t cache_mib = 0;
    am::KvType kv_type = am::KvType::F16;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s requires a value\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "--model") {
            model_path = need("--model");
        } else if (a == "--ple") {
            ple_path = need("--ple");
        } else if (a == "--mmproj") {
            mmproj_path = need("--mmproj");
        } else if (a == "--ref") {
            ref_prefix = need("--ref");
        } else if (a == "--out") {
            out_path = need("--out");
        } else if (a == "--data-dir") {
            data_dir = need("--data-dir");
        } else if (a == "--out-dir") {
            out_dir = need("--out-dir");
        } else if (a == "--parts") {
            parts_csv = need("--parts");
        } else if (a == "--corpus") {
            corpus_path = need("--corpus");
        } else if (a == "--k") {
            record_k = std::stoi(need("--k"));
        } else if (a == "--chunk") {
            chunk_size = std::stoi(need("--chunk"));
        } else if (a == "--device") {
            device = std::stoi(need("--device"));
        } else if (a == "--cache-mib") {
            cache_mib = std::stoull(need("--cache-mib"));
        } else if (a == "--kv-cache-type") {
            const std::string t = need("--kv-cache-type");
            if (t == "f16") {
                kv_type = am::KvType::F16;
            } else if (t == "q8_0") {
                kv_type = am::KvType::Q8_0;
            } else {
                std::fprintf(stderr, "error: --kv-cache-type %s: expected f16 or q8_0\n", t.c_str());
                return 1;
            }
        } else {
            std::fprintf(stderr, "error: unknown flag %s\n", a.c_str());
            return 1;
        }
    }

    if (model_path.empty() || chunk_size <= 0) {
        std::fprintf(stderr,
                     "usage: %s --model <gguf> [--ple <engram.gguf>] [--mmproj <mmproj.gguf>] --ref <prefix> --out "
                     "<file.json> [--chunk N]\n"
                     "       %s --model <gguf> [--ple <engram.gguf>] [--mmproj <mmproj.gguf>] --data-dir <kld_dir> "
                     "--out-dir <dir> [--parts p1,p2,...] [--chunk N] [--cache-mib N]\n"
                     "       %s --model <gguf> [--ple <engram.gguf>] --corpus <file.ids> --out <prefix> [--k N] "
                     "[--chunk N] [--cache-mib N]\n"
                     "       all score/record modes accept [--kv-cache-type f16|q8_0] [--device D]\n",
                     argv[0], argv[0], argv[0]);
        return 1;
    }

    const bool record_mode = !corpus_path.empty();
    std::vector<PartJob> jobs;
    std::vector<Sequence> record_seqs;
    if (record_mode) {
        if (out_path.empty() || record_k < 1) {
            std::fprintf(stderr, "error: --corpus needs --out PREFIX and --k in [1, n_vocab]\n");
            return 1;
        }
        if (!read_ids_corpus(corpus_path, record_seqs))
            return 1;
    } else if (!ref_prefix.empty() && !out_path.empty()) {
        jobs.push_back({ref_prefix, out_path, {}});
    } else if (!data_dir.empty() && !out_dir.empty()) {
        for (const std::string& p : split_csv(parts_csv)) {
            jobs.push_back({data_dir + "/ref/" + p, out_dir + "/" + p + ".json", {}});
        }
    } else {
        std::fprintf(stderr, "error: specify either (--ref and --out), (--data-dir and --out-dir) or (--corpus and "
                             "--out)\n");
        return 1;
    }

    int64_t max_seq_len = 0;
    if (record_mode) {
        for (const Sequence& s : record_seqs)
            max_seq_len = std::max<int64_t>(max_seq_len, int64_t(s.tokens.size()));
    } else {
        for (PartJob& job : jobs) {
            if (!read_reference(job.ref_prefix, job.ref))
                return 1;
            for (const Sequence& s : job.ref.seqs)
                max_seq_len = std::max<int64_t>(max_seq_len, int64_t(s.tokens.size()));
        }
    }

    std::vector<std::string> model_paths{model_path};
    if (!ple_path.empty())
        model_paths.push_back(ple_path);
    if (!mmproj_path.empty())
        model_paths.push_back(mmproj_path);

    am::gpu::set_device(device);
    if (auto st = am::kernels::init(); !st) {
        std::fprintf(stderr, "error: kernels::init: %s\n", st.error().message.c_str());
        return 1;
    }

    auto model_r = am::GgufModel::open(model_paths);
    if (!model_r) {
        std::fprintf(stderr, "error: GgufModel::open: %s\n", model_r.error().message.c_str());
        return 1;
    }
    const am::GgufModel& gguf = model_r.value();

    constexpr int kPageTokens = 64;
    const std::string arch(gguf.arch());
    std::unique_ptr<am::Model> model;
    if (arch == "qwen4exp") {
        auto q_r = am::Qwen4::load(gguf, device, 0, 1, false, kPageTokens, kv_type);
        if (!q_r) {
            std::fprintf(stderr, "error: Qwen4::load: %s\n", q_r.error().message.c_str());
            return 1;
        }
        model = std::make_unique<am::Qwen4>(std::move(q_r).value());
    } else if (arch == "gemma4") {
        auto g_r = am::Gemma4::load(gguf, device, kPageTokens, kv_type);
        if (!g_r) {
            std::fprintf(stderr, "error: Gemma4::load: %s\n", g_r.error().message.c_str());
            return 1;
        }
        model = std::make_unique<am::Gemma4>(std::move(g_r).value());
    } else if (arch == "nemochonk") {
        auto n_r = am::Nemochonk::load(gguf, device, 0, 1, false, kPageTokens, kv_type);
        if (!n_r) {
            std::fprintf(stderr, "error: Nemochonk::load: %s\n", n_r.error().message.c_str());
            return 1;
        }
        model = std::make_unique<am::Nemochonk>(std::move(n_r).value());
    } else {
        std::fprintf(stderr, "error: unsupported architecture '%s'\n", arch.c_str());
        return 1;
    }
    const am::ModelSpec& sp = model->spec();
    const int n_vocab = sp.n_vocab;
    const int n_embd = sp.n_embd;

    if (record_mode) {
        if (record_k > n_vocab) {
            std::fprintf(stderr, "error: --k %d exceeds model n_vocab %d\n", record_k, n_vocab);
            return 1;
        }
        for (const Sequence& s : record_seqs) {
            for (int32_t t : s.tokens) {
                if (t < 0 || t >= n_vocab) {
                    std::fprintf(stderr, "error: %s: token %d is outside the vocabulary\n", s.label.c_str(), t);
                    return 1;
                }
            }
        }
    } else {
        for (const PartJob& job : jobs) {
            if (job.ref.n_vocab != n_vocab) {
                std::fprintf(stderr, "error: ref n_vocab (%d) != model n_vocab (%d)\n", job.ref.n_vocab, n_vocab);
                return 1;
            }
            for (const Sequence& s : job.ref.seqs) {
                if (s.media && model->vision() == nullptr) {
                    std::fprintf(stderr, "error: %s is a vision reference but no mmproj is loaded\n", s.label.c_str());
                    return 1;
                }
            }
        }
    }

    const am::CpuInfo cpu = am::detect_cpu();
    auto store_r = am::ExpertStore::load(sp.moe_layers, cpu, am::test::default_ram_budget());
    if (!store_r) {
        std::fprintf(stderr, "error: ExpertStore::load: %s\n", store_r.error().message.c_str());
        return 1;
    }
    am::ExpertStore store = std::move(store_r).value();

    const int n_pages = std::max(1, int((max_seq_len + kPageTokens - 1) / kPageTokens));
    std::vector<am::KvPool> kv;
    for (size_t t = 0; t < sp.kv.size(); ++t) {
        const int full_pages = std::max(1, n_pages);
        int capacity = full_pages;
        if (sp.kv[t].window > 0) {
            const int64_t chunk =
                std::max<int64_t>(1, std::min<int64_t>(chunk_size, std::max<int64_t>(max_seq_len, 1)));
            const int64_t peak = (sp.kv[t].window - 1 + chunk + kPageTokens - 1) / kPageTokens + 3;
            capacity = int(std::min<int64_t>(full_pages, std::max<int64_t>(peak, 1)));
        }
        auto kv_r = am::KvPool::create(device, sp.kv[t], capacity);
        if (!kv_r) {
            std::fprintf(stderr, "error: KvPool::create table %zu: %s\n", t, kv_r.error().message.c_str());
            return 1;
        }
        kv.push_back(std::move(kv_r).value());
    }

    std::optional<am::StateSlots> states;
    int slot = -1;
    if (!sp.state.empty()) {
        auto states_r = am::StateSlots::create(device, sp.state, 1);
        if (!states_r) {
            std::fprintf(stderr, "error: StateSlots::create: %s\n", states_r.error().message.c_str());
            return 1;
        }
        states.emplace(std::move(states_r).value());
        slot = states->allocate();
    }
    if (auto st = model->reserve({.max_tokens = chunk_size,
                                  .max_seqs = 1,
                                  .max_context = int64_t(n_pages) * kPageTokens,
                                  .max_logit_rows = chunk_size,
                                  .page_tokens = kPageTokens});
        !st) {
        std::fprintf(stderr, "error: model reserve: %s\n", st.error().message.c_str());
        return 1;
    }

    auto stream_r = am::gpu::Stream::create(device);
    if (!stream_r) {
        std::fprintf(stderr, "error: Stream::create: %s\n", stream_r.error().message.c_str());
        return 1;
    }
    const am::gpu::Stream& stream = stream_r.value();

    // --cache-mib N caps the cache explicitly; otherwise use all VRAM left after the dense arena, KV/state pools,
    // step workspace and this stream (keeping a fixed headroom for driver allocations). This raises the expert
    // cache well above the floor on a 20 GB card without guessing the model's fixed footprint.
    size_t cache_bytes = 0;
    if (cache_mib > 0) {
        cache_bytes = cache_mib << 20;
    } else {
        const size_t floor = am::MoeExecutor::cache_floor_bytes(store);
        constexpr size_t kHeadroom = size_t(512) << 20;
        const size_t free_now = am::gpu::vram_free(device);
        const size_t upper = std::min(store.bytes(), free_now > kHeadroom ? free_now - kHeadroom : size_t(0));
        size_t scratch = am::MoeExecutor::scratch_bytes_for(store, chunk_size, upper);
        if (scratch == SIZE_MAX)
            scratch = am::MoeExecutor::scratch_bytes_for(store, chunk_size, floor);
        if (scratch == SIZE_MAX)
            scratch = 0;
        if (free_now > scratch + kHeadroom + floor)
            cache_bytes = std::min(store.bytes(), free_now - scratch - kHeadroom);
        else
            cache_bytes = floor;
        cache_bytes = std::max(cache_bytes, floor);
    }
    auto moe_r = am::MoeExecutor::create(store, device, chunk_size, cache_bytes);
    if (!moe_r) {
        std::fprintf(stderr, "error: MoeExecutor::create: %s\n", moe_r.error().message.c_str());
        return 1;
    }
    am::MoeExecutor moe = std::move(moe_r).value();

    const am::ModelRuntime rt{
        .moe = &moe,
        .kv = std::span(kv),
        .states = states ? &*states : nullptr,
    };
    KldPages pages;
    pages.init(sp.kv, kPageTokens, chunk_size, kv);

    const int n_threads = std::max(1, cpu.logical_cpus);
    std::vector<std::vector<uint8_t>> mark(size_t(n_threads), std::vector<uint8_t>(size_t(n_vocab), 0));
    std::vector<float> host_logits(size_t(chunk_size) * size_t(n_vocab));
    const std::string cmd = join_args(argc, argv);

    if (record_mode) {
        const size_t rec_bytes = 8 + 8 * size_t(record_k);
        std::string part = corpus_path.substr(corpus_path.find_last_of('/') + 1);
        if (const size_t dot = part.find_last_of('.'); dot != std::string::npos)
            part.resize(dot);
        std::error_code ec;
        const auto parent = std::filesystem::path(out_path).parent_path();
        if (!parent.empty())
            std::filesystem::create_directories(parent, ec);
        const std::string bin_tmp = out_path + ".bin.tmp";
        std::FILE* bin = std::fopen(bin_tmp.c_str(), "wb");
        if (!bin) {
            std::fprintf(stderr, "error: cannot open %s\n", bin_tmp.c_str());
            return 1;
        }
        std::vector<std::vector<int32_t>> idx{size_t(n_threads)};
        std::vector<uint8_t> recs;
        uint64_t offset = 0;
        std::atomic<bool> bad_logits = false;
        const auto t_record_start = std::chrono::steady_clock::now();
        for (Sequence& s : record_seqs) {
            const auto t_seq_start = std::chrono::steady_clock::now();
            s.offset = offset;
            const int64_t n = int64_t(s.tokens.size());
            if (std::fwrite(s.tokens.data(), sizeof(int32_t), s.tokens.size(), bin) != s.tokens.size()) {
                std::fprintf(stderr, "error: cannot write tokens of %s\n", s.label.c_str());
                std::fclose(bin);
                return 1;
            }
            offset += 4 * uint64_t(n);
            pages.release_all();
            if (states)
                states->reset(slot, stream);
            const am::SequenceView view = am::test::text_view(s.tokens);
            int64_t scored = 0;
            for (int64_t b = 0; b < n; b += chunk_size) {
                const int64_t m = std::min<int64_t>(chunk_size, n - b);
                if (!pages.grow(b + m)) {
                    std::fprintf(stderr, "error: KLD page table exhausted on %s pos %lld\n", s.label.c_str(),
                                 static_cast<long long>(b));
                    std::fclose(bin);
                    return 1;
                }
                const std::vector<std::span<const int32_t>> step_tables = pages.tables();
                const am::KvPageTables step_pages(step_tables);
                am::StepPlan plan;
                plan.tokens = std::span(s.tokens).subspan(size_t(b), size_t(m));
                plan.seqs = {{
                    .state_slot = slot,
                    .first_token = 0,
                    .n_tokens = int(m),
                    .start_pos = b,
                    .start_tok = b,
                    .kv_pages = step_pages,
                    .seq = &view,
                }};
                plan.all_logits = b + m > s.first;
                auto d_logits_r = model->forward(plan, rt, stream.get());
                if (!d_logits_r) {
                    std::fprintf(stderr, "error: forward failed on %s pos %lld: %s\n", s.label.c_str(),
                                 static_cast<long long>(b), d_logits_r.error().message.c_str());
                    std::fclose(bin);
                    return 1;
                }
                const int64_t p_begin = std::max(b, s.first);
                const int64_t p_end = std::min(b + m, n - 1);
                if (p_begin >= p_end) {
                    stream.sync();
                    pages.reclaim(b + m);
                    continue;
                }
                const int64_t n_score = p_end - p_begin;
                const float* d_src = d_logits_r.value() + (p_begin - b) * int64_t(n_vocab);
                am::gpu::copy_async(host_logits.data(), d_src, size_t(n_score) * size_t(n_vocab) * sizeof(float),
                                    stream);
                stream.sync();
                pages.reclaim(b + m);
                recs.assign(size_t(n_score) * rec_bytes, 0);
                parallel_for_tid(n_threads, n_score, [&](int tid, int64_t i) {
                    const float* l = host_logits.data() + i * int64_t(n_vocab);
                    if (!all_finite(l, n_vocab)) {
                        bad_logits = true;
                        return;
                    }
                    const int64_t pos = p_begin + i;
                    float mx = l[0];
                    for (int j = 1; j < n_vocab; ++j)
                        mx = std::max(mx, l[j]);
                    double sum = 0.0;
                    for (int j = 0; j < n_vocab; ++j)
                        sum += std::exp(double(l[j] - mx));
                    std::vector<int32_t>& ix = idx[size_t(tid)];
                    ix.resize(size_t(n_vocab));
                    std::iota(ix.begin(), ix.end(), 0);
                    const auto before = [l](int32_t a, int32_t b2) {
                        return l[a] > l[b2] || (l[a] == l[b2] && a < b2);
                    };
                    if (record_k < n_vocab)
                        std::nth_element(ix.begin(), ix.begin() + record_k, ix.end(), before);
                    std::sort(ix.begin(), ix.begin() + record_k, before);
                    double rest = 0.0;
                    for (int j = record_k; j < n_vocab; ++j)
                        rest += std::exp(double(l[ix[size_t(j)]] - mx));
                    const double lse = double(mx) + std::log(sum);
                    const int32_t next = s.tokens[size_t(pos + 1)];
                    uint8_t* r = recs.data() + size_t(i) * rec_bytes;
                    std::memcpy(r, &next, 4);
                    std::memcpy(r + 4, ix.data(), 4 * size_t(record_k));
                    auto* lp = reinterpret_cast<float*>(r + 4 + 4 * size_t(record_k));
                    for (int j = 0; j < record_k; ++j)
                        lp[j] = float(double(l[ix[size_t(j)]]) - lse);
                    lp[record_k] = rest > 0 ? float(std::log(rest / sum)) : -std::numeric_limits<float>::infinity();
                });
                if (bad_logits) {
                    std::fprintf(stderr, "error: %s: non-finite logits at pos %lld\n", s.label.c_str(),
                                 static_cast<long long>(b));
                    std::fclose(bin);
                    return 1;
                }
                if (std::fwrite(recs.data(), 1, recs.size(), bin) != recs.size()) {
                    std::fprintf(stderr, "error: cannot write records of %s\n", s.label.c_str());
                    std::fclose(bin);
                    return 1;
                }
                offset += uint64_t(recs.size());
                scored += n_score;
            }
            pages.release_all();
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_seq_start).count();
            std::printf("[record] %s: %lld tok in %.1f s (%.0f tok/s), %lld records\n", s.label.c_str(),
                        static_cast<long long>(n), sec, double(n) / sec, static_cast<long long>(scored));
            std::fflush(stdout);
        }
        if (std::fclose(bin) != 0) {
            std::fprintf(stderr, "error: cannot close %s\n", bin_tmp.c_str());
            return 1;
        }
        if (std::rename(bin_tmp.c_str(), (out_path + ".bin").c_str()) != 0) {
            std::fprintf(stderr, "error: cannot rename %s\n", bin_tmp.c_str());
            return 1;
        }
        std::ostringstream h;
        h << "automoe-kld 1\n"
          << "part " << part << "\n"
          << "n_vocab " << n_vocab << "\n"
          << "k " << record_k << "\n"
          << "record_bytes " << rec_bytes << "\n"
          << "n_seq " << record_seqs.size() << "\n"
          << "model " << model_path << "\n"
          << "command " << cmd << "\n"
          << "engine automoe\n"
          << "kv_cache_type " << am::kv_type_name(kv_type) << "\n";
        for (const Sequence& s : record_seqs)
            h << "seq " << s.label << " " << s.tokens.size() << " " << s.first << " " << s.gen << " " << s.offset
              << "\n";
        if (!write_file(out_path + ".txt", h.str()))
            return 1;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_record_start).count();
        std::printf("recorded %s (%s KV) in %.1f s\n", out_path.c_str(), am::kv_type_name(kv_type), sec);
        return 0;
    }

    double pooled_kld_sum = 0.0;
    int64_t pooled_positions = 0;

    for (const PartJob& job : jobs) {
        const Reference& ref = job.ref;
        const std::string part = ref.keys.count("part") ? ref.keys.at("part") : "unknown";
        const int kf = ref.k;

        std::ifstream bin(job.ref_prefix + ".bin", std::ios::binary);
        if (!bin) {
            std::fprintf(stderr, "error: cannot open %s.bin\n", job.ref_prefix.c_str());
            return 1;
        }

        std::vector<std::vector<Score>> scores(ref.seqs.size());
        std::vector<uint8_t> recs;
        std::atomic<bool> bad = false;
        std::atomic<bool> bad_logits = false;

        int64_t total_tokens = 0;
        for (const Sequence& s : ref.seqs)
            total_tokens += int64_t(s.tokens.size());
        int64_t done_tokens = 0;
        const auto t_part_start = std::chrono::steady_clock::now();

        for (size_t si = 0; si < ref.seqs.size(); ++si) {
            const Sequence& s = ref.seqs[si];
            const auto t_seq_start = std::chrono::steady_clock::now();

            recs.resize(size_t(s.n_records()) * ref.rec_bytes);
            bin.seekg(std::streamoff(s.records_offset()));
            if (!bin.read(reinterpret_cast<char*>(recs.data()), std::streamsize(recs.size()))) {
                std::fprintf(stderr, "error: %s.bin: cannot read records of %s\n", job.ref_prefix.c_str(),
                             s.label.c_str());
                return 1;
            }

            std::vector<Score>& sc = scores[si];
            sc.resize(size_t(s.n_records()));

            pages.release_all();
            if (states)
                states->reset(slot, stream);
            const int64_t n = int64_t(s.tokens.size());
            // The history, with the position table for vision: the model derives the PLE predecessors and each
            // token's indexer block-first position from it, as the engine's steps do.
            std::vector<std::array<int32_t, 4>> table;
            if (s.media)
                for (int64_t i = 0; i < n; ++i)
                    table.push_back({s.positions[size_t(4 * i)], s.positions[size_t(4 * i + 1)],
                                     s.positions[size_t(4 * i + 2)], s.positions[size_t(4 * i + 3)]});
            const am::SequenceView view{.tokens = s.tokens, .prompt_positions = table, .n_prompt = n, .gen_pos0 = n};

            // Vision: preprocess and encode once, then splice the rows into the prefill chunks by prompt cell.
            std::optional<am::gpu::DeviceBuffer> image_buf;
            std::optional<am::ImageSlice> image_slice;
            std::vector<int32_t> image_cells;
            if (s.media) {
                const Media& md = *s.media;
                const std::vector<std::byte> bytes = read_bytes(md.path);
                if (bytes.empty()) {
                    std::fprintf(stderr, "error: cannot read the image %s\n", md.path.c_str());
                    return 1;
                }
                auto img_r = am::vision::load(bytes);
                if (!img_r) {
                    std::fprintf(stderr, "error: %s: %s\n", md.path.c_str(), img_r.error().message.c_str());
                    return 1;
                }
                const am::VisionEncoder* encoder = model->vision();
                if (encoder == nullptr) {
                    std::fprintf(stderr, "error: %s is a vision reference but no mmproj is loaded\n", s.label.c_str());
                    return 1;
                }
                auto pre_r = am::vision::preprocess(img_r.value(), encoder->preprocess_config());
                if (!pre_r) {
                    std::fprintf(stderr, "error: %s: %s\n", md.path.c_str(), pre_r.error().message.c_str());
                    return 1;
                }
                const am::vision::Preprocessed& pre = pre_r.value();
                if (pre.grid.nx != md.nx || pre.grid.ny != md.ny ||
                    (md.nx > 0 && md.ny > 0 ? pre.image_tokens() != md.nx * md.ny : pre.image_tokens() != md.n_image)) {
                    std::fprintf(stderr, "error: %s: preprocessed %dx%d (%d tokens), the reference has %dx%d\n",
                                 md.path.c_str(), pre.grid.nx, pre.grid.ny, pre.image_tokens(), md.nx, md.ny);
                    return 1;
                }
                auto buf_r =
                    am::gpu::DeviceBuffer::create(device, size_t(pre.image_tokens()) * size_t(n_embd) * sizeof(float));
                if (!buf_r) {
                    std::fprintf(stderr, "error: image buffer: %s\n", buf_r.error().message.c_str());
                    return 1;
                }
                image_buf.emplace(std::move(buf_r).value());
                auto emb_r = model->encode_image_copy(pre, static_cast<float*>(image_buf->data()), stream.get());
                if (!emb_r) {
                    std::fprintf(stderr, "error: encode_image_copy: %s\n", emb_r.error().message.c_str());
                    return 1;
                }
                // RowsBreakEnd keeps [IMG_BREAK]/[IMG_END] cells between the image cells; only the nx*ny image
                // cells receive tower rows.
                const bool rows_break = encoder->prompt_spec().layout == am::vision::PromptLayout::RowsBreakEnd;
                image_cells.reserve(size_t(pre.image_tokens()));
                for (int row = 0; row < pre.grid.ny; ++row)
                    for (int col = 0; col < pre.grid.nx; ++col)
                        image_cells.push_back(int32_t(md.image_start) +
                                              (rows_break ? row * (pre.grid.nx + 1) + col : row * pre.grid.nx + col));
                for (int32_t cell : image_cells)
                    if (cell < 0 || size_t(cell) >= s.tokens.size()) {
                        std::fprintf(stderr, "error: %s: image cell %d is outside the reference tokens\n",
                                     md.path.c_str(), cell);
                        return 1;
                    }
                image_slice = am::ImageSlice{.cells = image_cells,
                                             .embeddings = {static_cast<const float*>(image_buf->data()), nullptr}};
            }

            for (int64_t b = 0; b < n; b += chunk_size) {
                const int64_t m = std::min<int64_t>(chunk_size, n - b);
                if (!pages.grow(b + m)) {
                    std::fprintf(stderr, "error: KLD page table exhausted on %s pos %lld\n", s.label.c_str(),
                                 static_cast<long long>(b));
                    return 1;
                }
                const std::vector<std::span<const int32_t>> step_tables = pages.tables();
                const am::KvPageTables step_pages(step_tables);

                const std::span<const int32_t> positions =
                    s.media ? std::span<const int32_t>(s.positions).subspan(size_t(4 * b), size_t(4 * m))
                            : std::span<const int32_t>{};
                const std::span<const am::ImageSlice> images =
                    image_slice ? std::span<const am::ImageSlice>(&*image_slice, 1) : std::span<const am::ImageSlice>{};
                am::StepPlan plan;
                plan.tokens = std::span(s.tokens).subspan(size_t(b), size_t(m));
                plan.seqs = {{
                    .state_slot = slot,
                    .first_token = 0,
                    .n_tokens = int(m),
                    .start_pos = s.media ? int64_t(s.positions[size_t(4 * b)]) : b,
                    .start_tok = b,
                    .positions = positions,
                    .kv_pages = step_pages,
                    .seq = &view,
                    .images = images,
                }};
                plan.all_logits = b + m > s.first;

                auto d_logits_r = model->forward(plan, rt, stream.get());
                if (!d_logits_r) {
                    std::fprintf(stderr, "error: forward failed on %s pos %lld: %s\n", s.label.c_str(),
                                 static_cast<long long>(b), d_logits_r.error().message.c_str());
                    return 1;
                }

                const int64_t p_begin = std::max(b, s.first);
                const int64_t p_end = std::min(b + m, n - 1);
                if (p_begin >= p_end) {
                    stream.sync();
                    pages.reclaim(b + m);
                    continue;
                }

                const int64_t n_score = p_end - p_begin;
                const float* d_src = d_logits_r.value() + (p_begin - b) * int64_t(n_vocab);
                am::gpu::copy_async(host_logits.data(), d_src, size_t(n_score) * size_t(n_vocab) * sizeof(float),
                                    stream);
                stream.sync();
                pages.reclaim(b + m);

                parallel_for_tid(n_threads, n_score, [&](int tid, int64_t i) {
                    const float* l = host_logits.data() + i * int64_t(n_vocab);
                    const int64_t pos = p_begin + i;
                    const uint8_t* r = recs.data() + size_t(pos - s.first) * ref.rec_bytes;
                    int32_t next = 0;
                    std::memcpy(&next, r, 4);
                    const auto* ids = reinterpret_cast<const int32_t*>(r + 4);
                    const auto* lp = reinterpret_cast<const float*>(r + 4 + 4 * size_t(kf));
                    if (next != s.tokens[size_t(pos + 1)]) {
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
                    std::vector<uint8_t>& mk = mark[size_t(tid)];
                    for (int i2 = 0; i2 < kf; ++i2)
                        mk[size_t(ids[i2])] = 1;
                    double sum = 0.0, q_rest = 0.0;
                    for (int j = 0; j < n_vocab; ++j) {
                        const double e = std::exp(double(l[j] - mx));
                        sum += e;
                        q_rest += mk[size_t(j)] ? 0.0 : e;
                    }
                    const double lse = double(mx) + std::log(sum);
                    q_rest = std::max(q_rest / sum, std::numeric_limits<double>::min());
                    const double p_rest = std::exp(double(lp[kf]));
                    double kld = 0.0;
                    for (int i2 = 0; i2 < kf; ++i2) {
                        mk[size_t(ids[i2])] = 0;
                        const double logp = double(lp[i2]);
                        const double logq = double(l[ids[i2]]) - lse;
                        kld += std::exp(logp) * (logp - logq);
                    }
                    if (p_rest > 0.0)
                        kld += p_rest * (std::log(p_rest) - std::log(q_rest));
                    Score& o = sc[size_t(pos - s.first)];
                    o.kld = kld;
                    o.nll = lse - double(l[next]);
                    o.same_top = (top == ids[0]);
                    o.generated = (pos + 1 >= s.gen);
                    o.pos = pos;
                });

                if (bad || bad_logits) {
                    std::fprintf(stderr, "error: %s: %s\n", s.label.c_str(),
                                 bad ? "record mismatch" : "non-finite logits");
                    return 1;
                }
            }

            pages.release_all();
            done_tokens += n;
            const auto now = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(now - t_seq_start).count();
            const double elapsed = std::chrono::duration<double>(now - t_part_start).count();
            const double eta = elapsed / double(done_tokens) * double(total_tokens - done_tokens);
            std::printf("[%s] %zu/%zu %s: %lld tok in %.1f s (%.0f tok/s); %lld/%lld, ETA %.0f s\n", part.c_str(),
                        si + 1, ref.seqs.size(), s.label.c_str(), static_cast<long long>(n), sec, double(n) / sec,
                        static_cast<long long>(done_tokens), static_cast<long long>(total_tokens), eta);
            std::fflush(stdout);
        }

        nlohmann::ordered_json j;
        j["part"] = part;
        j["reference"] = job.ref_prefix;
        j["reference_model"] = ref.keys.count("model") ? ref.keys.at("model") : "";
        j["k"] = kf;
        j["model"] = model_path;
        if (!mmproj_path.empty())
            j["mmproj"] = mmproj_path;
        j["command"] = cmd;
        j["engine"] = "automoe";
        j["arch"] = sp.arch;
        j["kv_cache_type"] = am::kv_type_name(kv_type);
        j["expert_cache_bytes"] = cache_bytes;

        std::vector<const Score*> all, prompt, gen;
        bool long_seqs = false;
        for (size_t si = 0; si < scores.size(); ++si) {
            for (const Score& s : scores[si]) {
                all.push_back(&s);
                (s.generated ? gen : prompt).push_back(&s);
                pooled_kld_sum += s.kld;
                ++pooled_positions;
            }
            long_seqs = long_seqs || ref.seqs[si].tokens.size() > 4096;
        }
        j["all"] = compute_stats(all);
        if (!gen.empty()) {
            j["prompt"] = compute_stats(prompt);
            j["generated"] = compute_stats(gen);
        }
        if (long_seqs) {
            const int64_t edges[] = {0, 4096, 16384, 32768, 65536, 131072};
            for (size_t b = 0; b + 1 < std::size(edges); ++b) {
                std::vector<const Score*> v;
                for (const Score* s : all) {
                    if (s->pos >= edges[b] && s->pos < edges[b + 1])
                        v.push_back(s);
                }
                j["depth"][std::to_string(edges[b] / 1024) + "k-" + std::to_string(edges[b + 1] / 1024) + "k"] =
                    compute_stats(v);
            }
        }
        for (size_t si = 0; si < scores.size(); ++si) {
            std::vector<const Score*> v;
            v.reserve(scores[si].size());
            for (const Score& s : scores[si])
                v.push_back(&s);
            nlohmann::ordered_json js = compute_stats(v);
            js["label"] = ref.seqs[si].label;
            j["sequences"].push_back(js);
        }
        if (part == "vision") {
            // label = vision.<image>.<kind>; one group per image and per question kind
            std::map<std::string, std::vector<const Score*>> by_image, by_kind;
            for (size_t si = 0; si < scores.size(); ++si) {
                std::vector<std::string> fields;
                const std::string& label = ref.seqs[si].label;
                size_t begin = 0;
                for (;;) {
                    const size_t dot = label.find('.', begin);
                    fields.push_back(label.substr(begin, dot == std::string::npos ? std::string::npos : dot - begin));
                    if (dot == std::string::npos)
                        break;
                    begin = dot + 1;
                }
                if (fields.size() != 3 || fields[0] != "vision") {
                    std::fprintf(stderr, "error: %s: a vision label must be vision.<image>.<kind>\n", label.c_str());
                    return 1;
                }
                for (const Score& s : scores[si]) {
                    by_image[fields[1]].push_back(&s);
                    by_kind[fields[2]].push_back(&s);
                }
            }
            for (const auto& [name, v] : by_image)
                j["groups"]["images"][name] = compute_stats(v);
            for (const auto& [name, v] : by_kind)
                j["groups"]["kinds"][name] = compute_stats(v);
        }

        if (!write_file(job.out_path, j.dump(1) + "\n"))
            return 1;

        const auto& a = j["all"];
        std::printf("SUMMARY %s: n=%zu kld_mean=%.6f +/- %.6f median=%.6f p99=%.6f p999=%.6f max=%.4f same_top=%.4f",
                    part.c_str(), all.size(), a["kld_mean"].get<double>(), a["kld_stderr"].get<double>(),
                    a["kld_median"].get<double>(), a["kld_p99"].get<double>(), a["kld_p999"].get<double>(),
                    a["kld_max"].get<double>(), a["same_top"].get<double>());
        if (a.contains("ppl"))
            std::printf(" ppl=%.4f", a["ppl"].get<double>());
        std::printf("\n");
        std::fflush(stdout);
    }

    if (jobs.size() > 1 && pooled_positions > 0) {
        std::printf("POOLED: n=%lld kld_mean=%.6f\n", static_cast<long long>(pooled_positions),
                    pooled_kld_sum / double(pooled_positions));
    }
    return 0;
}
