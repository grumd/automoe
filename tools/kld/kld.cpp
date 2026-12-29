// Top-K reference records and KLD scores against them. Format: tools/kld/README.md.
// Built against an existing llama.cpp build by tools/kld/CMakeLists.txt, never by the main build.
//
// usage: kld record --corpus FILE.ids --out PREFIX --k K -- <llama.cpp common args>
//        kld record --vision-corpus FILE.json --out PREFIX --k K --mmproj FILE -- <llama.cpp common args>
//        kld generate --vision-corpus FILE.json --mmproj FILE [--max-tokens N] -- <llama.cpp common args>
//        kld score  --ref PREFIX --out FILE.json [--k K] [--mmproj FILE] -- <llama.cpp common args>
//
// record runs the model teacher-forced over every sequence of the corpus and writes PREFIX.bin and PREFIX.txt.
// score runs a candidate over the same tokens and writes per-part and per-sequence statistics; --k scores against
// the first K of the stored entries only (the K validation). A vision corpus is a JSON
// list of image prompts; every sequence carries an image span, its position table and the image hash.
// generate fills the BF16 answers of a vision corpus in place (greedy, up to --max-tokens tokens).

#include "arg.h"
#include "build-info.h"
#include "chat.h"
#include "common.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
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

// One image's span and provenance in a vision sequence. The cells [image_start, image_start+n_image)
// hold image embeddings; the token ids stored for them are the image-pad id, because PLE hashes that id.
struct Media {
    int64_t image_start = 0;
    int32_t n_image = 0;
    int32_t nx = 0; // merged token grid
    int32_t ny = 0;
    std::string sha256;
    std::string path;
};

struct Sequence {
    std::string label;
    std::vector<llama_token> tokens;
    int64_t first = 0;   // first position whose next-token distribution is recorded
    int64_t gen = 0;     // first generated token (tokens.size() if none)
    uint64_t offset = 0; // byte offset of the sequence in PREFIX.bin
    std::optional<Media> media;
    std::vector<int32_t> positions; // 4 per token (t, y, x, z), vision sequences only

    int64_t n_records() const { return std::max<int64_t>(0, (int64_t)tokens.size() - 1 - first); }
    int64_t records_offset() const {
        return (int64_t)offset + 4 * (int64_t)tokens.size() + (media ? 16 * (int64_t)tokens.size() : 0);
    }
};

// Statistics of one candidate position against its reference record.
struct Score {
    double kld = 0;
    double nll = 0; // -log q of the actual next token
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

struct Model {
    common_params params;
    common_init_result_ptr init;
    llama_context* ctx = nullptr;
    mtmd::context_ptr mctx;
    int n_vocab = 0;
};

bool load_model(int argc, char** argv, int first_arg, const std::string& mmproj, Model& m) {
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
    if (!mmproj.empty()) {
        mtmd_context_params mp = mtmd_context_params_default();
        mp.use_gpu = true;
        mp.print_timings = false;
        mp.n_threads = m.params.cpuparams.n_threads;
        mp.flash_attn_type = m.params.flash_attn_type;
        mp.warmup = false;
        m.mctx.reset(mtmd_init_from_file(mmproj.c_str(), m.init->model(), mp));
        if (!m.mctx) {
            LOG_ERR("failed to load the mmproj %s\n", mmproj.c_str());
            return false;
        }
        if (!mtmd_support_vision(m.mctx.get())) {
            LOG_ERR("%s is not a vision projector\n", mmproj.c_str());
            return false;
        }
    }
    return true;
}

std::string file_sha256(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return "";
    }
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string bytes = ss.str();
    return hash_sha256_hex(bytes.data(), bytes.size());
}

// The single image chunk of an image file, as mtmd preprocesses it: the bitmap (kept for mtmd's SHA-256 id), the
// chunks that own the image tokens, and the token grid. Only the image matters here; the marker-only prompt keeps
// the chunk independent of any text.
struct ImageChunk {
    mtmd::bitmap_ptr bitmap;
    mtmd::input_chunks chunks;
    const mtmd_input_chunk* chunk = nullptr; // owned by chunks
    int n_image = 0;
    int nx = 0;
    int ny = 0;
    std::string sha256;
};

bool load_image_chunk(Model& m, const std::string& path, ImageChunk& out) {
    if (!m.mctx) {
        LOG_ERR("%s: no mmproj loaded\n", path.c_str());
        return false;
    }
    mtmd_helper_bitmap_wrapper loaded =
        mtmd_helper_bitmap_init_from_file(m.mctx.get(), path.c_str(), false, mtmd_helper_init_opt_default());
    if (!loaded.bitmap) {
        LOG_ERR("cannot load the image %s\n", path.c_str());
        return false;
    }
    if (loaded.video_ctx) {
        LOG_ERR("%s is a video, not an image\n", path.c_str());
        return false;
    }
    out.bitmap.reset(loaded.bitmap);
    const std::string marker = mtmd_default_marker();
    mtmd_input_text text = {marker.c_str(), marker.size(), /*add_special*/ true, /*parse_special*/ true};
    out.chunks.ptr.reset(mtmd_input_chunks_init());
    const mtmd_bitmap* bitmaps[1] = {out.bitmap.get()};
    if (mtmd_tokenize(m.mctx.get(), out.chunks.ptr.get(), &text, bitmaps, 1) != 0) {
        LOG_ERR("cannot tokenize the image %s\n", path.c_str());
        return false;
    }
    for (size_t i = 0; i < mtmd_input_chunks_size(out.chunks.ptr.get()); ++i) {
        const mtmd_input_chunk* chunk = mtmd_input_chunks_get(out.chunks.ptr.get(), i);
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            continue;
        }
        if (out.chunk != nullptr) {
            LOG_ERR("%s: more than one image chunk\n", path.c_str());
            return false;
        }
        out.chunk = chunk;
        out.n_image = (int)mtmd_input_chunk_get_n_tokens(chunk);
        const mtmd_image_tokens* image = mtmd_input_chunk_get_tokens_image(chunk);
        const mtmd_decoder_pos first = mtmd_image_tokens_get_decoder_pos(image, 0, 0);
        const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(image, 0, (size_t)out.n_image - 1);
        out.nx = (int)(last.x - first.x) + 1;
        out.ny = (int)(last.y - first.y) + 1;
    }
    if (out.chunk == nullptr || out.n_image <= 0 || out.nx <= 0 || out.ny <= 0 || out.nx * out.ny != out.n_image) {
        LOG_ERR("%s: no usable image chunk\n", path.c_str());
        return false;
    }
    out.sha256 = mtmd_bitmap_get_id(out.bitmap.get());
    return true;
}

int32_t token_id_of(Model& m, const char* text) {
    const llama_vocab* vocab = llama_model_get_vocab(m.init->model());
    llama_token id = LLAMA_TOKEN_NULL;
    const int n = llama_tokenize(vocab, text, (int32_t)strlen(text), &id, 1, false, true);
    return n == 1 ? id : LLAMA_TOKEN_NULL;
}

// Builds a vision sequence from the rendered prompt (with one <__media__> marker): the ids and IMROPE 4-tuples of
// mtmd's text,image,text chunks, exactly as llama.cpp feeds them. `prompt_ids` is checked when non-empty.
bool build_vision_sequence(Model& m, const std::string& prompt, const std::string& image_path,
                           const std::vector<int32_t>* prompt_ids, Sequence& seq) {
    ImageChunk image;
    if (!load_image_chunk(m, image_path, image)) {
        return false;
    }
    const int32_t pad = token_id_of(m, "<|image_pad|>");
    if (pad == LLAMA_TOKEN_NULL) {
        LOG_ERR("the tokenizer has no <|image_pad|>\n");
        return false;
    }
    mtmd_input_text text = {prompt.c_str(), prompt.size(), /*add_special*/ true, /*parse_special*/ true};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    const mtmd_bitmap* bitmaps[1] = {image.bitmap.get()};
    if (mtmd_tokenize(m.mctx.get(), chunks.ptr.get(), &text, bitmaps, 1) != 0) {
        LOG_ERR("%s: cannot tokenize the image prompt\n", seq.label.c_str());
        return false;
    }
    seq.tokens.clear();
    seq.positions.clear();
    int64_t position = 0;
    int64_t image_start = -1;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.ptr.get()); ++i) {
        const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks.ptr.get(), i);
        const auto type = mtmd_input_chunk_get_type(chunk);
        if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token* ids = mtmd_input_chunk_get_tokens_text(chunk, &n);
            for (size_t k = 0; k < n; ++k) {
                seq.tokens.push_back(ids[k]);
                seq.positions.insert(seq.positions.end(), {(int32_t)position, (int32_t)position, (int32_t)position, 0});
                ++position;
            }
        } else if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            if (image_start >= 0) {
                LOG_ERR("%s: more than one image in the prompt\n", seq.label.c_str());
                return false;
            }
            const mtmd_image_tokens* tokens = mtmd_input_chunk_get_tokens_image(chunk);
            const int n_image = (int)mtmd_input_chunk_get_n_tokens(chunk);
            const mtmd_decoder_pos first = mtmd_image_tokens_get_decoder_pos(tokens, (llama_pos)position, 0);
            const mtmd_decoder_pos last =
                mtmd_image_tokens_get_decoder_pos(tokens, (llama_pos)position, (size_t)n_image - 1);
            const int nx = (int)(last.x - first.x) + 1;
            const int ny = (int)(last.y - first.y) + 1;
            if (nx <= 0 || ny <= 0 || nx * ny != n_image) {
                LOG_ERR("%s: bad image grid %dx%d for %d tokens\n", seq.label.c_str(), nx, ny, n_image);
                return false;
            }
            image_start = (int64_t)seq.tokens.size();
            for (int row = 0; row < ny; ++row) {
                for (int col = 0; col < nx; ++col) {
                    seq.tokens.push_back(pad);
                    seq.positions.insert(seq.positions.end(),
                                         {(int32_t)position, (int32_t)(position + row), (int32_t)(position + col), 0});
                }
            }
            position += std::max(nx, ny);
            seq.media = Media{.image_start = image_start,
                              .n_image = n_image,
                              .nx = nx,
                              .ny = ny,
                              .sha256 = image.sha256,
                              .path = image_path};
        } else {
            LOG_ERR("%s: unexpected audio chunk\n", seq.label.c_str());
            return false;
        }
    }
    if (image_start < 0) {
        LOG_ERR("%s: the prompt has no image\n", seq.label.c_str());
        return false;
    }
    if (prompt_ids != nullptr) {
        const std::vector<int32_t> got(seq.tokens.begin(), seq.tokens.end());
        if (got != *prompt_ids) {
            LOG_ERR("%s: the rendered prompt ids differ from the stored ones (%zu vs %zu)\n", seq.label.c_str(),
                    got.size(), prompt_ids->size());
            return false;
        }
    }
    return true;
}

// Decodes one sequence from an empty memory in slices of n_batch tokens, with outputs for the positions
// first..n-2. After each slice, `on_logits(pos0, n, logits)` gets the logits of positions pos0..pos0+n-1.
// A vision sequence decodes its image cells from the tower's embeddings with mtmd's M-RoPE positions and its text
// rows from the stored position table; the output positions are the same [first, n-1) span.
bool decode_sequence(Model& m, const Sequence& seq,
                     const std::function<void(int64_t, int64_t, const std::vector<const float*>&)>& on_logits,
                     bool want_last = false) {
    llama_context* ctx = m.ctx;
    llama_memory_clear(llama_get_memory(ctx), true);
    const int64_t n = (int64_t)seq.tokens.size();
    const int64_t n_batch = llama_n_batch(ctx);
    common_batch batch(ctx);
    std::vector<const float*> rows;
    const auto run = [&](int64_t begin, int64_t end, bool table) -> bool {
        for (int64_t b = begin; b < end; b += n_batch) {
            const int64_t m2 = std::min(n_batch, end - b);
            batch.clear();
            int64_t out0 = -1, out1 = -1;
            for (int64_t p = b; p < b + m2; ++p) {
                const bool out = (p >= seq.first && p < n - 1) || (want_last && p == n - 1);
                if (out) {
                    if (out0 < 0) {
                        out0 = p;
                    }
                    out1 = p + 1;
                }
                const llama_pos pos = table ? (llama_pos)seq.positions[4 * p] : (llama_pos)p;
                batch.add(seq.tokens[p], pos, 0, out);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_ERR("%s: decode failed at position %lld\n", seq.label.c_str(), (long long)b);
                return false;
            }
            if (out0 < 0) {
                continue;
            }
            rows.clear();
            for (int64_t p = out0; p < out1; ++p) {
                rows.push_back(llama_get_logits_ith(ctx, (int32_t)(p - b)));
            }
            on_logits(out0, (int64_t)rows.size(), rows);
        }
        return true;
    };
    if (!seq.media) {
        return run(0, n, false);
    }
    if (seq.positions.size() != 4 * seq.tokens.size()) {
        LOG_ERR("%s: %zu positions for %zu tokens\n", seq.label.c_str(), seq.positions.size(), seq.tokens.size());
        return false;
    }
    const Media& media = *seq.media;
    if (!run(0, media.image_start, true)) {
        return false;
    }
    ImageChunk image;
    if (!load_image_chunk(m, media.path, image)) {
        return false;
    }
    if (image.n_image != media.n_image || image.nx != media.nx || image.ny != media.ny) {
        LOG_ERR("%s: the image is %dx%d (%d tokens), the reference %dx%d (%d tokens)\n", seq.label.c_str(), image.nx,
                image.ny, image.n_image, media.nx, media.ny, media.n_image);
        return false;
    }
    if (!media.sha256.empty() && image.sha256 != media.sha256) {
        LOG_ERR("%s: image SHA-256 %s, the reference has %s\n", seq.label.c_str(), image.sha256.c_str(),
                media.sha256.c_str());
        return false;
    }
    if (mtmd_encode_chunk(m.mctx.get(), image.chunk) != 0) {
        LOG_ERR("%s: the vision encode failed\n", seq.label.c_str());
        return false;
    }
    const int64_t image_end = media.image_start + media.n_image;
    llama_pos decoded_end = 0;
    const llama_pos pos0 = (llama_pos)seq.positions[4 * media.image_start];
    // split the image rows by the physical ubatch: a 4056-row graph would not fit on one 20 GB GPU
    if (mtmd_helper_decode_image_chunk(m.mctx.get(), ctx, image.chunk,
                                       const_cast<float*>(mtmd_get_output_embd(m.mctx.get())), pos0, 0,
                                       (int32_t)llama_n_ubatch(ctx), &decoded_end, nullptr, nullptr) != 0) {
        LOG_ERR("%s: the image decode failed\n", seq.label.c_str());
        return false;
    }
    if ((int64_t)decoded_end != (int64_t)seq.positions[4 * image_end]) {
        LOG_ERR("%s: image decode ends at position %d, the table says %d\n", seq.label.c_str(), (int)decoded_end,
                (int)seq.positions[4 * image_end]);
        return false;
    }
    return run(image_end, n, true);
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

// Vision corpus: one JSON object per image prompt, `label`, `image`, `image_sha256`, `question`,
// `messages`, `chat_template_kwargs`, the rendered `prompt` with its marker, `prompt_ids` (image pads included),
// `answer_ids` and their text. A directory of `vision-*.json` files or one JSON array of the same objects.
struct VisionEntry {
    std::string path; // the JSON file, empty when the entry came from an assembled corpus
    std::string label;
    std::string image;
    std::string image_sha256;
    std::string question;
    std::string prompt;
    std::vector<int32_t> prompt_ids;
    std::vector<int32_t> answer_ids;
    bool enable_thinking = false;
};

bool read_vision_entry(const nlohmann::json& j, const std::string& path, VisionEntry& e) {
    e.path = path;
    e.label = j.value("label", "");
    e.image = j.value("image", "");
    e.image_sha256 = j.value("image_sha256", "");
    e.question = j.value("question", "");
    e.prompt = j.value("prompt", "");
    e.prompt_ids.clear();
    for (const auto& v : j.value("prompt_ids", nlohmann::json::array())) {
        e.prompt_ids.push_back(v.get<int32_t>());
    }
    e.answer_ids.clear();
    for (const auto& v : j.value("answer_ids", nlohmann::json::array())) {
        e.answer_ids.push_back(v.get<int32_t>());
    }
    if (j.contains("chat_template_kwargs") && j["chat_template_kwargs"].is_object()) {
        e.enable_thinking = j["chat_template_kwargs"].value("enable_thinking", false);
    }
    if (e.label.empty() || e.image.empty() || e.question.empty()) {
        LOG_ERR("%s: a vision entry needs label, image and question\n", path.c_str());
        return false;
    }
    return true;
}

bool read_vision_corpus(const std::string& path, std::vector<VisionEntry>& entries) {
    std::vector<std::string> files;
    std::error_code ec;
    const bool directory = std::filesystem::is_directory(path, ec);
    if (directory) {
        for (const auto& de : std::filesystem::directory_iterator(path, ec)) {
            const std::string name = de.path().filename().string();
            if (de.is_regular_file() && name.starts_with("vision-") && name.ends_with(".json")) {
                files.push_back(de.path().string());
            }
        }
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(path);
    }
    if (files.empty()) {
        LOG_ERR("%s: no vision prompt files\n", path.c_str());
        return false;
    }
    for (const std::string& file : files) {
        const std::string entry_path = directory ? file : "";
        std::ifstream in(file);
        if (!in) {
            LOG_ERR("cannot open %s\n", file.c_str());
            return false;
        }
        nlohmann::json j;
        try {
            in >> j;
        } catch (const std::exception& ex) {
            LOG_ERR("%s: %s\n", file.c_str(), ex.what());
            return false;
        }
        if (j.is_array()) {
            for (const auto& item : j) {
                VisionEntry e;
                if (!read_vision_entry(item, entry_path, e)) {
                    return false;
                }
                entries.push_back(std::move(e));
            }
        } else if (j.is_object() && j.contains("entries") && j["entries"].is_array()) {
            for (const auto& item : j["entries"]) {
                VisionEntry e;
                if (!read_vision_entry(item, entry_path, e)) {
                    return false;
                }
                entries.push_back(std::move(e));
            }
        } else {
            VisionEntry e;
            if (!read_vision_entry(j, entry_path, e)) {
                return false;
            }
            entries.push_back(std::move(e));
        }
    }
    return !entries.empty();
}

// Renders one entry's chat prompt (one user message: the image marker, then the question) with the model's template.
bool render_vision_prompt(Model& m, const VisionEntry& e, std::string& prompt) {
    common_chat_templates_ptr tmpls = common_chat_templates_init(m.init->model(), "");
    common_chat_templates_inputs inputs;
    common_chat_msg msg;
    msg.role = "user";
    msg.content = std::string(mtmd_default_marker()) + e.question;
    inputs.messages = {msg};
    inputs.add_generation_prompt = true;
    inputs.use_jinja = true;
    inputs.enable_thinking = e.enable_thinking;
    try {
        prompt = common_chat_templates_apply(tmpls.get(), inputs).prompt.str();
    } catch (const std::exception& ex) {
        LOG_ERR("%s: cannot format the prompt: %s\n", e.label.c_str(), ex.what());
        return false;
    }
    return true;
}

// Turns the corpus entries into sequences: the prompt (with image cells and the position table), then the fixed
// answer. first is the vision_end cell, so the image-pad rows are never scored.
bool vision_sequences(Model& m, const std::vector<VisionEntry>& entries, std::vector<Sequence>& seqs) {
    if (!m.mctx) {
        LOG_ERR("a vision corpus needs --mmproj\n");
        return false;
    }
    for (const VisionEntry& e : entries) {
        if (e.prompt.empty() || e.answer_ids.empty()) {
            LOG_ERR("%s: the prompt and answer ids must be recorded (run the generate step)\n", e.label.c_str());
            return false;
        }
        Sequence s;
        s.label = e.label;
        if (!build_vision_sequence(m, e.prompt, e.image, e.prompt_ids.empty() ? nullptr : &e.prompt_ids, s)) {
            return false;
        }
        if (!e.image_sha256.empty() && s.media->sha256 != e.image_sha256) {
            LOG_ERR("%s: image SHA-256 %s, the corpus says %s\n", e.label.c_str(), s.media->sha256.c_str(),
                    e.image_sha256.c_str());
            return false;
        }
        s.gen = (int64_t)s.tokens.size();
        s.first = s.media->image_start + s.media->n_image;
        int64_t position = s.positions[4 * (s.tokens.size() - 1)] + 1;
        for (int32_t id : e.answer_ids) {
            s.tokens.push_back(id);
            s.positions.insert(s.positions.end(), {(int32_t)position, (int32_t)position, (int32_t)position, 0});
            ++position;
        }
        seqs.push_back(std::move(s));
    }
    return true;
}
int record(int argc, char** argv, int first_arg, const std::string& corpus, const std::string& prefix, int k,
           const std::string& mmproj, const std::string& vision_corpus) {
    std::vector<Sequence> seqs;
    std::vector<VisionEntry> entries;
    Model m;
    const bool vision = !vision_corpus.empty();
    if (vision) {
        if (!read_vision_corpus(vision_corpus, entries) || !load_model(argc, argv, first_arg, mmproj, m) ||
            !vision_sequences(m, entries, seqs) || !fits_context(m, seqs)) {
            return 1;
        }
    } else if (!read_corpus(corpus, seqs) || !load_model(argc, argv, first_arg, mmproj, m) || !fits_context(m, seqs)) {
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
    const size_t rec_bytes = 12 + 8 * (size_t)k;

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
        if (s.media) {
            written = written && std::fwrite(s.positions.data(), 4, s.positions.size(), bin) == s.positions.size();
            offset += 4 * s.positions.size();
        }
        const bool ok = decode_sequence(m, s, [&](int64_t pos0, int64_t n, const std::vector<const float*>& rows) {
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
                const float target_lp = (float)((double)l[next] - lse);
                std::memcpy(r + 8 + 8 * (size_t)k, &target_lp, 4);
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

    std::string part = vision ? "vision" : corpus.substr(corpus.find_last_of('/') + 1);
    part = part.substr(0, part.find('.'));
    std::ostringstream h;
    h << "automoe-kld 1\n"
      << "part " << part << "\n"
      << "n_vocab " << n_vocab << "\n"
      << "k " << k << "\n"
      << "record_bytes " << rec_bytes << "\n"
      << "target_lp 1\n"
      << "n_seq " << seqs.size() << "\n"
      << "model " << m.params.model.path << "\n";
    if (vision) {
        h << "mmproj " << mmproj << "\n"
          << "mmproj_sha256 " << file_sha256(mmproj) << "\n";
    }
    h << "command " << join_args(argc, argv) << "\n"
      << env_lines() << "llama.cpp " << llama_build_info() << " (commit " << llama_commit() << ")\n";
    for (const Sequence& s : seqs) {
        h << "seq " << s.label << " " << s.tokens.size() << " " << s.first << " " << s.gen << " " << s.offset << "\n";
    }
    for (const Sequence& s : seqs) {
        if (!s.media) {
            continue;
        }
        const Media& md = *s.media;
        h << "media " << s.label << " " << md.image_start << " " << md.n_image << " " << md.nx << " " << md.ny << " "
          << md.sha256 << " " << md.path << "\n";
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
    bool target_lp = false;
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
    std::map<std::string, Media> media;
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
        } else if (key == "media") {
            std::istringstream ss(value);
            Media md;
            std::string label;
            ss >> label >> md.image_start >> md.n_image >> md.nx >> md.ny >> md.sha256;
            std::getline(ss, md.path);
            if (!md.path.empty() && md.path.front() == ' ') {
                md.path.erase(md.path.begin());
            }
            media[label] = std::move(md);
        } else if (key != "env") {
            ref.keys[key] = value;
        }
    }
    ref.n_vocab = std::stoi(ref.keys["n_vocab"]);
    ref.k = std::stoi(ref.keys["k"]);
    ref.rec_bytes = std::stoull(ref.keys["record_bytes"]);
    ref.target_lp = ref.rec_bytes == 12 + 8 * (size_t)ref.k;
    if ((ref.rec_bytes != 8 + 8 * (size_t)ref.k && !ref.target_lp) ||
        ref.seqs.size() != std::stoull(ref.keys["n_seq"])) {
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
        if (auto it = media.find(s.label); it != media.end()) {
            s.media = it->second;
            s.positions.resize(4 * size_t(lengths[i]));
            if (!bin.read((char*)s.positions.data(), 4 * s.positions.size())) {
                LOG_ERR("%s.bin: cannot read the positions of %s\n", prefix.c_str(), s.label.c_str());
                return false;
            }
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
        if (!s->generated && std::isfinite(s->nll)) {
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
    j["kld_p95"] = percentile(kld, 0.95);
    j["kld_p99"] = percentile(kld, 0.99);
    j["kld_p999"] = percentile(kld, 0.999);
    j["kld_max"] = kld.back();
    auto trimmed_mean = [&](double frac) {
        const size_t cut = size_t(double(n) * frac);
        if (n <= 2 * cut)
            return 0.0;
        double s = 0.0;
        for (size_t i = cut; i < n - cut; ++i)
            s += kld[i];
        return s / double(n - 2 * cut);
    };
    j["kld_trimmed_1pct_mean"] = trimmed_mean(0.01);
    j["kld_trimmed_5pct_mean"] = trimmed_mean(0.05);
    j["same_top"] = (double)same / (double)n;
    if (n_nll > 0) {
        j["ppl"] = std::exp(nll / (double)n_nll);
        j["ppl_n"] = n_nll;
    }
    return j;
}

int score(int argc, char** argv, int first_arg, const std::string& prefix, const std::string& out_path, int k,
          const std::string& mmproj) {
    Reference ref;
    Model m;
    if (!read_reference(prefix, ref) || !load_model(argc, argv, first_arg, mmproj, m) || !fits_context(m, ref.seqs)) {
        return 1;
    }
    bool vision = false;
    for (const Sequence& s : ref.seqs) {
        vision = vision || s.media.has_value();
    }
    if (vision && !m.mctx) {
        LOG_ERR("%s is a vision reference: pass --mmproj\n", prefix.c_str());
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
        bin.seekg((std::streamoff)s.records_offset());
        if (!bin.read((char*)recs.data(), (std::streamsize)recs.size())) {
            LOG_ERR("%s.bin: cannot read the records of %s\n", prefix.c_str(), s.label.c_str());
            return 1;
        }
        std::vector<Score>& sc = scores[si];
        sc.resize(s.n_records());
        const bool ok = decode_sequence(m, s, [&](int64_t pos0, int64_t n, const std::vector<const float*>& rows) {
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
                    bad          ? "the records do not match the tokens"
                    : bad_logits ? "non-finite logits"
                                 : "decode failed");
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
    if (!mmproj.empty()) {
        j["mmproj"] = mmproj;
        j["mmproj_sha256"] = file_sha256(mmproj);
    }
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
        const int64_t edges[] = {0, 4096, 16384, 32768, 65536, 131072, 262144};
        for (size_t b = 0; b + 1 < std::size(edges); ++b) {
            std::vector<const Score*> v;
            for (const Score* s : all) {
                if (s->pos >= edges[b] && s->pos < edges[b + 1]) {
                    v.push_back(s);
                }
            }
            if (!v.empty()) {
                j["depth"][std::to_string(edges[b] / 1024) + "k-" + std::to_string(edges[b + 1] / 1024) + "k"] =
                    stats(v);
            }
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
    if (vision) {
        // label = vision.<image>.<kind>; one group per image and per question kind
        std::map<std::string, std::vector<const Score*>> by_image, by_kind;
        for (size_t si = 0; si < scores.size(); ++si) {
            const std::string& label = ref.seqs[si].label;
            std::vector<std::string> parts;
            for (size_t begin = 0; begin <= label.size();) {
                const size_t dot = label.find('.', begin);
                parts.push_back(label.substr(begin, dot == std::string::npos ? std::string::npos : dot - begin));
                if (dot == std::string::npos) {
                    break;
                }
                begin = dot + 1;
            }
            if (parts.size() != 3 || parts[0] != "vision") {
                LOG_ERR("%s: a vision label must be vision.<image>.<kind>\n", label.c_str());
                return 1;
            }
            for (const Score& s : scores[si]) {
                by_image[parts[1]].push_back(&s);
                by_kind[parts[2]].push_back(&s);
            }
        }
        for (const auto& [name, v] : by_image) {
            j["groups"]["images"][name] = stats(v);
        }
        for (const auto& [name, v] : by_kind) {
            j["groups"]["kinds"][name] = stats(v);
        }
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

// ----------------------------------------------------------------------------------------------------- compare

// Scores a recorded candidate top-K file against a recorded reference top-K file. Both sides store only the top-K ids
// and log-probabilities plus a rest bucket; a candidate id missing from the reference top-K is approximated by the
// candidate's uniformly distributed rest mass. Different K values are allowed.
int compare_records(const std::string& ref_prefix, const std::string& cand_prefix, const std::string& out_path) {
    Reference ref, cand;
    if (!read_reference(ref_prefix, ref) || !read_reference(cand_prefix, cand)) {
        return 1;
    }
    if (ref.n_vocab != cand.n_vocab) {
        LOG_ERR("compare: reference n_vocab %d, candidate n_vocab %d\n", ref.n_vocab, cand.n_vocab);
        return 1;
    }
    if (ref.seqs.size() != cand.seqs.size()) {
        LOG_ERR("compare: reference has %zu sequences, candidate has %zu\n", ref.seqs.size(), cand.seqs.size());
        return 1;
    }
    const int n_vocab = ref.n_vocab;
    const int Kr = ref.k, Kc = cand.k;
    if (Kr <= 0 || Kc <= 0 || Kr > n_vocab || Kc > n_vocab) {
        LOG_ERR("compare: invalid k (reference %d, candidate %d, vocab %d)\n", Kr, Kc, n_vocab);
        return 1;
    }
    std::ifstream ref_bin(ref_prefix + ".bin", std::ios::binary);
    std::ifstream cand_bin(cand_prefix + ".bin", std::ios::binary);
    if (!ref_bin || !cand_bin) {
        LOG_ERR("compare: cannot open the reference or candidate .bin\n");
        return 1;
    }
    const double q_tail_unit_log = Kc < n_vocab ? -std::log(double(n_vocab - Kc))
                                                  : -std::numeric_limits<double>::infinity();
    std::vector<std::vector<Score>> seq_scores(ref.seqs.size());
    std::vector<int32_t> mark(size_t(n_vocab), 0);
    std::vector<double> qlp(size_t(n_vocab), 0.0);
    int epoch = 0;
    int64_t total_rows = 0;
    for (size_t si = 0; si < ref.seqs.size(); ++si) {
        const Sequence& rs = ref.seqs[si];
        const Sequence& cs = cand.seqs[si];
        if (rs.label != cs.label || rs.tokens != cs.tokens) {
            LOG_ERR("compare: sequence %zu differs in tokens (reference %s, candidate %s)\n", si,
                    rs.label.c_str(), cs.label.c_str());
            return 1;
        }
        if (rs.first != cs.first) {
            LOG_ERR("compare: sequence %s starts at %lld, candidate at %lld\n", rs.label.c_str(),
                    (long long)rs.first, (long long)cs.first);
            return 1;
        }
        const int64_t nrec = rs.n_records();
        std::vector<uint8_t> rraw(size_t(nrec) * ref.rec_bytes);
        std::vector<uint8_t> craw(size_t(nrec) * cand.rec_bytes);
        ref_bin.seekg((std::streamoff)rs.records_offset());
        cand_bin.seekg((std::streamoff)cs.records_offset());
        if (nrec > 0 && (!ref_bin.read(reinterpret_cast<char*>(rraw.data()), (std::streamsize)rraw.size()) ||
                         !cand_bin.read(reinterpret_cast<char*>(craw.data()), (std::streamsize)craw.size()))) {
            LOG_ERR("compare: cannot read records of %s\n", rs.label.c_str());
            return 1;
        }
        seq_scores[si].resize(size_t(nrec));
        for (int64_t j = 0; j < nrec; ++j) {
            const uint8_t* rr = rraw.data() + size_t(j) * ref.rec_bytes;
            const uint8_t* cr = craw.data() + size_t(j) * cand.rec_bytes;
            int32_t rnext = 0, cnext = 0;
            std::memcpy(&rnext, rr, 4);
            std::memcpy(&cnext, cr, 4);
            if (rnext != cnext) {
                LOG_ERR("compare: target mismatch at %s position %lld (%d vs %d)\n", rs.label.c_str(),
                        (long long)(rs.first + j), (int)rnext, (int)cnext);
                return 1;
            }
            const int32_t* rids = reinterpret_cast<const int32_t*>(rr + 4);
            const int32_t* cids = reinterpret_cast<const int32_t*>(cr + 4);
            const float* rlp = reinterpret_cast<const float*>(rr + 4 + 4 * (size_t)Kr);
            const float* clp = reinterpret_cast<const float*>(cr + 4 + 4 * (size_t)Kc);
            if (++epoch == std::numeric_limits<int>::max()) {
                std::fill(mark.begin(), mark.end(), 0);
                epoch = 1;
            }
            for (int i = 0; i < Kc; ++i) {
                const int32_t id = cids[i];
                if (id < 0 || id >= n_vocab) {
                    LOG_ERR("compare: candidate token id out of range\n");
                    return 1;
                }
                mark[size_t(id)] = epoch;
                qlp[size_t(id)] = double(clp[i]);
            }
            const double crest_log = double(clp[Kc]);
            const double q_tail_log = crest_log + q_tail_unit_log;
            double kld = 0.0;
            double sum_q_ref = 0.0;
            for (int i = 0; i < Kr; ++i) {
                const int32_t id = rids[i];
                if (id < 0 || id >= n_vocab) {
                    LOG_ERR("compare: reference token id out of range\n");
                    return 1;
                }
                const double logp = double(rlp[i]);
                const double logq = mark[size_t(id)] == epoch ? qlp[size_t(id)] : q_tail_log;
                const double p = std::exp(logp);
                kld += p * (logp - logq);
                sum_q_ref += std::exp(logq);
            }
            const double q_rest_ref = std::max(1.0 - sum_q_ref, std::numeric_limits<double>::min());
            const double rrest_log = double(rlp[Kr]);
            const double rrest = std::exp(rrest_log);
            if (rrest > 0.0) {
                kld += rrest * (rrest_log - std::log(q_rest_ref));
            }
            double nll = std::numeric_limits<double>::quiet_NaN();
            if (cand.target_lp) {
                float target_lp = 0.0f;
                std::memcpy(&target_lp, cr + 8 + 8 * (size_t)Kc, 4);
                nll = -double(target_lp);
            } else if (rnext >= 0 && rnext < n_vocab && mark[size_t(rnext)] == epoch) {
                nll = -qlp[size_t(rnext)];
            }
            Score& o = seq_scores[si][size_t(j)];
            o.kld = kld;
            o.nll = nll;
            o.same_top = cids[0] == rids[0];
            o.pos = rs.first + j;
            o.generated = o.pos + 1 >= rs.gen;
            ++total_rows;
        }
    }

    nlohmann::ordered_json j;
    j["part"] = ref.keys.count("part") ? ref.keys.at("part") : "";
    j["reference"] = ref_prefix;
    j["reference_model"] = ref.keys.count("model") ? ref.keys.at("model") : "";
    j["candidate_record"] = cand_prefix;
    j["model"] = cand.keys.count("model") ? cand.keys.at("model") : "";
    if (cand.keys.count("engine")) j["engine"] = cand.keys.at("engine");
    if (cand.keys.count("arch")) j["arch"] = cand.keys.at("arch");
    if (cand.keys.count("kv_cache_type")) j["kv_cache_type"] = cand.keys.at("kv_cache_type");
    if (cand.keys.count("command")) j["command"] = cand.keys.at("command");
    if (cand.keys.count("env")) j["env"] = cand.keys.at("env");
    if (cand.keys.count("llama.cpp")) j["llama.cpp"] = cand.keys.at("llama.cpp");
    j["k"] = Kc;
    j["k_ref"] = Kr;
    j["k_cand"] = Kc;
    j["target_lp"] = cand.target_lp ? 1 : 0;
    j["compare_method"] = "topk-uniform-rest";

    std::vector<const Score*> all, prompt, gen;
    bool long_seqs = false, vision = false;
    for (size_t si = 0; si < seq_scores.size(); ++si) {
        vision = vision || ref.seqs[si].media.has_value();
        for (const Score& s : seq_scores[si]) {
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
        const int64_t edges[] = {0, 4096, 16384, 32768, 65536, 131072, 262144};
        for (size_t b = 0; b + 1 < std::size(edges); ++b) {
            std::vector<const Score*> v;
            for (const Score* s : all) {
                if (s->pos >= edges[b] && s->pos < edges[b + 1]) {
                    v.push_back(s);
                }
            }
            if (!v.empty()) {
                j["depth"][std::to_string(edges[b] / 1024) + "k-" + std::to_string(edges[b + 1] / 1024) + "k"] =
                    stats(v);
            }
        }
    }
    for (size_t si = 0; si < seq_scores.size(); ++si) {
        std::vector<const Score*> v;
        v.reserve(seq_scores[si].size());
        for (const Score& s : seq_scores[si]) {
            v.push_back(&s);
        }
        nlohmann::ordered_json js = stats(v);
        js["label"] = ref.seqs[si].label;
        j["sequences"].push_back(std::move(js));
    }
    if (vision) {
        std::map<std::string, std::vector<const Score*>> by_image, by_kind;
        for (size_t si = 0; si < ref.seqs.size(); ++si) {
            const std::string& label = ref.seqs[si].label;
            std::vector<std::string> parts;
            for (size_t begin = 0; begin <= label.size();) {
                const size_t dot = label.find('.', begin);
                parts.push_back(label.substr(begin, dot == std::string::npos ? std::string::npos : dot - begin));
                if (dot == std::string::npos) {
                    break;
                }
                begin = dot + 1;
            }
            if (parts.size() != 3 || parts[0] != "vision") {
                LOG_ERR("%s: a vision label must be vision.<image>.<kind>\n", label.c_str());
                return 1;
            }
            for (const Score& s : seq_scores[si]) {
                by_image[parts[1]].push_back(&s);
                by_kind[parts[2]].push_back(&s);
            }
        }
        for (const auto& [name, v] : by_image) {
            j["groups"]["images"][name] = stats(v);
        }
        for (const auto& [name, v] : by_kind) {
            j["groups"]["kinds"][name] = stats(v);
        }
    }
    if (!write_file(out_path, j.dump(1) + "\n")) {
        return 1;
    }
    const auto& a = j["all"];
    LOG_INF("compare %s: %lld positions, KLD mean %.6f +/- %.6f, median %.6f, p99 %.6f, max %.4f, same top %.4f\n",
            j["part"].get<std::string>().c_str(), (long long)total_rows, a["kld_mean"].get<double>(),
            a["kld_stderr"].get<double>(), a["kld_median"].get<double>(), a["kld_p99"].get<double>(),
            a["kld_max"].get<double>(), a["same_top"].get<double>());
    return 0;
}

// --------------------------------------------------------------------------------------------------- generate

// Fills each entry's BF16 greedy answer (up to max_tokens, EOG included) and writes the rendered prompt, its ids,
// the image grid and the answer ids back into the entry's JSON. An entry that already has an answer is skipped.
int generate(int argc, char** argv, int first_arg, const std::string& corpus, const std::string& mmproj,
             int max_tokens) {
    std::vector<VisionEntry> entries;
    Model m;
    if (!read_vision_corpus(corpus, entries) || !load_model(argc, argv, first_arg, mmproj, m)) {
        return 1;
    }
    if (!m.mctx) {
        LOG_ERR("generate needs --mmproj\n");
        return 1;
    }
    const llama_vocab* vocab = llama_model_get_vocab(m.init->model());
    size_t done = 0;
    for (VisionEntry& e : entries) {
        if (!e.answer_ids.empty()) {
            LOG_INF("%s: done (%zu answer tokens)\n", e.label.c_str(), e.answer_ids.size());
            ++done;
            continue;
        }
        if (e.path.empty()) {
            LOG_ERR("%s: cannot write back an answer without a prompt file\n", e.label.c_str());
            return 1;
        }
        std::string prompt = e.prompt;
        if (prompt.empty()) {
            if (!render_vision_prompt(m, e, prompt)) {
                return 1;
            }
        }
        Sequence seq;
        seq.label = e.label;
        if (!build_vision_sequence(m, prompt, e.image, e.prompt_ids.empty() ? nullptr : &e.prompt_ids, seq)) {
            return 1;
        }
        if (!e.image_sha256.empty() && seq.media->sha256 != e.image_sha256) {
            LOG_ERR("%s: image SHA-256 %s, the corpus says %s\n", e.label.c_str(), seq.media->sha256.c_str(),
                    e.image_sha256.c_str());
            return 1;
        }
        const int64_t n_prompt = (int64_t)seq.tokens.size();
        seq.first = n_prompt; // only the last prompt row is wanted
        bool got_last = false;
        const float* last = nullptr;
        if (!decode_sequence(
                m, seq,
                [&](int64_t, int64_t, const std::vector<const float*>& rows) {
                    got_last = !rows.empty();
                    last = rows.empty() ? nullptr : rows.back();
                },
                /*want_last=*/true) ||
            !got_last) {
            LOG_ERR("%s: the prompt decode produced no logits\n", e.label.c_str());
            return 1;
        }
        std::vector<int32_t>& answer = e.answer_ids;
        const auto argmax = [&](const float* l) {
            int32_t top = 0;
            for (int j = 1; j < m.n_vocab; ++j) {
                if (l[j] > l[top]) {
                    top = j;
                }
            }
            return top;
        };
        int64_t position = seq.positions[4 * (n_prompt - 1)] + 1;
        llama_token cur = argmax(last);
        common_batch batch(m.ctx);
        for (int i = 0; i < max_tokens; ++i) {
            answer.push_back(cur);
            if (llama_vocab_is_eog(vocab, cur) || i + 1 == max_tokens) {
                break;
            }
            batch.clear();
            batch.add(cur, (llama_pos)position, 0, true);
            if (llama_process(m.ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOG_ERR("%s: decode failed at answer token %d\n", e.label.c_str(), i);
                return 1;
            }
            cur = argmax(llama_get_logits_ith(m.ctx, -1));
            ++position;
        }
        const int32_t eog = cur;
        (void)eog;
        std::string answer_text;
        {
            std::vector<char> buf(answer.size() * 256 + 256);
            const int n = llama_detokenize(vocab, (const llama_token*)answer.data(), (int32_t)answer.size(), buf.data(),
                                           (int32_t)buf.size(), /*remove_special=*/false,
                                           /*unparse_special=*/true);
            answer_text.assign(buf.data(), n > 0 ? (size_t)n : 0);
        }
        // write the generated fields back into the prompt file
        std::ifstream in(e.path);
        nlohmann::ordered_json j;
        try {
            in >> j;
        } catch (const std::exception& ex) {
            LOG_ERR("%s: %s\n", e.path.c_str(), ex.what());
            return 1;
        }
        j["prompt"] = prompt;
        j["prompt_ids"] = seq.tokens;
        j["image_start"] = seq.media->image_start;
        j["image_tokens"] = seq.media->n_image;
        j["grid"] = {seq.media->nx, seq.media->ny};
        j["image_sha256"] = seq.media->sha256;
        j["answer_ids"] = answer;
        j["answer"] = answer_text;
        if (!write_file(e.path, j.dump(1) + "\n")) {
            return 1;
        }
        ++done;
        LOG_INF("generate %zu/%zu %s: %zu prompt rows (%d image), %zu answer tokens, last %d (%s)\n", done,
                entries.size(), e.label.c_str(), (size_t)n_prompt, seq.media->n_image, answer.size(), (int)cur,
                answer_text.c_str());
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");
    const std::string usage = std::string("usage: ") + argv[0] +
                              " record --corpus FILE.ids --out PREFIX --k K [--mmproj FILE] -- <llama.cpp args>\n"
                              "       " +
                              argv[0] +
                              " record --vision-corpus FILE.json --out PREFIX --k K --mmproj FILE -- "
                              "<llama.cpp args>\n"
                              "       " +
                              argv[0] +
                              " generate --vision-corpus FILE.json --mmproj FILE [--max-tokens N] -- "
                              "<llama.cpp args>\n"
                              "       " +
                              argv[0] +
                              " score --ref PREFIX --out FILE.json [--k K] [--mmproj FILE] -- <llama.cpp args>\n"
                              "       " +
                              argv[0] +
                              " compare --ref PREFIX --cand PREFIX --out FILE.json\n";
    if (argc < 2) {
        std::fputs(usage.c_str(), stderr);
        return 1;
    }
    const std::string mode = argv[1];
    std::string corpus, prefix, cand, out, mmproj, vision_corpus;
    int k = 0, max_tokens = 256;
    int i = 2;
    for (; i < argc && std::strcmp(argv[i], "--") != 0; i += 2) {
        if (i + 1 >= argc) {
            std::fputs(usage.c_str(), stderr);
            return 1;
        }
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--corpus") {
            corpus = v;
        } else if (a == "--vision-corpus") {
            vision_corpus = v;
        } else if (a == "--out") {
            out = v;
        } else if (a == "--ref") {
            prefix = v;
        } else if (a == "--cand") {
            cand = v;
        } else if (a == "--k") {
            k = std::stoi(v);
        } else if (a == "--mmproj") {
            mmproj = v;
        } else if (a == "--max-tokens") {
            max_tokens = std::stoi(v);
        } else {
            std::fprintf(stderr, "unknown option %s\n%s", a.c_str(), usage.c_str());
            return 1;
        }
    }
    if (mode == "compare") {
        if (prefix.empty() || cand.empty() || out.empty()) {
            std::fputs(usage.c_str(), stderr);
            return 1;
        }
        return compare_records(prefix, cand, out);
    }
    if (i >= argc) {
        std::fputs(usage.c_str(), stderr);
        return 1;
    }
    if (mode == "record" && !out.empty() && k > 0 && !(corpus.empty() && vision_corpus.empty())) {
        return record(argc, argv, i + 1, corpus, out, k, mmproj, vision_corpus);
    }
    if (mode == "generate" && !vision_corpus.empty() && !mmproj.empty() && max_tokens > 0) {
        return generate(argc, argv, i + 1, vision_corpus, mmproj, max_tokens);
    }
    if (mode == "score" && !prefix.empty() && !out.empty()) {
        return score(argc, argv, i + 1, prefix, out, k, mmproj);
    }
    std::fputs(usage.c_str(), stderr);
    return 1;
}
