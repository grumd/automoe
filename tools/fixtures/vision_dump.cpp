// Dumps llama.cpp's mtmd preprocessing, vision-tower activations, image embeddings and the first-step text logits
// of one image prompt, for the vision parity tests. Built against an existing llama.cpp build by
// tools/fixtures/CMakeLists.txt, never by the main build.
//
// usage: vision_dump --out DIR --mmproj FILE --image FILE [--question TEXT] [--names REGEX] -- <llama.cpp common args>
//
// The llama.cpp arguments must load the text model (for example -m model.gguf --ple engram.gguf_file) with at least
// -c <image tokens + prompt tokens>. The mmproj is not passed there: it is loaded through libmtmd here.
//
// Writes DIR/tensors.bin, DIR/index.txt, DIR/tokens.txt, DIR/positions.txt, DIR/prompt.txt, DIR/manifest.txt and
// DIR/run.txt (format in tools/fixtures/README.md). The dumper stops the vision graph after every dumped node, so
// run it with GGML_CUDA_DISABLE_FUSION=1 like llama_dump, otherwise values depend on which tensors are dumped.

#include "arg.h"
#include "build-info.h"
#include "chat.h"
#include "common.h"
#include "ggml-backend.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
#include <array>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr int kMaxDims = 4;

struct TensorEntry {
    std::string name;
    int64_t ne[kMaxDims];
};

struct DumpState {
    std::regex names;
    std::FILE* bin = nullptr;
    std::FILE* index = nullptr;
    uint64_t offset = 0;
    std::vector<TensorEntry> entries;
    bool failed = false;
    bool non_finite = false;
    int64_t n_values = 0;
    ggml_tensor* inp_raw = nullptr; // the encoder's input leaf, not reachable from the eval callback list
    bool inp_raw_dumped = false;

    bool matches(const std::string& name) const {
        // scheduler copies and views carry '#' or spaces; the graph names of the vision tower are plain
        static const std::regex plain(R"(^[A-Za-z_.0-9]+(-[0-9]+)?$)");
        return std::regex_match(name, plain) && std::regex_search(name, names);
    }
};

bool write_tensor(DumpState& st, const std::string& name, const int64_t ne_in[kMaxDims],
                  const std::vector<float>& data) {
    int64_t ne[kMaxDims];
    int64_t want = 1;
    for (int d = 0; d < kMaxDims; ++d) {
        ne[d] = ne_in[d];
        want *= ne[d];
    }
    if (data.size() != (size_t)want) {
        LOG_ERR("%s: %s has %zu values, expected %lld\n", __func__, name.c_str(), data.size(), (long long)want);
        return false;
    }
    size_t bad = 0;
    for (float v : data) {
        if (!std::isfinite(v)) {
            ++bad;
        }
    }
    if (bad > 0) {
        LOG_ERR("%s: %s has %zu non-finite values\n", __func__, name.c_str(), bad);
        st.non_finite = true;
    }
    st.n_values += (int64_t)data.size();

    const size_t nbytes = data.size() * sizeof(float);
    if (std::fwrite(data.data(), 1, nbytes, st.bin) != nbytes) {
        LOG_ERR("%s: cannot write %s\n", __func__, name.c_str());
        return false;
    }
    std::fprintf(st.index, "%s f32 %lld %lld %lld %lld %llu all\n", name.c_str(), (long long)ne[0], (long long)ne[1],
                 (long long)ne[2], (long long)ne[3], (unsigned long long)st.offset);
    st.offset += nbytes;
    st.entries.push_back({name, {ne[0], ne[1], ne[2], ne[3]}});
    return true;
}

bool write_tensor(DumpState& st, const std::string& name, const ggml_tensor* t, const std::vector<float>& data) {
    return write_tensor(st, name, t->ne, data);
}

// reads a tensor of f32/f16/bf16 as f32 in ggml order; views are gathered with their strides like llama_dump
bool read_tensor(const ggml_tensor* t, std::vector<float>& data) {
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
        LOG_ERR("%s: %s has unsupported type %s\n", __func__, t->name, ggml_type_name(t->type));
        return false;
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    data.clear();
    data.reserve((size_t)ggml_nelements(t));
    size_t idx[4] = {0, 0, 0, 0};
    for (idx[3] = 0; idx[3] < (size_t)t->ne[3]; ++idx[3]) {
        for (idx[2] = 0; idx[2] < (size_t)t->ne[2]; ++idx[2]) {
            for (idx[1] = 0; idx[1] < (size_t)t->ne[1]; ++idx[1]) {
                for (idx[0] = 0; idx[0] < (size_t)t->ne[0]; ++idx[0]) {
                    size_t off = 0;
                    for (int d = 0; d < 4; ++d) {
                        off += idx[d] * t->nb[d];
                    }
                    const uint8_t* p = raw.data() + off;
                    switch (t->type) {
                    case GGML_TYPE_F16:
                        data.push_back(ggml_fp16_to_fp32(*(const ggml_fp16_t*)p));
                        break;
                    case GGML_TYPE_BF16:
                        data.push_back(ggml_bf16_to_fp32(*(const ggml_bf16_t*)p));
                        break;
                    default: {
                        float v;
                        std::memcpy(&v, p, sizeof(float));
                        data.push_back(v);
                        break;
                    }
                    }
                }
            }
        }
    }
    return true;
}

// the scheduler copies the input leaf to the device and names the copy "<backend>#inp_raw#<id>"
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

bool eval_cb(ggml_tensor* t, bool ask, void* user_data) {
    auto& st = *(DumpState*)user_data;
    if (ask) {
        // inp_raw is a graph input, and the scheduler only visits computed nodes: find the leaf from a node that
        // depends on it and read it once the inputs have been set (the first compute is already done by then)
        bool found_here = false;
        if (!st.inp_raw_dumped && st.inp_raw == nullptr) {
            std::set<ggml_tensor*> seen;
            st.inp_raw = find_leaf(t, "inp_raw", seen);
            found_here = st.inp_raw != nullptr;
        }
        return found_here || st.matches(t->name);
    }
    if (st.inp_raw != nullptr && !st.inp_raw_dumped) {
        std::vector<float> data;
        if (!read_tensor(st.inp_raw, data) || !write_tensor(st, "inp_raw", st.inp_raw, data)) {
            st.failed = true;
            return false;
        }
        st.inp_raw_dumped = true;
    }
    if (!st.matches(t->name)) {
        return true;
    }
    std::vector<float> data;
    if (!read_tensor(t, data) || !write_tensor(st, t->name, t, data)) {
        st.failed = true;
        return false;
    }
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

// the bitmap ID that mtmd_helper_bitmap_init_from_file sets is the SHA-256 of the file bytes
std::string file_sha256(const std::string& path) {
    std::string bytes;
    if (!read_file(path, bytes)) {
        return "";
    }
    return hash_sha256_hex(bytes.data(), bytes.size());
}

} // namespace

int main(int argc, char** argv) {
    std::setlocale(LC_NUMERIC, "C");

    std::string out_dir, mmproj, image, question = "Describe this image in one sentence.";
    std::string names = R"(^(patch_bias|inp_pos_emb|layer_out-[0-9]+|norm_b-27|ffn_up_b|ffn_down)$)";
    int i = 1;
    for (; i < argc && std::strcmp(argv[i], "--") != 0; i += 2) {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", argv[i]);
            return 1;
        }
        const std::string a = argv[i], v = argv[i + 1];
        if (a == "--out") {
            out_dir = v;
        } else if (a == "--mmproj") {
            mmproj = v;
        } else if (a == "--image") {
            image = v;
        } else if (a == "--question") {
            question = v;
        } else if (a == "--names") {
            names = v;
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 1;
        }
    }
    if (out_dir.empty() || mmproj.empty() || image.empty() || i >= argc) {
        std::fprintf(stderr,
                     "usage: %s --out DIR --mmproj FILE --image FILE [--question TEXT] [--names REGEX] -- "
                     "<llama args>\n",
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
    params.warmup = false;

    llama_backend_init();
    llama_numa_init(params.numa);
    DumpState st;
    st.names = std::regex(names);

    auto init = common_init_from_params(params);
    llama_model* model = init->model();
    llama_context* ctx = init->context();
    if (!model || !ctx) {
        LOG_ERR("failed to init the text model\n");
        return 1;
    }

    mtmd_context_params mparams = mtmd_context_params_default();
    mparams.use_gpu = true;
    mparams.print_timings = false;
    mparams.n_threads = params.cpuparams.n_threads;
    mparams.flash_attn_type = params.flash_attn_type;
    mparams.warmup = false;
    mparams.cb_eval = eval_cb;
    mparams.cb_eval_user_data = &st;

    mtmd::context_ptr mctx(mtmd_init_from_file(mmproj.c_str(), model, mparams));
    if (!mctx) {
        LOG_ERR("failed to load the mmproj %s\n", mmproj.c_str());
        return 1;
    }
    if (!mtmd_support_vision(mctx.get())) {
        LOG_ERR("%s is not a vision projector\n", mmproj.c_str());
        return 1;
    }

    const int64_t t0 = ggml_time_us();
    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    mtmd_helper_bitmap_wrapper loaded = mtmd_helper_bitmap_init_from_file(mctx.get(), image.c_str(), false, opt);
    if (!loaded.bitmap) {
        LOG_ERR("cannot load the image %s\n", image.c_str());
        return 1;
    }
    mtmd::bitmap_ptr bitmap(loaded.bitmap);
    if (loaded.video_ctx) {
        LOG_ERR("%s is a video, not an image\n", image.c_str());
        return 1;
    }

    // the prompt is the model's own chat template around one user message; the marker is replaced by the image tokens
    common_chat_templates_ptr tmpls = common_chat_templates_init(model, "");
    common_chat_msg msg;
    msg.role = "user";
    msg.content = std::string(mtmd_default_marker()) + question;
    std::string prompt;
    try {
        prompt = common_chat_format_single(tmpls.get(), {}, msg, /*add_ass*/ true, /*use_jinja*/ true);
    } catch (const std::exception& e) {
        LOG_ERR("cannot format the prompt: %s\n", e.what());
        return 1;
    }

    mtmd_input_text text = {prompt.c_str(), prompt.size(), /*add_special*/ true, /*parse_special*/ true};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    const mtmd_bitmap* bitmaps[1] = {bitmap.get()};
    if (mtmd_tokenize(mctx.get(), chunks.ptr.get(), &text, bitmaps, 1) != 0) {
        LOG_ERR("cannot tokenize the image prompt\n");
        return 1;
    }

    const size_t n_chunks = mtmd_input_chunks_size(chunks.ptr.get());
    if (n_chunks != 3) {
        LOG_ERR("the prompt has %zu chunks, expected text, image, text\n", n_chunks);
        return 1;
    }
    const mtmd_input_chunk* chunk_text0 = mtmd_input_chunks_get(chunks.ptr.get(), 0);
    const mtmd_input_chunk* chunk_image = mtmd_input_chunks_get(chunks.ptr.get(), 1);
    const mtmd_input_chunk* chunk_text1 = mtmd_input_chunks_get(chunks.ptr.get(), 2);
    if (mtmd_input_chunk_get_type(chunk_text0) != MTMD_INPUT_CHUNK_TYPE_TEXT ||
        mtmd_input_chunk_get_type(chunk_image) != MTMD_INPUT_CHUNK_TYPE_IMAGE ||
        mtmd_input_chunk_get_type(chunk_text1) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
        LOG_ERR("unexpected chunk order\n");
        return 1;
    }

    std::FILE* bin = std::fopen((out_dir + "/tensors.bin").c_str(), "wb");
    std::FILE* index = std::fopen((out_dir + "/index.txt").c_str(), "w");
    if (!bin || !index) {
        LOG_ERR("cannot open the outputs in %s\n", out_dir.c_str());
        return 1;
    }
    st.bin = bin;
    st.index = index;
    std::fprintf(index, "# vision_dump index: name type ne0 ne1 ne2 ne3 offset rows\n");
    std::fprintf(index, "# n_tokens %zu\n",
                 mtmd_input_chunk_get_n_tokens(chunk_text0) + mtmd_input_chunk_get_n_tokens(chunk_image) +
                     mtmd_input_chunk_get_n_tokens(chunk_text1));

    // text, image, text: the image embeddings are decoded from n_past after the opening text chunk
    std::vector<llama_token> text_tokens;
    std::vector<std::array<llama_pos, GGML_MROPE_SECTIONS>> positions; // text and image rows, in prompt order
    std::vector<bool> is_image_row;
    common_batch batch(ctx);
    llama_pos n_past = 0;

    auto add_text = [&](const mtmd_input_chunk* chunk, bool logits_last) {
        size_t n = 0;
        const llama_token* tokens = mtmd_input_chunk_get_tokens_text(chunk, &n);
        for (size_t k = 0; k < n; ++k) {
            const bool output = logits_last && k + 1 == n;
            batch.add(tokens[k], n_past++, 0, output);
            text_tokens.push_back(tokens[k]);
            positions.push_back({n_past - 1, 0, 0, 0});
            is_image_row.push_back(false);
        }
        const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        batch.clear();
        if (rc != 0) {
            LOG_ERR("the text decode failed (rc %d)\n", rc);
            return false;
        }
        return true;
    };

    if (!add_text(chunk_text0, /*logits_last*/ false)) {
        return 1;
    }

    // vision tower: the callback dumps the activations while mtmd encodes
    if (mtmd_encode_chunk(mctx.get(), chunk_image) != 0) {
        LOG_ERR("the vision encode failed\n");
        return 1;
    }
    const size_t n_image_tokens = mtmd_input_chunk_get_n_tokens(chunk_image);
    const int64_t n_embd_inp = llama_model_n_embd_inp(model);
    const float* image_embd = mtmd_get_output_embd(mctx.get());
    if (n_image_tokens == 0 || n_embd_inp <= 0) {
        LOG_ERR("the tower produced no embeddings\n");
        return 1;
    }

    // dump the image embeddings as [n_embd_inp, n_image_tokens], the shape llama_decode receives
    const int64_t embd_shape[kMaxDims] = {n_embd_inp, (int64_t)n_image_tokens, 1, 1};
    std::vector<float> embd_data(image_embd, image_embd + (size_t)n_embd_inp * n_image_tokens);
    if (!write_tensor(st, "image_embd", embd_shape, embd_data)) {
        return 1;
    }

    const mtmd_image_tokens* image_tokens = mtmd_input_chunk_get_tokens_image(chunk_image);
    std::vector<mtmd_decoder_pos> image_pos(n_image_tokens);
    mtmd_helper_image_get_decoder_pos(image_tokens, n_past, image_pos.data());
    for (size_t k = 0; k < n_image_tokens; ++k) {
        positions.push_back({(llama_pos)image_pos[k].t, (llama_pos)image_pos[k].x, (llama_pos)image_pos[k].y,
                             (llama_pos)image_pos[k].z});
        is_image_row.push_back(true);
    }

    llama_pos image_end = n_past;
    if (mtmd_helper_decode_image_chunk(mctx.get(), ctx, chunk_image, const_cast<float*>(image_embd), n_past, 0,
                                       params.n_batch, &image_end, nullptr, nullptr) != 0) {
        LOG_ERR("the image decode failed\n");
        return 1;
    }
    n_past = image_end;

    if (!add_text(chunk_text1, /*logits_last*/ true)) {
        return 1;
    }

    // the first-step logits: the last row of the last text chunk
    const float* logits = llama_get_logits_ith(ctx, -1);
    if (logits == nullptr) {
        LOG_ERR("no logits from the first step\n");
        return 1;
    }
    const int64_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int64_t logits_shape[kMaxDims] = {n_vocab, 1, 1, 1};
    if (!write_tensor(st, "result_output", logits_shape, std::vector<float>(logits, logits + n_vocab))) {
        return 1;
    }

    const bool ok = !st.failed && std::fclose(bin) == 0 && std::fclose(index) == 0;
    if (!ok) {
        return 1;
    }
    const double secs = (ggml_time_us() - t0) / 1e6;

    // token ids and positions of the whole prompt, in order: text tokens and image rows
    std::FILE* tok = std::fopen((out_dir + "/tokens.txt").c_str(), "w");
    if (!tok) {
        return 1;
    }
    for (size_t k = 0; k < text_tokens.size(); ++k) {
        std::fprintf(tok, "%d%s", text_tokens[k], k + 1 < text_tokens.size() ? " " : "\n");
    }
    std::fclose(tok);

    std::FILE* pos = std::fopen((out_dir + "/positions.txt").c_str(), "w");
    if (!pos) {
        return 1;
    }
    std::fprintf(pos, "# kind token pos_t pos_x pos_y pos_z (image rows have token -1)\n");
    std::fprintf(pos, "# text %zu image %zu total %zu\n", text_tokens.size(), n_image_tokens, positions.size());
    size_t text_i = 0;
    for (size_t k = 0; k < positions.size(); ++k) {
        const auto& p = positions[k];
        if (is_image_row[k]) {
            std::fprintf(pos, "image -1 %d %d %d %d\n", p[0], p[1], p[2], p[3]);
        } else {
            std::fprintf(pos, "text %d %d %d %d %d\n", text_tokens[text_i++], p[0], p[1], p[2], p[3]);
        }
    }
    std::fclose(pos);

    // target pixel size is the encoder input's shape; the token grid is its shape / (patch * spatial merge)
    const int64_t target_w = st.inp_raw ? st.inp_raw->ne[0] : 0;
    const int64_t target_h = st.inp_raw ? st.inp_raw->ne[1] : 0;
    // M-RoPE positions are row-major over the merged token grid, offset by the first text position
    int64_t grid_x = 0, grid_y = 0;
    if (mtmd_decode_use_mrope(mctx.get()) && !image_pos.empty()) {
        grid_x = (int64_t)image_pos.back().x - (int64_t)image_pos.front().x + 1;
        grid_y = (int64_t)image_pos.back().y - (int64_t)image_pos.front().y + 1;
    }

    std::ofstream prompt_out(out_dir + "/prompt.txt", std::ios::binary);
    prompt_out.write(prompt.data(), (std::streamsize)prompt.size());

    std::ofstream manifest(out_dir + "/manifest.txt");
    manifest << "image " << image << "\n"
             << "image_sha256 " << mtmd_bitmap_get_id(bitmap.get()) << "\n"
             << "image_size " << mtmd_bitmap_get_nx(bitmap.get()) << "x" << mtmd_bitmap_get_ny(bitmap.get()) << "\n"
             << "target_size " << target_w << "x" << target_h << "\n"
             << "grid " << grid_x << "x" << grid_y << "\n"
             << "image_tokens " << n_image_tokens << "\n"
             << "image_pos " << mtmd_input_chunk_get_n_pos(chunk_image) << "\n"
             << "prompt_rows " << positions.size() << "\n"
             << "mmproj " << mmproj << "\n"
             << "mmproj_sha256 " << file_sha256(mmproj) << "\n"
             << "llama_cpp_commit " << llama_commit() << "\n"
             << "prompt_sha256 " << hash_sha256_hex(prompt.data(), prompt.size()) << "\n"
             << "question " << question << "\n";

    std::ofstream run(out_dir + "/run.txt");
    run << "command: " << cmdline << "\n";
    for (const char* var : {"CUDA_VISIBLE_DEVICES", "GGML_CUDA_DISABLE_FUSION", "GGML_CUDA_DISABLE_GRAPHS"}) {
        if (const char* v = std::getenv(var)) {
            run << "env: " << var << "=" << v << "\n";
        }
    }
    run << "llama.cpp: " << llama_build_info() << " (commit " << llama_commit() << ")\n";
    run << "dumped tensors: " << st.entries.size() << ", " << st.n_values << " f32 values, " << st.offset << " bytes\n";
    run << "index: " << out_dir << "/index.txt\n";
    for (const TensorEntry& e : st.entries) {
        run << "tensor " << e.name << " " << e.ne[0] << " " << e.ne[1] << " " << e.ne[2] << " " << e.ne[3] << "\n";
    }
    run << "n_ctx: " << llama_n_ctx(ctx) << "\n";
    run << "n_batch: " << llama_n_batch(ctx) << "\n";
    run << "n_ubatch: " << llama_n_ubatch(ctx) << "\n";
    run << "flash_attn: " << llama_flash_attn_type_name(params.flash_attn_type) << "\n";
    run << "threads: " << llama_n_threads(ctx) << " / batch " << llama_n_threads_batch(ctx) << "\n";
    run << "n_embd_inp: " << n_embd_inp << "\n";
    for (size_t d = 0; d < ggml_backend_dev_count(); ++d) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        run << "device " << d << ": " << ggml_backend_dev_name(dev) << " (" << ggml_backend_dev_description(dev)
            << ")\n";
    }

    LOG_INF("dumped %zu tensors (%lld values, %llu bytes); %zu text + %zu image tokens, %zu positions; %.2f s\n",
            st.entries.size(), (long long)st.n_values, (unsigned long long)st.offset, text_tokens.size(),
            n_image_tokens, positions.size(), secs);
    llama_perf_context_print(ctx);
    mctx.reset();
    llama_backend_free();
    return st.non_finite ? 2 : 0;
}
