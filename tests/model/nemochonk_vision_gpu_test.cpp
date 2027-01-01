// Synthetic Pixtral vision-tower GPU tests: a tiny 2-block, 256-wide mmproj with F32 weights is built in memory,
// loaded through Model::load, and encoded on one GPU and (for a second GPU) TP=2. The single-GPU result is compared
// against an fp64 CPU implementation of the same Pixtral tower math.

#include "../gpu/gpu_test.h"
#include "../support/gguf_writer.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/kernels.h"
#include "model/nemochonk/vision/vision.h"
#include "runtime/tp_comm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <doctest.h>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using am::GgufModel;
using am::GgufType;
using am::QuantType;
using am::test::GgufWriter;
using am::test::TempDir;
using am::test::must;

namespace {

struct Shape {
    int64_t patch = 2, hidden = 256, ffn = 512, heads = 2, head_dim = 128, merge = 2, projection = 512, blocks = 2;
    int64_t image_size = 8;
    float eps = 1e-5f;
    float rope_theta = 10000.0f;
};

struct TinyProjector {
    std::map<std::string, std::vector<float>> weights;
    std::string mmproj_path;
    std::string main_path;
};

std::vector<float> make_weights(const std::string& name, size_t n, bool is_norm) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : name) {
        h ^= c;
        h *= 1099511628211ull;
    }
    std::vector<float> v(n);
    uint64_t s = h;
    for (size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const float u = float((s >> 40) & 0xffffff) / float(0x1000000) * 2.0f - 1.0f; // [-1, 1)
        v[i] = is_norm ? (1.0f + 0.04f * u) : (0.04f * u);
    }
    return v;
}

std::map<std::string, std::vector<float>> make_tiny_weights(const Shape& p) {
    std::map<std::string, std::vector<float>> w;
    const auto add = [&](const std::string& name, const std::vector<int64_t>& ne, bool is_norm) {
        size_t n = 1;
        for (int64_t d : ne)
            n *= size_t(d);
        w[name] = make_weights(name, n, is_norm);
    };
    // add order does not matter: the writer rebuilds the tensor list.
    add("v.patch_embd.weight", {p.patch, p.patch, 3, p.hidden}, false);
    add("v.pre_ln.weight", {p.hidden}, true);
    for (int64_t il = 0; il < p.blocks; ++il) {
        const auto n = [&](const char* part) { return "v.blk." + std::to_string(il) + "." + part; };
        add(n("ln1.weight"), {p.hidden}, true);
        add(n("ln2.weight"), {p.hidden}, true);
        add(n("attn_q.weight"), {p.hidden, p.hidden}, false);
        add(n("attn_k.weight"), {p.hidden, p.hidden}, false);
        add(n("attn_v.weight"), {p.hidden, p.hidden}, false);
        add(n("attn_out.weight"), {p.hidden, p.hidden}, false);
        add(n("ffn_gate.weight"), {p.hidden, p.ffn}, false);
        add(n("ffn_up.weight"), {p.hidden, p.ffn}, false);
        add(n("ffn_down.weight"), {p.ffn, p.hidden}, false);
    }
    add("mm.input_norm.weight", {p.hidden}, true);
    add("mm.patch_merger.weight", {p.hidden * p.merge * p.merge, p.hidden}, false);
    add("mm.1.weight", {p.hidden, p.projection}, false);
    add("mm.2.weight", {p.projection, p.projection}, false);
    add("v.token_embd.img_break", {p.projection}, true);
    return w;
}

void overwrite_f32_payload(const std::string& path, const std::map<std::string, std::vector<float>>& weights) {
    std::vector<std::byte> buf;
    {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        REQUIRE_MESSAGE(in, "cannot open ", path);
        const std::streamoff size = in.tellg();
        in.seekg(0);
        buf.resize(size_t(size));
        in.read(reinterpret_cast<char*>(buf.data()), size);
    }
    {
        std::vector<std::string> paths{path};
        const GgufModel model = must(GgufModel::open(paths));
        for (const am::TensorInfo& t : model.tensors()) {
            REQUIRE(t.type == QuantType::F32);
            const auto it = weights.find(t.name);
            REQUIRE_MESSAGE(it != weights.end(), "no synthetic values for ", t.name);
            REQUIRE(it->second.size() * sizeof(float) == t.bytes);
            std::memcpy(buf.data() + t.file_offset, it->second.data(), t.bytes);
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
}

GgufWriter make_mmproj_writer(const Shape& p, const std::map<std::string, std::vector<float>>& weights) {
    GgufWriter w;
    w.str("general.architecture", "clip");
    w.str("general.type", "mmproj");
    w.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 1);
    w.str("clip.projector_type", "pixtral");
    w.u32("clip.vision.block_count", uint32_t(p.blocks));
    w.u32("clip.vision.embedding_length", uint32_t(p.hidden));
    w.u32("clip.vision.feed_forward_length", uint32_t(p.ffn));
    w.u32("clip.vision.attention.head_count", uint32_t(p.heads));
    w.u32("clip.vision.patch_size", uint32_t(p.patch));
    w.u32("clip.vision.image_size", uint32_t(p.image_size));
    w.u32("clip.vision.preproc_image_size", uint32_t(p.image_size));
    w.u32("clip.vision.spatial_merge_size", uint32_t(p.merge));
    w.scalar<float>("clip.vision.attention.layer_norm_epsilon", GgufType::F32, p.eps);
    w.scalar<float>("clip.rope.freq_base", GgufType::F32, p.rope_theta);
    w.array<float>("clip.vision.image_mean", GgufType::F32, {0.4f, 0.45f, 0.5f});
    w.array<float>("clip.vision.image_std", GgufType::F32, {0.2f, 0.25f, 0.3f});
    w.scalar<uint8_t>("clip.use_silu", GgufType::Bool, 1);
    w.str("clip.vision.image_resize_algo", "bicubic_opencv");
    w.u32("clip.vision.projection_dim", uint32_t(p.projection));
    const auto ne_of = [&](const std::string& name) {
        // shapes are rebuilt from names
        if (name == "v.patch_embd.weight")
            return std::vector<int64_t>{p.patch, p.patch, 3, p.hidden};
        if (name == "v.pre_ln.weight" || name == "mm.input_norm.weight")
            return std::vector<int64_t>{p.hidden};
        if (name == "v.token_embd.img_break")
            return std::vector<int64_t>{p.projection};
        if (name.starts_with("v.blk.")) {
            if (name.find("ln1.weight") != std::string::npos || name.find("ln2.weight") != std::string::npos)
                return std::vector<int64_t>{p.hidden};
            if (name.find(".attn_") != std::string::npos)
                return std::vector<int64_t>{p.hidden, p.hidden};
            if (name.find("ffn_gate") != std::string::npos || name.find("ffn_up") != std::string::npos)
                return std::vector<int64_t>{p.hidden, p.ffn};
            if (name.find("ffn_down") != std::string::npos)
                return std::vector<int64_t>{p.ffn, p.hidden};
        }
        if (name == "mm.patch_merger.weight")
            return std::vector<int64_t>{p.hidden * p.merge * p.merge, p.hidden};
        if (name == "mm.1.weight")
            return std::vector<int64_t>{p.hidden, p.projection};
        if (name == "mm.2.weight")
            return std::vector<int64_t>{p.projection, p.projection};
        FAIL("unknown synthetic tensor name: ", name);
        return std::vector<int64_t>{};
    };
    for (const auto& [name, vals] : weights) {
        (void)vals;
        w.tensor(name, QuantType::F32, ne_of(name));
    }
    return w;
}

TinyProjector write_tiny_projector(const TempDir& dir, const Shape& p) {
    TinyProjector out;
    out.weights = make_tiny_weights(p);
    // Main text model: just the architecture and embedding width needed for mmproj validation.
    {
        GgufWriter main;
        main.str("general.architecture", "nemochonk");
        main.u32("nemochonk.embedding_length", uint32_t(p.projection));
        main.tensor("token_embd.weight", QuantType::F32, {p.projection, 1});
        out.main_path = dir.file("main.gguf");
        main.write(out.main_path);
    }
    // The mmproj file is written once with GgufWriter, then its F32 payloads are overwritten with the same synthetic
    // values used by the CPU reference.
    GgufWriter mm = make_mmproj_writer(p, out.weights);
    out.mmproj_path = dir.file("mmproj.gguf");
    mm.write(out.mmproj_path);
    overwrite_f32_payload(out.mmproj_path, out.weights);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------------
// fp64 CPU reference for the tiny Pixtral tower

using Vec = std::vector<double>;

Vec rms_norm(const Vec& x, const std::vector<float>& gamma, int64_t rows, int64_t cols, double eps) {
    Vec out(x.size());
    for (int64_t r = 0; r < rows; ++r) {
        const double* xr = &x[size_t(r * cols)];
        double sq = 0.0;
        for (int64_t c = 0; c < cols; ++c)
            sq += xr[c] * xr[c];
        const double inv = 1.0 / std::sqrt(sq / double(cols) + eps);
        for (int64_t c = 0; c < cols; ++c)
            out[size_t(r * cols + c)] = xr[c] * inv * double(gamma[size_t(c)]);
    }
    return out;
}

Vec matmul(const std::vector<float>& w, int64_t n_in, int64_t n_out, const Vec& x, int64_t rows) {
    Vec y(size_t(rows * n_out), 0.0);
    for (int64_t r = 0; r < rows; ++r) {
        const double* xr = &x[size_t(r * n_in)];
        for (int64_t o = 0; o < n_out; ++o) {
            const float* wr = &w[size_t(o * n_in)];
            double acc = 0.0;
            for (int64_t i = 0; i < n_in; ++i)
                acc += double(wr[i]) * xr[i];
            y[size_t(r * n_out + o)] = acc;
        }
    }
    return y;
}

void rope_2d(Vec& x, int64_t n_tokens, int64_t n_heads, int64_t head_dim, int64_t patch_w, double freq_base) {
    const int64_t n_pairs = head_dim / 2;
    const int64_t half_pairs = head_dim / 4;
    for (int64_t t = 0; t < n_tokens; ++t) {
        const double y = double(t / patch_w), xcoord = double(t % patch_w);
        for (int64_t p = 0; p < n_pairs; ++p) {
            const bool y_axis = p < half_pairs;
            const int64_t k = y_axis ? 2 * p : 2 * (p - half_pairs) + 1;
            const double pos = y_axis ? y : xcoord;
            const double theta = pos * std::pow(freq_base, -2.0 * double(k) / double(head_dim));
            const double c = std::cos(theta), s = std::sin(theta);
            for (int64_t h = 0; h < n_heads; ++h) {
                const int64_t base = (t * n_heads + h) * head_dim + 2 * p;
                const double x0 = x[size_t(base)], x1 = x[size_t(base + 1)];
                x[size_t(base)] = x0 * c - x1 * s;
                x[size_t(base + 1)] = x0 * s + x1 * c;
            }
        }
    }
}

Vec attention(const Vec& q, const Vec& k, const Vec& v, int64_t n_tokens, int64_t n_heads, int64_t head_dim) {
    const double scale = 1.0 / std::sqrt(double(head_dim));
    Vec out(q.size(), 0.0);
    for (int64_t h = 0; h < n_heads; ++h) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            const double* qt = &q[size_t((t * n_heads + h) * head_dim)];
            std::vector<double> scores;
            scores.resize(size_t(n_tokens));
            double mx = -1e300;
            for (int64_t j = 0; j < n_tokens; ++j) {
                const double* kj = &k[size_t((j * n_heads + h) * head_dim)];
                double acc = 0.0;
                for (int64_t d = 0; d < head_dim; ++d)
                    acc += qt[d] * kj[d];
                scores[size_t(j)] = acc * scale;
                mx = std::max(mx, scores[size_t(j)]);
            }
            double sum = 0.0;
            for (double& s : scores) {
                s = std::exp(s - mx);
                sum += s;
            }
            double* ot = &out[size_t((t * n_heads + h) * head_dim)];
            for (int64_t j = 0; j < n_tokens; ++j) {
                const double p = scores[size_t(j)] / sum;
                const double* vj = &v[size_t((j * n_heads + h) * head_dim)];
                for (int64_t d = 0; d < head_dim; ++d)
                    ot[d] += p * vj[d];
            }
        }
    }
    return out;
}

double gelu_tanh(double v) {
    constexpr double kA = 0.044715;
    constexpr double kS = 0.79788456080286535587989211986876;
    return 0.5 * v * (1.0 + std::tanh(kS * v * (1.0 + kA * v * v)));
}

Vec cpu_encode(const std::map<std::string, std::vector<float>>& w, const Shape& p,
               const am::vision::Preprocessed& image) {
    const auto& patch_embd = w.at("v.patch_embd.weight");
    const int64_t patch_w = image.grid.nx * p.merge;
    const int64_t patch_h = image.grid.ny * p.merge;
    const int64_t n_patch = patch_w * patch_h;
    const int64_t hidden = p.hidden;
    const int64_t n_in = 3 * p.patch * p.patch;

    // Patch embed, raster order, planar [3, H, W] input.
    Vec x(size_t(n_patch * hidden));
    for (int64_t t = 0; t < n_patch; ++t) {
        const int64_t py = t / patch_w, px = t % patch_w;
        for (int64_t o = 0; o < hidden; ++o) {
            double acc = 0.0;
            for (int64_t k = 0; k < n_in; ++k) {
                const int64_t kw = k % p.patch, kh = (k / p.patch) % p.patch, ic = k / (p.patch * p.patch);
                const double pix = image.data[size_t((ic * image.height + py * p.patch + kh) * image.width +
                                                     px * p.patch + kw)];
                acc += double(patch_embd[size_t(o * n_in + k)]) * pix;
            }
            x[size_t(t * hidden + o)] = acc;
        }
    }
    x = rms_norm(x, w.at("v.pre_ln.weight"), n_patch, hidden, p.eps);

    for (int64_t il = 0; il < p.blocks; ++il) {
        const auto n = [&](const char* part) { return "v.blk." + std::to_string(il) + "." + part; };
        const Vec norm1 = rms_norm(x, w.at(n("ln1.weight")), n_patch, hidden, p.eps);
        Vec q = matmul(w.at(n("attn_q.weight")), hidden, hidden, norm1, n_patch);
        Vec k = matmul(w.at(n("attn_k.weight")), hidden, hidden, norm1, n_patch);
        const Vec v = matmul(w.at(n("attn_v.weight")), hidden, hidden, norm1, n_patch);
        rope_2d(q, n_patch, p.heads, p.head_dim, patch_w, p.rope_theta);
        rope_2d(k, n_patch, p.heads, p.head_dim, patch_w, p.rope_theta);
        const Vec attn = attention(q, k, v, n_patch, p.heads, p.head_dim);
        const Vec o = matmul(w.at(n("attn_out.weight")), hidden, hidden, attn, n_patch);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] += o[i];

        const Vec norm2 = rms_norm(x, w.at(n("ln2.weight")), n_patch, hidden, p.eps);
        const Vec gate = matmul(w.at(n("ffn_gate.weight")), hidden, p.ffn, norm2, n_patch);
        const Vec up = matmul(w.at(n("ffn_up.weight")), hidden, p.ffn, norm2, n_patch);
        Vec act(gate.size());
        for (size_t i = 0; i < gate.size(); ++i)
            act[i] = (gate[i] / (1.0 + std::exp(-gate[i]))) * up[i];
        const Vec down = matmul(w.at(n("ffn_down.weight")), p.ffn, hidden, act, n_patch);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] += down[i];
    }

    Vec merged_in = rms_norm(x, w.at("mm.input_norm.weight"), n_patch, hidden, p.eps);
    const int64_t tokens = image.grid.nx * image.grid.ny;
    const int64_t merge2 = p.merge * p.merge;
    const int64_t merged_cols = hidden * merge2;
    Vec merged(size_t(tokens * merged_cols));
    const int64_t out_tx = patch_w / p.merge;
    for (int64_t ty = 0; ty < image.grid.ny; ++ty) {
        for (int64_t tx = 0; tx < out_tx; ++tx) {
            const int64_t i = ty * out_tx + tx;
            for (int64_t c = 0; c < hidden; ++c) {
                for (int64_t dy = 0; dy < p.merge; ++dy) {
                    for (int64_t dx = 0; dx < p.merge; ++dx) {
                        const int64_t row = (ty * p.merge + dy) * patch_w + (tx * p.merge + dx);
                        const int64_t col = c * merge2 + dy * p.merge + dx;
                        merged[size_t(i * merged_cols + col)] = merged_in[size_t(row * hidden + c)];
                    }
                }
            }
        }
    }
    Vec y = matmul(w.at("mm.patch_merger.weight"), merged_cols, hidden, merged, tokens);
    y = matmul(w.at("mm.1.weight"), hidden, p.projection, y, tokens);
    for (double& v : y)
        v = gelu_tanh(v);
    y = matmul(w.at("mm.2.weight"), p.projection, p.projection, y, tokens);
    return y;
}

am::vision::Preprocessed make_image(int nx, int ny, const Shape& p, uint64_t seed) {
    const int side = int(p.patch * p.merge);
    am::vision::Preprocessed img;
    img.grid = {nx, ny};
    img.width = nx * side;
    img.height = ny * side;
    img.data.resize(size_t(img.width) * size_t(img.height) * 3);
    uint64_t s = seed;
    for (float& v : img.data) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        v = float((s >> 40) & 0xffffff) / float(0x1000000) * 2.0f - 1.0f;
    }
    return img;
}

double rel_rms(const std::vector<float>& a, const Vec& b) {
    REQUIRE(a.size() == b.size());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

std::vector<float> download(const float* src, size_t n, const am::gpu::Stream& stream) {
    std::vector<float> out(n);
    am::gpu::copy_async(out.data(), src, n * sizeof(float), stream);
    stream.sync();
    return out;
}

bool have_two_p2p_gpus() {
    auto devs = am::gpu::list_devices();
    if (!devs || devs.value().size() < 2)
        return false;
    return am::gpu::can_access_peer(0, 1) && am::gpu::can_access_peer(1, 0);
}

} // namespace

TEST_CASE("the synthetic tiny Pixtral tower matches an fp64 CPU reference") {
    am::gpu::set_device(0);
    must(am::kernels::init());
    must(am::kernels::arch_init());
    TempDir dir;
    Shape p;
    const TinyProjector proj = write_tiny_projector(dir, p);
    const std::vector<std::string> paths{proj.main_path, proj.mmproj_path};
    const GgufModel gguf = must(GgufModel::open(paths));
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));

    am::nemochonk::vision::Model tower = must(am::nemochonk::vision::Model::load(gguf, 0));
    const auto& c = tower.config();
    CHECK(c.block_count == int(p.blocks));
    CHECK(c.hidden == int(p.hidden));
    CHECK(c.max_image_tokens() == 4);
    CHECK(tower.weight_bytes() > 0);
    CHECK(tower.workspace_bytes() > 0);
    const am::vision::PreprocessConfig pc = tower.preprocess_config();
    CHECK(pc.patch == int(p.patch));
    CHECK(pc.spatial_merge == int(p.merge));
    CHECK(pc.target_size_rule == am::vision::TargetSizeRule::LongestEdge);
    CHECK(pc.longest_edge == int(p.image_size));
    CHECK(pc.min_pixels == 0);
    CHECK(pc.max_pixels == 0);
    CHECK(pc.resize_filter == am::vision::ResizeFilter::FloatBicubic);
    CHECK(pc.mean == std::array<float, 3>{0.4f, 0.45f, 0.5f});
    CHECK(pc.std == std::array<float, 3>{0.2f, 0.25f, 0.3f});
    const am::vision::PromptSpec ps = tower.prompt_spec();
    CHECK(ps.layout == am::vision::PromptLayout::RowsBreakEnd);
    CHECK(ps.image_token == "[IMG]");
    CHECK(ps.break_token == "[IMG_BREAK]");
    CHECK(ps.end_token == "[IMG_END]");
    CHECK_FALSE(ps.mrope);

    for (const auto& [nx, ny, seed] : {std::tuple{1, 1, uint64_t(17)}, std::tuple{2, 2, uint64_t(29)}}) {
        CAPTURE(nx);
        CAPTURE(ny);
        const am::vision::Preprocessed img = make_image(nx, ny, p, seed);
        const float* dev = must(tower.encode(img, stream.get()));
        const size_t n = size_t(img.image_tokens()) * size_t(p.projection);
        const std::vector<float> got = download(dev, n, stream);
        const Vec want = cpu_encode(proj.weights, p, img);
        const double rms = rel_rms(got, want);
        std::printf("[nemochonk vision tiny] %dx%d grid: rel-RMS vs fp64 %.3e\n", nx, ny, rms);
        CHECK(rms <= 1e-2);
        // encode_image_copy returns the same rows and serializes the staging buffer.
        auto dst = must(am::gpu::DeviceBuffer::create(0, n * sizeof(float)));
        must(tower.encode_image_copy(img, static_cast<float*>(dst.data()), stream.get()));
        std::vector<float> copied(n);
        am::gpu::copy_async(copied.data(), dst.data(), n * sizeof(float), stream);
        stream.sync();
        CHECK(copied == got);
    }
}

TEST_CASE("the synthetic tiny Pixtral tower runs TP=2 and matches single-GPU") {
    if (!have_two_p2p_gpus())
        return;
    am::gpu::set_device(0);
    must(am::kernels::init());
    am::gpu::set_device(1);
    must(am::kernels::init());
    TempDir dir;
    Shape p;
    const TinyProjector proj = write_tiny_projector(dir, p);
    const std::vector<std::string> paths{proj.main_path, proj.mmproj_path};
    const GgufModel gguf = must(GgufModel::open(paths));
    const am::vision::Preprocessed img = make_image(2, 2, p, 41);
    const size_t n = size_t(img.image_tokens()) * size_t(p.projection);

    am::gpu::Stream s0 = must(am::gpu::Stream::create(0));
    am::gpu::Stream s1 = must(am::gpu::Stream::create(1));
    // Test thread-local current device: load rank 0 on device 0 and rank 1 on device 1.
    am::gpu::set_device(0);
    am::nemochonk::vision::Model single = must(am::nemochonk::vision::Model::load(gguf, 0, 0, 1));
    const size_t single_vram = single.vram_bytes();
    const std::vector<float> ref = download(must(single.encode(img, s0.get())), n, s0);

    const std::array<int, 2> devs = {0, 1};
    am::TpComm comm = must(am::TpComm::create(devs));
    am::gpu::set_device(0);
    am::nemochonk::vision::Model r0 = must(am::nemochonk::vision::Model::load(gguf, 0, 0, 2));
    am::gpu::set_device(1);
    am::nemochonk::vision::Model r1 = must(am::nemochonk::vision::Model::load(gguf, 1, 1, 2));
    CHECK(r0.vram_bytes() < single_vram);
    CHECK(r1.vram_bytes() < single_vram);

    std::vector<float> got0(n), got1(n);
    am::Status rank1_status;
    am::gpu::set_device(0);
    std::thread worker([&] {
        am::gpu::set_device(1);
        auto res = r1.encode(img, s1.get(), &comm);
        if (!res) {
            rank1_status = res.error();
            return;
        }
        am::gpu::copy_async(got1.data(), res.value(), n * sizeof(float), s1);
        s1.sync();
    });
    const float* out0 = must(r0.encode(img, s0.get(), &comm));
    am::gpu::copy_async(got0.data(), out0, n * sizeof(float), s0);
    s0.sync();
    worker.join();
    REQUIRE(rank1_status.ok());
    CHECK(std::memcmp(got0.data(), got1.data(), n * sizeof(float)) == 0);
    const double rms = rel_rms(got0, Vec(ref.begin(), ref.end()));
    std::printf("[nemochonk vision tiny] TP=2 vs TP=1 rel-RMS %.3e\n", rms);
    CHECK(rms <= 2e-3);

    // encode_image_copy (the engine's path) serializes the per-rank pinned staging and copies the TP result;
    // both ranks must drive its all-reduces concurrently.
    auto dst0 = must(am::gpu::DeviceBuffer::create(0, n * sizeof(float)));
    auto dst1 = must(am::gpu::DeviceBuffer::create(1, n * sizeof(float)));
    std::vector<float> cp0(n), cp1(n);
    std::thread copy_worker([&] {
        am::gpu::set_device(1);
        auto res = r1.encode_image_copy(img, static_cast<float*>(dst1.data()), s1.get(), &comm);
        if (!res) {
            rank1_status = res.error();
            return;
        }
        am::gpu::copy_async(cp1.data(), dst1.data(), n * sizeof(float), s1);
        s1.sync();
    });
    am::gpu::set_device(0);
    const float* cp = must(r0.encode_image_copy(img, static_cast<float*>(dst0.data()), s0.get(), &comm));
    REQUIRE(cp == dst0.data());
    am::gpu::copy_async(cp0.data(), dst0.data(), n * sizeof(float), s0);
    s0.sync();
    copy_worker.join();
    REQUIRE(rank1_status.ok());
    CHECK(std::memcmp(cp0.data(), cp1.data(), n * sizeof(float)) == 0);
    CHECK(rel_rms(cp0, Vec(ref.begin(), ref.end())) <= 2e-3);
}
