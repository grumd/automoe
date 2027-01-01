// Synthetic Hy4.1-flash vision-tower and multimodal GPU tests:
// - Tiny 2-block, 4-head (head_dim=72, hidden=288) mmproj with Conv2d projector + image_newline, tested across square
//   and non-square aspect ratios (both fused and split QKV + optional pre_ln/post_ln) against an FP64 CPU reference.
// - TP=1 vs TP=2 vision parity when 2 P2P GPUs are available.
// - Text+image forward in HyV4Flash verifying mmproj attachment, image embedding splice before ihc_init, Engram
//   dead-cell masking on image tokens (zero delta on image cells, non-zero on text cells), and 4-tuple pool_pos M-RoPE.

#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/gguf_writer.h"
#include "../support/ram_budget.h"
#include "base/cpu.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/arch/arch.h"
#include "kernels/arch/vision.h"
#include "kernels/kernels.h"
#include "model/hy_v4_flash/hy_v4_flash.h"
#include "model/hy_v4_flash/vision/vision.h"
#include "runtime/kv_pool.h"
#include "runtime/moe.h"
#include "runtime/tp_comm.h"
#include "tiny_hy_v4_flash.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <doctest.h>
#include <fstream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

using am::GgufModel;
using am::GgufType;
using am::QuantType;
using am::test::GgufWriter;
using am::test::must;
using am::test::TempDir;

namespace {

struct VisionShape {
    int64_t patch = 2;
    int64_t merge = 2;
    int64_t heads = 4;
    int64_t head_dim = 72;
    int64_t hidden = 288; // heads * head_dim
    int64_t ffn = 512;
    int64_t blocks = 2;
    int64_t n_grid = 4;
    int64_t oc_mid = 128;
    int64_t projection = 64; // matches tiny_hy_v4_flash.h E = 64
    int64_t min_pixels = 16;
    int64_t max_pixels = 1024;
    float eps = 1e-6f;
    bool fused_qkv = true;
    bool with_pre_post_ln = false;
};

struct TinyMmproj {
    std::map<std::string, std::vector<float>> weights;
    std::string mmproj_path;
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
        const float u = float((s >> 40) & 0xffffff) / float(0x1000000) * 2.0f - 1.0f;
        v[i] = is_norm ? (1.0f + 0.05f * u) : (0.04f * u);
    }
    return v;
}

std::map<std::string, std::vector<float>> make_tiny_mmproj_weights(const VisionShape& p) {
    std::map<std::string, std::vector<float>> w;
    const auto add = [&](const std::string& name, const std::vector<int64_t>& ne, bool is_norm) {
        size_t n = 1;
        for (int64_t d : ne)
            n *= size_t(d);
        w[name] = make_weights(name, n, is_norm);
    };
    add("v.patch_embd.weight", {p.patch, p.patch, 3, p.hidden}, false);
    add("v.patch_embd.bias", {p.hidden}, false);
    add("v.position_embd.weight", {p.hidden, p.n_grid * p.n_grid}, false);
    if (p.with_pre_post_ln) {
        add("v.pre_ln.weight", {p.hidden}, true);
        add("v.pre_ln.bias", {p.hidden}, false);
        add("v.post_ln.weight", {p.hidden}, true);
        add("v.post_ln.bias", {p.hidden}, false);
    }
    for (int64_t il = 0; il < p.blocks; ++il) {
        const auto n = [&](const char* part) { return "v.blk." + std::to_string(il) + "." + part; };
        add(n("ln1.weight"), {p.hidden}, true);
        add(n("ln1.bias"), {p.hidden}, false);
        add(n("ln2.weight"), {p.hidden}, true);
        add(n("ln2.bias"), {p.hidden}, false);
        if (p.fused_qkv) {
            add(n("attn_qkv.weight"), {p.hidden, 3 * p.hidden}, false);
            add(n("attn_qkv.bias"), {3 * p.hidden}, false);
        } else {
            add(n("attn_q.weight"), {p.hidden, p.hidden}, false);
            add(n("attn_q.bias"), {p.hidden}, false);
            add(n("attn_k.weight"), {p.hidden, p.hidden}, false);
            add(n("attn_k.bias"), {p.hidden}, false);
            add(n("attn_v.weight"), {p.hidden, p.hidden}, false);
            add(n("attn_v.bias"), {p.hidden}, false);
        }
        add(n("attn_out.weight"), {p.hidden, p.hidden}, false);
        add(n("attn_out.bias"), {p.hidden}, false);
        add(n("ffn_up.weight"), {p.hidden, p.ffn}, false);
        add(n("ffn_up.bias"), {p.ffn}, false);
        add(n("ffn_down.weight"), {p.ffn, p.hidden}, false);
        add(n("ffn_down.bias"), {p.hidden}, false);
    }
    add("mm.pre_norm.weight", {p.hidden}, true);
    add("mm.0.weight", {p.merge, p.merge, p.hidden, p.oc_mid}, false);
    add("mm.0.bias", {p.oc_mid}, false);
    add("mm.2.weight", {1, 1, p.oc_mid, p.projection}, false);
    add("mm.2.bias", {p.projection}, false);
    add("v.image_newline", {p.projection}, false);
    return w;
}

TinyMmproj write_tiny_mmproj(const TempDir& dir, const VisionShape& p, const std::string& filename = "mmproj.gguf") {
    TinyMmproj out;
    out.weights = make_tiny_mmproj_weights(p);
    GgufWriter w;
    w.str("general.architecture", "clip");
    w.str("general.type", "mmproj");
    w.scalar<uint8_t>("clip.has_vision_encoder", GgufType::Bool, 1);
    w.str("clip.projector_type", "hy_v4_flash");
    w.u32("clip.vision.block_count", uint32_t(p.blocks));
    w.u32("clip.vision.embedding_length", uint32_t(p.hidden));
    w.u32("clip.vision.feed_forward_length", uint32_t(p.ffn));
    w.u32("clip.vision.attention.head_count", uint32_t(p.heads));
    w.u32("clip.vision.patch_size", uint32_t(p.patch));
    w.u32("clip.vision.spatial_merge_size", uint32_t(p.merge));
    w.u32("clip.vision.image_min_pixels", uint32_t(p.min_pixels));
    w.u32("clip.vision.image_max_pixels", uint32_t(p.max_pixels));
    w.scalar<float>("clip.vision.attention.layer_norm_epsilon", GgufType::F32, p.eps);
    w.array<float>("clip.vision.image_mean", GgufType::F32, {0.5f, 0.5f, 0.5f});
    w.array<float>("clip.vision.image_std", GgufType::F32, {0.5f, 0.5f, 0.5f});
    w.u32("clip.vision.projection_dim", uint32_t(p.projection));

    const auto ne_of = [&](const std::string& name) -> std::vector<int64_t> {
        if (name == "v.patch_embd.weight")
            return {p.patch, p.patch, 3, p.hidden};
        if (name == "v.patch_embd.bias" || name == "v.pre_ln.weight" || name == "v.pre_ln.bias" ||
            name == "v.post_ln.weight" || name == "v.post_ln.bias" || name == "mm.pre_norm.weight")
            return {p.hidden};
        if (name == "v.position_embd.weight")
            return {p.hidden, p.n_grid * p.n_grid};
        if (name == "mm.0.weight")
            return {p.merge, p.merge, p.hidden, p.oc_mid};
        if (name == "mm.0.bias")
            return {p.oc_mid};
        if (name == "mm.2.weight")
            return {1, 1, p.oc_mid, p.projection};
        if (name == "mm.2.bias" || name == "v.image_newline")
            return {p.projection};
        if (name.starts_with("v.blk.")) {
            if (name.ends_with("ln1.weight") || name.ends_with("ln1.bias") || name.ends_with("ln2.weight") ||
                name.ends_with("ln2.bias") || name.ends_with("attn_out.bias") || name.ends_with("ffn_down.bias") ||
                name.ends_with("attn_q.bias") || name.ends_with("attn_k.bias") || name.ends_with("attn_v.bias"))
                return {p.hidden};
            if (name.ends_with("attn_qkv.weight"))
                return {p.hidden, 3 * p.hidden};
            if (name.ends_with("attn_qkv.bias"))
                return {3 * p.hidden};
            if (name.ends_with("attn_q.weight") || name.ends_with("attn_k.weight") || name.ends_with("attn_v.weight") ||
                name.ends_with("attn_out.weight"))
                return {p.hidden, p.hidden};
            if (name.ends_with("ffn_up.weight"))
                return {p.hidden, p.ffn};
            if (name.ends_with("ffn_up.bias"))
                return {p.ffn};
            if (name.ends_with("ffn_down.weight"))
                return {p.ffn, p.hidden};
        }
        FAIL("unknown synthetic mmproj tensor: ", name);
        return {};
    };
    for (const auto& [name, vals] : out.weights) {
        (void)vals;
        w.tensor(name, QuantType::F32, ne_of(name));
    }

    out.mmproj_path = dir.file(filename);
    std::vector<std::byte> buf = w.bytes();
    {
        std::ofstream f(out.mmproj_path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    }
    const std::vector<std::string> paths{out.mmproj_path};
    const GgufModel opened = must(GgufModel::open(paths));
    for (const am::TensorInfo& t : opened.tensors()) {
        REQUIRE(t.type == QuantType::F32);
        const auto it = out.weights.find(t.name);
        REQUIRE(it != out.weights.end());
        REQUIRE(it->second.size() * sizeof(float) == t.bytes);
        std::memcpy(buf.data() + t.file_offset, it->second.data(), t.bytes);
    }
    std::ofstream f(out.mmproj_path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
    return out;
}

am::vision::Preprocessed make_preprocessed(const VisionShape& p, int ow, int oh) {
    const int side = int(p.patch * p.merge);
    am::vision::Preprocessed img;
    img.width = ow * side;
    img.height = oh * side;
    img.grid = {ow + 1, oh};
    img.data.resize(size_t(img.width) * size_t(img.height) * 3);
    for (size_t i = 0; i < img.data.size(); ++i)
        img.data[i] = std::sin(float(i) * 0.13f + 0.25f);
    return img;
}

// FP64 CPU reference implementation of the Hy4.1-flash SigLIP2 + Conv2d projector + image_newline forward pass.
std::vector<double> cpu_ref_encode(const VisionShape& p, const std::map<std::string, std::vector<float>>& w,
                                   const am::vision::Preprocessed& img) {
    const auto& get = [&](const std::string& name) -> const std::vector<float>& {
        const auto it = w.find(name);
        REQUIRE_MESSAGE(it != w.end(), "missing weight ", name);
        return it->second;
    };
    const int64_t side = p.patch * p.merge;
    const int64_t ow = img.width / side;
    const int64_t oh = img.height / side;
    const int64_t pw = ow * p.merge;
    const int64_t ph = oh * p.merge;
    const int64_t n_patch = pw * ph;
    const int64_t H = p.hidden;
    const int64_t patch_in = 3 * p.patch * p.patch;

    // 1. Patch embed
    std::vector<double> x(size_t(n_patch * H), 0.0);
    const auto& pw_w = get("v.patch_embd.weight");
    const auto& pw_b = get("v.patch_embd.bias");
    const int64_t plane = int64_t(img.width) * img.height;
    for (int64_t py = 0; py < ph; ++py) {
        for (int64_t px = 0; px < pw; ++px) {
            const int64_t tok = py * pw + px;
            for (int64_t o = 0; o < H; ++o) {
                double acc = double(pw_b[size_t(o)]);
                for (int64_t ic = 0; ic < 3; ++ic) {
                    for (int64_t kh = 0; kh < p.patch; ++kh) {
                        for (int64_t kw = 0; kw < p.patch; ++kw) {
                            const int64_t k = (ic * p.patch + kh) * p.patch + kw;
                            const float pix =
                                img.data[size_t(ic * plane + (py * p.patch + kh) * img.width + (px * p.patch + kw))];
                            acc += double(pix) * double(pw_w[size_t(o * patch_in + k)]);
                        }
                    }
                }
                x[size_t(tok * H + o)] = acc;
            }
        }
    }

    // 2. Position embed resize (align_corners=false, sf = (out + 0.1) / n_grid) + add
    const auto& pos_tbl = get("v.position_embd.weight");
    const double sx = (double(pw) + 0.1) / double(p.n_grid);
    const double sy = (double(ph) + 0.1) / double(p.n_grid);
    for (int64_t y = 0; y < ph; ++y) {
        const double fy = (double(y) + 0.5) / sy - 0.5;
        const int64_t y0 = std::clamp<int64_t>(int64_t(std::floor(fy)), 0, p.n_grid - 1);
        const int64_t y1 = std::clamp<int64_t>(y0 + 1, 0, p.n_grid - 1);
        const double wy1 = std::clamp(fy - double(y0), 0.0, 1.0);
        const double wy0 = 1.0 - wy1;
        for (int64_t xx = 0; xx < pw; ++xx) {
            const double fx = (double(xx) + 0.5) / sx - 0.5;
            const int64_t x0 = std::clamp<int64_t>(int64_t(std::floor(fx)), 0, p.n_grid - 1);
            const int64_t x1 = std::clamp<int64_t>(x0 + 1, 0, p.n_grid - 1);
            const double wx1 = std::clamp(fx - double(x0), 0.0, 1.0);
            const double wx0 = 1.0 - wx1;
            const int64_t tok = y * pw + xx;
            for (int64_t c = 0; c < H; ++c) {
                const double v00 = double(pos_tbl[size_t((y0 * p.n_grid + x0) * H + c)]);
                const double v01 = double(pos_tbl[size_t((y0 * p.n_grid + x1) * H + c)]);
                const double v10 = double(pos_tbl[size_t((y1 * p.n_grid + x0) * H + c)]);
                const double v11 = double(pos_tbl[size_t((y1 * p.n_grid + x1) * H + c)]);
                x[size_t(tok * H + c)] += wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
            }
        }
    }

    const auto layer_norm = [&](const std::vector<double>& in, const std::vector<float>& wt,
                                const std::vector<float>& bi, int64_t rows, int64_t cols) {
        std::vector<double> out(size_t(rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
            double mean = 0.0;
            for (int64_t c = 0; c < cols; ++c)
                mean += in[size_t(r * cols + c)];
            mean /= double(cols);
            double var = 0.0;
            for (int64_t c = 0; c < cols; ++c) {
                const double d = in[size_t(r * cols + c)] - mean;
                var += d * d;
            }
            const double inv = 1.0 / std::sqrt(var / double(cols) + double(p.eps));
            for (int64_t c = 0; c < cols; ++c)
                out[size_t(r * cols + c)] =
                    (in[size_t(r * cols + c)] - mean) * inv * double(wt[size_t(c)]) + double(bi[size_t(c)]);
        }
        return out;
    };

    const auto matmul_bias = [&](const std::vector<double>& in, const std::vector<float>& wt,
                                 const std::vector<float>* bi, int64_t rows, int64_t n_in, int64_t n_out,
                                 int64_t wt_row_off = 0, int64_t bi_off = 0) {
        std::vector<double> out(size_t(rows * n_out), 0.0);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t o = 0; o < n_out; ++o) {
                double acc = bi != nullptr ? double((*bi)[size_t(bi_off + o)]) : 0.0;
                for (int64_t k = 0; k < n_in; ++k)
                    acc += in[size_t(r * n_in + k)] * double(wt[size_t((wt_row_off + o) * n_in + k)]);
                out[size_t(r * n_out + o)] = acc;
            }
        }
        return out;
    };

    if (p.with_pre_post_ln)
        x = layer_norm(x, get("v.pre_ln.weight"), get("v.pre_ln.bias"), n_patch, H);

    // 3. ViT blocks
    const double scale = 1.0 / std::sqrt(double(p.head_dim));
    for (int64_t il = 0; il < p.blocks; ++il) {
        const auto n = [&](const char* part) { return "v.blk." + std::to_string(il) + "." + part; };
        const std::vector<double> ln1 = layer_norm(x, get(n("ln1.weight")), get(n("ln1.bias")), n_patch, H);
        std::vector<double> q, k, v;
        if (p.fused_qkv) {
            const auto& qw = get(n("attn_qkv.weight"));
            const auto& qb = get(n("attn_qkv.bias"));
            q = matmul_bias(ln1, qw, &qb, n_patch, H, H, 0, 0);
            k = matmul_bias(ln1, qw, &qb, n_patch, H, H, H, H);
            v = matmul_bias(ln1, qw, &qb, n_patch, H, H, 2 * H, 2 * H);
        } else {
            q = matmul_bias(ln1, get(n("attn_q.weight")), &get(n("attn_q.bias")), n_patch, H, H);
            k = matmul_bias(ln1, get(n("attn_k.weight")), &get(n("attn_k.bias")), n_patch, H, H);
            v = matmul_bias(ln1, get(n("attn_v.weight")), &get(n("attn_v.bias")), n_patch, H, H);
        }

        std::vector<double> attn(size_t(n_patch * H), 0.0);
        for (int64_t h = 0; h < p.heads; ++h) {
            for (int64_t tq = 0; tq < n_patch; ++tq) {
                std::vector<double> scores(static_cast<size_t>(n_patch), 0.0);
                double m = -1e300;
                for (int64_t tk = 0; tk < n_patch; ++tk) {
                    double dot = 0.0;
                    for (int64_t d = 0; d < p.head_dim; ++d)
                        dot += q[size_t(tq * H + h * p.head_dim + d)] * k[size_t(tk * H + h * p.head_dim + d)];
                    scores[size_t(tk)] = dot * scale;
                    m = std::max(m, scores[size_t(tk)]);
                }
                double sum = 0.0;
                for (double& s : scores) {
                    s = std::exp(s - m);
                    sum += s;
                }
                for (int64_t d = 0; d < p.head_dim; ++d) {
                    double acc = 0.0;
                    for (int64_t tk = 0; tk < n_patch; ++tk)
                        acc += (scores[size_t(tk)] / sum) * v[size_t(tk * H + h * p.head_dim + d)];
                    attn[size_t(tq * H + h * p.head_dim + d)] = acc;
                }
            }
        }
        const std::vector<double> ao =
            matmul_bias(attn, get(n("attn_out.weight")), &get(n("attn_out.bias")), n_patch, H, H);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] += ao[i];

        const std::vector<double> ln2 = layer_norm(x, get(n("ln2.weight")), get(n("ln2.bias")), n_patch, H);
        std::vector<double> up = matmul_bias(ln2, get(n("ffn_up.weight")), &get(n("ffn_up.bias")), n_patch, H, p.ffn);
        constexpr double kSqrt2OverPi = 0.79788456080286535588;
        for (double& u : up)
            u = 0.5 * u * (1.0 + std::tanh(kSqrt2OverPi * (u + 0.044715 * u * u * u)));
        const std::vector<double> dn =
            matmul_bias(up, get(n("ffn_down.weight")), &get(n("ffn_down.bias")), n_patch, p.ffn, H);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] += dn[i];
    }

    if (p.with_pre_post_ln)
        x = layer_norm(x, get("v.post_ln.weight"), get("v.post_ln.bias"), n_patch, H);

    // 4. Projector: RMSNorm -> 2x2 gather -> mm.0 + bias -> erf GELU -> mm.2 + bias -> append image_newline
    const auto& pre_norm = get("mm.pre_norm.weight");
    std::vector<double> normed(x.size());
    for (int64_t r = 0; r < n_patch; ++r) {
        double ss = 0.0;
        for (int64_t c = 0; c < H; ++c)
            ss += x[size_t(r * H + c)] * x[size_t(r * H + c)];
        const double inv = 1.0 / std::sqrt(ss / double(H) + double(p.eps));
        for (int64_t c = 0; c < H; ++c)
            normed[size_t(r * H + c)] = x[size_t(r * H + c)] * inv * double(pre_norm[size_t(c)]);
    }

    const int64_t n_merged = ow * oh;
    const int64_t m2 = p.merge * p.merge;
    std::vector<double> gathered(size_t(n_merged * H * m2));
    for (int64_t oy = 0; oy < oh; ++oy) {
        for (int64_t ox = 0; ox < ow; ++ox) {
            const int64_t out_row = oy * ow + ox;
            for (int64_t c = 0; c < H; ++c) {
                for (int64_t dy = 0; dy < p.merge; ++dy) {
                    for (int64_t dx = 0; dx < p.merge; ++dx) {
                        const int64_t src_row = (oy * p.merge + dy) * pw + (ox * p.merge + dx);
                        gathered[size_t(out_row * (H * m2) + c * m2 + dy * p.merge + dx)] =
                            normed[size_t(src_row * H + c)];
                    }
                }
            }
        }
    }

    std::vector<double> mid = matmul_bias(gathered, get("mm.0.weight"), &get("mm.0.bias"), n_merged, H * m2, p.oc_mid);
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    for (double& v : mid)
        v = 0.5 * v * (1.0 + std::erf(v * kInvSqrt2));
    const std::vector<double> proj =
        matmul_bias(mid, get("mm.2.weight"), &get("mm.2.bias"), n_merged, p.oc_mid, p.projection);

    const auto& nl = get("v.image_newline");
    std::vector<double> out(size_t((ow + 1) * oh * p.projection));
    for (int64_t oy = 0; oy < oh; ++oy) {
        for (int64_t ox = 0; ox < ow; ++ox) {
            for (int64_t d = 0; d < p.projection; ++d)
                out[size_t((oy * (ow + 1) + ox) * p.projection + d)] = proj[size_t((oy * ow + ox) * p.projection + d)];
        }
        for (int64_t d = 0; d < p.projection; ++d)
            out[size_t((oy * (ow + 1) + ow) * p.projection + d)] = double(nl[size_t(d)]);
    }
    return out;
}

std::pair<double, double> compare_ref(const std::vector<float>& got, const std::vector<double>& ref) {
    REQUIRE(got.size() == ref.size());
    double d2 = 0.0, r2 = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        REQUIRE(std::isfinite(got[i]));
        const double d = std::abs(double(got[i]) - ref[i]);
        d2 += d * d;
        r2 += ref[i] * ref[i];
        max_abs = std::max(max_abs, d);
    }
    const double rel = r2 > 0.0 ? std::sqrt(d2) / std::sqrt(r2) : std::sqrt(d2);
    return {rel, max_abs};
}

} // namespace

TEST_CASE("hy_v4_flash vision encoder matches fp64 cpu reference across aspect ratios and qkv layouts") {
    const auto devs = am::gpu::list_devices();
    if (!devs || devs.value().empty()) {
        MESSAGE("[SKIP] no CUDA GPU available");
        return;
    }
    am::gpu::set_device(0);
    must(am::kernels::init());
    must(am::kernels::arch_init());
    if (!am::kernels::vision_tc_supported()) {
        MESSAGE("[SKIP] SM 8.0+ required for tensor-core vision attention");
        return;
    }

    TempDir dir;
    const std::string main_path = am::test::write_tiny_hy_v4_flash(dir);

    for (const bool fused : {true, false}) {
        VisionShape shape;
        shape.fused_qkv = fused;
        shape.with_pre_post_ln = !fused;
        const TinyMmproj mm = write_tiny_mmproj(dir, shape, fused ? "mmproj_fused.gguf" : "mmproj_split.gguf");
        const std::vector<std::string> paths{main_path, mm.mmproj_path};
        const GgufModel gguf = must(GgufModel::open(paths));
        am::hy_v4_flash::vision::Model vis = must(am::hy_v4_flash::vision::Model::load(gguf, 0));

        const am::vision::PreprocessConfig pc = vis.preprocess_config();
        CHECK(pc.patch == shape.patch);
        CHECK(pc.spatial_merge == shape.merge);
        CHECK(pc.extra_cols_per_row == 1);
        const am::vision::PromptSpec ps = vis.prompt_spec();
        CHECK(ps.layout == am::vision::PromptLayout::StartPadsEnd);
        CHECK(ps.start_token == "<\xef\xbd\x9c"
                                "hy_image\xe2\x96\x81start:opensource\xef\xbd\x9c>");
        CHECK(ps.image_token == "<\xef\xbd\x9c"
                                "hy_image\xe2\x96\x81pad:opensource\xef\xbd\x9c>");
        CHECK(ps.end_token == "<\xef\xbd\x9c"
                              "hy_image\xe2\x96\x81"
                              "end:opensource\xef\xbd\x9c>");
        CHECK(ps.mrope);

        const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
        for (const auto& [ow, oh] : std::array<std::pair<int, int>, 3>{{{2, 2}, {3, 2}, {2, 3}}}) {
            const am::vision::Preprocessed img = make_preprocessed(shape, ow, oh);
            REQUIRE(img.image_tokens() == (ow + 1) * oh);
            const float* dev = must(vis.encode_preprocessed(img, stream.get()));
            std::vector<float> got(size_t(img.image_tokens()) * size_t(shape.projection));
            am::gpu::copy_async(got.data(), dev, got.size() * sizeof(float), stream.get());
            stream.sync();

            const std::vector<double> ref = cpu_ref_encode(shape, mm.weights, img);
            const auto [rel, max_abs] = compare_ref(got, ref);
            CHECK(rel < 2e-3);
            CHECK(max_abs < 5e-3);
        }
    }
}

TEST_CASE("hy_v4_flash vision encoder TP=1 vs TP=2 parity") {
    const auto devs = am::gpu::list_devices();
    if (!devs || devs.value().size() < 2 || !am::gpu::can_access_peer(0, 1) || !am::gpu::can_access_peer(1, 0)) {
        MESSAGE("[SKIP] need 2 P2P GPUs for TP=2 vision parity");
        return;
    }
    am::gpu::set_device(0);
    must(am::kernels::init());
    must(am::kernels::arch_init());
    if (!am::kernels::vision_tc_supported()) {
        MESSAGE("[SKIP] SM 8.0+ required for tensor-core vision attention");
        return;
    }

    TempDir dir;
    const std::string main_path = am::test::write_tiny_hy_v4_flash(dir);
    VisionShape shape;
    shape.fused_qkv = true;
    const TinyMmproj mm = write_tiny_mmproj(dir, shape);
    const std::vector<std::string> paths{main_path, mm.mmproj_path};
    const GgufModel gguf = must(GgufModel::open(paths));

    am::hy_v4_flash::vision::Model tp1 = must(am::hy_v4_flash::vision::Model::load(gguf, 0, 0, 1));
    am::hy_v4_flash::vision::Model r0 = must(am::hy_v4_flash::vision::Model::load(gguf, 0, 0, 2));
    am::hy_v4_flash::vision::Model r1 = must(am::hy_v4_flash::vision::Model::load(gguf, 1, 1, 2));

    const am::vision::Preprocessed img = make_preprocessed(shape, 3, 2);
    const size_t n_elems = size_t(img.image_tokens()) * size_t(shape.projection);

    const am::gpu::Stream s0 = must(am::gpu::Stream::create(0));
    const am::gpu::Stream s1 = must(am::gpu::Stream::create(1));
    const float* dev_ref = must(tp1.encode_preprocessed(img, s0.get()));
    std::vector<float> ref(n_elems);
    am::gpu::copy_async(ref.data(), dev_ref, n_elems * sizeof(float), s0.get());
    s0.sync();

    const std::array<int, 2> tp_devs{0, 1};
    am::TpComm tp = must(am::TpComm::create(tp_devs, {.stage_elems = 1 << 20}));
    const float* out0 = nullptr;
    const float* out1 = nullptr;
    std::thread t0([&] {
        am::gpu::set_device(0);
        out0 = must(r0.encode_preprocessed(img, s0.get(), &tp));
        s0.sync();
    });
    std::thread t1([&] {
        am::gpu::set_device(1);
        out1 = must(r1.encode_preprocessed(img, s1.get(), &tp));
        s1.sync();
    });
    t0.join();
    t1.join();

    std::vector<float> got0(n_elems), got1(n_elems);
    am::gpu::set_device(0);
    am::gpu::copy_async(got0.data(), out0, n_elems * sizeof(float), s0.get());
    s0.sync();
    am::gpu::set_device(1);
    am::gpu::copy_async(got1.data(), out1, n_elems * sizeof(float), s1.get());
    s1.sync();

    for (size_t i = 0; i < n_elems; ++i) {
        CHECK(std::abs(got0[i] - ref[i]) < 5e-5f);
        CHECK(std::abs(got1[i] - got0[i]) < 1e-6f);
    }
}

TEST_CASE("hy_v4_flash multimodal forward splices image embeddings, masks engram dead cells, and runs 4-tuple mrope") {
    const auto devs = am::gpu::list_devices();
    if (!devs || devs.value().empty()) {
        MESSAGE("[SKIP] no CUDA GPU available");
        return;
    }
    am::gpu::set_device(0);
    must(am::kernels::init());
    must(am::kernels::arch_init());
    if (!am::kernels::vision_tc_supported()) {
        MESSAGE("[SKIP] SM 8.0+ required for tensor-core vision attention");
        return;
    }

    TempDir dir;
    const std::string main_path = am::test::write_tiny_hy_v4_flash(dir);
    VisionShape shape;
    const TinyMmproj mm = write_tiny_mmproj(dir, shape);
    const std::vector<std::string> paths{main_path, mm.mmproj_path};
    const GgufModel gguf = must(GgufModel::open(paths));

    constexpr int kPageTokens = 64;
    am::HyV4Flash model = must(am::HyV4Flash::load(gguf, 0, kPageTokens, am::KvType::F16));
    REQUIRE(model.vision() != nullptr);
    CHECK(model.vision_max_image_tokens() ==
          size_t(shape.max_pixels / (shape.patch * shape.merge * shape.patch * shape.merge) * 2));

    // Preprocess a synthetic 12x8 RGB image -> ow=3, oh=2 -> grid 4x2 = 8 image tokens.
    am::vision::Image raw_img;
    raw_img.width = 12;
    raw_img.height = 8;
    raw_img.rgb8.resize(size_t(raw_img.width * raw_img.height * 3));
    for (size_t i = 0; i < raw_img.rgb8.size(); ++i)
        raw_img.rgb8[i] = uint8_t((i * 37 + 13) % 256);
    const am::vision::Preprocessed pre = must(am::vision::preprocess(raw_img, model.vision()->preprocess_config()));
    REQUIRE(pre.grid.nx == 4);
    REQUIRE(pre.grid.ny == 2);
    REQUIRE(pre.image_tokens() == 8);

    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));
    const int64_t E = model.config().n_embd;
    const am::gpu::DeviceBuffer img_buf =
        must(am::gpu::DeviceBuffer::create(0, size_t(pre.image_tokens()) * size_t(E) * sizeof(float)));
    must(model.encode_image_copy(pre, static_cast<float*>(img_buf.data()), stream.get()));

    std::vector<float> expected_img(size_t(pre.image_tokens()) * size_t(E));
    am::gpu::copy_async(expected_img.data(), img_buf.data(), expected_img.size() * sizeof(float), stream.get());
    stream.sync();

    // Prompt: 2 text tokens + 8 image tokens (using non-dead token id 5 to prove is_embd masks Engram!) + 4 text tokens
    // Total = 14 tokens (>= 3 pools with indexer_kpool = 4) exercising 4-tuple pool_pos M-RoPE.
    const std::vector<int32_t> tokens = {1, 2, 5, 5, 5, 5, 5, 5, 5, 5, 3, 4, 6, 7};
    const std::vector<int32_t> img_cells = {2, 3, 4, 5, 6, 7, 8, 9};
    std::vector<int32_t> pos_flat;
    std::vector<std::array<int32_t, 4>> pos4;
    const auto push_pos = [&](int32_t t, int32_t y, int32_t x) {
        pos_flat.insert(pos_flat.end(), {t, y, x, 0});
        pos4.push_back({t, y, x, 0});
    };
    push_pos(0, 0, 0);
    push_pos(1, 1, 1);
    for (int row = 0; row < pre.grid.ny; ++row)
        for (int col = 0; col < pre.grid.nx; ++col)
            push_pos(2, 2 + row, 2 + col);
    const int32_t after = 2 + std::max(pre.grid.nx, pre.grid.ny);
    for (int k = 0; k < 4; ++k)
        push_pos(after + k, after + k, after + k);

    am::ExpertStore store =
        must(am::ExpertStore::load(model.moe_layers(), am::detect_cpu(), am::test::default_ram_budget()));
    const size_t cache = am::MoeExecutor::cache_floor_bytes(store);
    am::MoeExecutor moe = must(am::MoeExecutor::create(store, 0, 32, cache));
    std::vector<am::KvPool> kv_pools;
    for (const am::KvGeometry& g : model.spec().kv)
        kv_pools.push_back(must(am::KvPool::create(0, g, 4)));
    must(model.reserve(
        {.max_tokens = 32, .max_seqs = 1, .max_context = 64, .max_logit_rows = 32, .page_tokens = kPageTokens}));

    const std::vector<int32_t> pg0 = {kv_pools[0].allocate()};
    const std::vector<int32_t> pg1 = {kv_pools[1].allocate()};
    const std::array<std::span<const int32_t>, 2> tables{pg0, pg1};
    const am::SequenceView seq_view{
        .id = 1, .tokens = tokens, .prompt_positions = pos4, .n_prompt = int64_t(tokens.size()), .gen_pos0 = after + 4};
    am::ImageSlice img_slice;
    img_slice.cells = img_cells;
    img_slice.embeddings[0] = static_cast<const float*>(img_buf.data());
    const std::array<am::ImageSlice, 1> img_slices{img_slice};

    am::SeqSlice sl;
    sl.state_slot = 0;
    sl.first_token = 0;
    sl.n_tokens = int(tokens.size());
    sl.start_pos = 0;
    sl.start_tok = 0;
    sl.kv_pages = tables;
    sl.seq = &seq_view;
    sl.positions = pos_flat;
    sl.images = img_slices;

    am::StepPlan plan;
    plan.tokens = tokens;
    plan.all_logits = true;
    plan.seqs = {sl};

    const am::ModelRuntime rt{.moe = &moe, .kv = kv_pools, .states = nullptr, .step_seq = 0};
    const std::string dump_dir = dir.file("dump");
    const float* logits_dev = must(model.forward(plan, rt, stream.get(), dump_dir.c_str()));
    std::vector<float> logits(tokens.size() * size_t(model.config().n_vocab));
    am::gpu::copy_async(logits.data(), logits_dev, logits.size() * sizeof(float), stream.get());
    stream.sync();

    for (float v : logits)
        REQUIRE(std::isfinite(v));

    // Verify image embedding splice in inp_embed.
    const am::test::DumpReader dump = must(am::test::DumpReader::open(dump_dir));
    const std::vector<float> inp_embed = dump.read_f32("inp_embed");
    REQUIRE(inp_embed.size() == tokens.size() * size_t(E));
    for (size_t row = 0; row < img_cells.size(); ++row) {
        const size_t cell = size_t(img_cells[row]);
        for (size_t d = 0; d < size_t(E); ++d)
            CHECK(inp_embed[cell * size_t(E) + d] == expected_img[row * size_t(E) + d]);
    }

    // Verify Engram (on layer 1) zeroes its delta on image cells while modifying text cells.
    const std::vector<float> pre_engram = dump.read_f32("l_out-0");
    const std::vector<float> post_engram = dump.read_f32("engram_out-1");
    const size_t hc_dim = size_t(model.config().hc_count) * size_t(E);
    REQUIRE(pre_engram.size() == tokens.size() * hc_dim);
    REQUIRE(post_engram.size() == tokens.size() * hc_dim);

    for (int32_t cell : img_cells) {
        double max_diff = 0.0;
        for (size_t d = 0; d < hc_dim; ++d)
            max_diff = std::max(max_diff, std::abs(double(post_engram[size_t(cell) * hc_dim + d]) -
                                                   double(pre_engram[size_t(cell) * hc_dim + d])));
        CHECK(max_diff == 0.0);
    }
    // Trailing text tokens (e.g. cell 10..13) must receive a non-zero Engram delta.
    double text_max_diff = 0.0;
    for (size_t cell = 10; cell < tokens.size(); ++cell) {
        for (size_t d = 0; d < hc_dim; ++d)
            text_max_diff = std::max(text_max_diff, std::abs(double(post_engram[cell * hc_dim + d]) -
                                                             double(pre_engram[cell * hc_dim + d])));
    }
    CHECK(text_max_diff > 1e-6);
}
