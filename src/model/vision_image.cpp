// The Pillow bicubic resampler is copied once from llama.cpp tools/mtmd/mtmd-image.cpp (img_tool::resize_pillow),
// https://github.com/ggml-org/llama.cpp, commit c59af87cb, MIT licence, Copyright (c) 2023-2026 The ggml authors
//. Trimmed to the bicubic path with normalized float coefficients and Pillow's 22-bit fixed point;
// the tiled, bilinear, lanczos, torchvision and padding paths are not copied. The smart_resize target is the
// llama.cpp mtmd dyn-size calc_size_preserved_ratio used for Qwen3-VL images, rounded half-even. The FloatBicubic
// path and the half-even longest-edge rule follow llama.cpp's NemoChonk/Pixtral support (PR #35028).

#include "model/vision_image.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

namespace am::vision {

namespace {

constexpr int kPrecisionBits = 22; // Pillow's fixed-point weight precision

struct TargetSize {
    int width = 0;
    int height = 0;
};

uint8_t clip8(int v) {
    return v < 0 ? 0 : v > 255 ? 255 : static_cast<uint8_t>(v);
}

// Pillow's bicubic kernel with a = -0.5 (GGML's a = -0.75 is only for its own resampler).
double bicubic_weight(double x) {
    if (x < 0.0)
        x = -x;
    constexpr double a = -0.5;
    if (x < 1.0)
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0)
        return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

struct Weights {
    int ksize = 0;
    std::vector<int> bounds;      // 2 per output pixel: first input index, count
    std::vector<int32_t> weights; // ksize per output pixel
};

// One dimension of Pillow's coefficient table: normalized filter weights, scaled to 2^22 with +/-0.5 and
// truncated toward zero.
Weights precompute_weights(int in_size, int out_size) {
    constexpr double support_radius = 2.0; // bicubic
    const double scale = static_cast<double>(in_size) / out_size;
    double filterscale = scale;
    if (filterscale < 1.0)
        filterscale = 1.0;
    const double support = support_radius * filterscale;
    const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    const double ss = 1.0 / filterscale;

    std::vector<double> pre_weights(static_cast<size_t>(out_size) * ksize);
    Weights out;
    out.ksize = ksize;
    out.bounds.resize(static_cast<size_t>(out_size) * 2);

    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0)
            xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > in_size)
            xmax = in_size;
        xmax -= xmin;

        double ww = 0.0;
        for (int x = 0; x < xmax; ++x) {
            const double w = bicubic_weight((x + xmin - center + 0.5) * ss);
            pre_weights[static_cast<size_t>(xx) * ksize + x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; ++x) {
            if (ww != 0.0)
                pre_weights[static_cast<size_t>(xx) * ksize + x] /= ww;
        }
        for (int x = xmax; x < ksize; ++x)
            pre_weights[static_cast<size_t>(xx) * ksize + x] = 0.0;

        out.bounds[static_cast<size_t>(xx) * 2 + 0] = xmin;
        out.bounds[static_cast<size_t>(xx) * 2 + 1] = xmax;
    }

    const double fxp_scale = std::ldexp(1.0, kPrecisionBits);
    out.weights.resize(static_cast<size_t>(out_size) * ksize);
    for (size_t i = 0; i < pre_weights.size(); ++i) {
        const double rounded = pre_weights[i] * fxp_scale + (pre_weights[i] < 0.0 ? -0.5 : 0.5);
        out.weights[i] = static_cast<int32_t>(rounded);
    }
    return out;
}

std::vector<uint8_t> resample_horizontal(const uint8_t* src, int in_nx, int in_ny, int out_nx, const Weights& w) {
    std::vector<uint8_t> out(static_cast<size_t>(out_nx) * in_ny * 3);
    for (int yy = 0; yy < in_ny; ++yy) {
        const uint8_t* src_row = src + static_cast<size_t>(yy) * in_nx * 3;
        uint8_t* dst_row = out.data() + static_cast<size_t>(yy) * out_nx * 3;
        for (int xx = 0; xx < out_nx; ++xx) {
            const int xmin = w.bounds[static_cast<size_t>(xx) * 2 + 0];
            const int xcnt = w.bounds[static_cast<size_t>(xx) * 2 + 1];
            const int32_t* k = &w.weights[static_cast<size_t>(xx) * w.ksize];
            const uint8_t* p = src_row + static_cast<size_t>(xmin) * 3;

            int32_t ss0 = 1 << (kPrecisionBits - 1);
            int32_t ss1 = 1 << (kPrecisionBits - 1);
            int32_t ss2 = 1 << (kPrecisionBits - 1);
            for (int x = 0; x < xcnt; ++x) {
                ss0 += p[0] * k[x];
                ss1 += p[1] * k[x];
                ss2 += p[2] * k[x];
                p += 3;
            }
            dst_row[xx * 3 + 0] = clip8(ss0 >> kPrecisionBits);
            dst_row[xx * 3 + 1] = clip8(ss1 >> kPrecisionBits);
            dst_row[xx * 3 + 2] = clip8(ss2 >> kPrecisionBits);
        }
    }
    return out;
}

std::vector<uint8_t> resample_vertical(const uint8_t* src, int in_nx, int out_ny, const Weights& w) {
    const size_t row_elems = static_cast<size_t>(in_nx) * 3;
    std::vector<uint8_t> out(row_elems * out_ny);
    std::vector<int32_t> acc(row_elems);
    for (int yy = 0; yy < out_ny; ++yy) {
        const int ymin = w.bounds[static_cast<size_t>(yy) * 2 + 0];
        const int ycnt = w.bounds[static_cast<size_t>(yy) * 2 + 1];
        const int32_t* k = &w.weights[static_cast<size_t>(yy) * w.ksize];

        std::fill(acc.begin(), acc.end(), 1 << (kPrecisionBits - 1));
        for (int y = 0; y < ycnt; ++y) {
            const uint8_t* src_row = src + static_cast<size_t>(ymin + y) * row_elems;
            const int32_t weight = k[y];
            for (size_t i = 0; i < row_elems; ++i)
                acc[i] += src_row[i] * weight;
        }
        uint8_t* dst_row = out.data() + static_cast<size_t>(yy) * row_elems;
        for (size_t i = 0; i < row_elems; ++i)
            dst_row[i] = clip8(acc[i] >> kPrecisionBits);
    }
    return out;
}

// Pillow bicubic, separable, two passes. The source and destination are interleaved RGB8.
std::vector<uint8_t> resize_bicubic(const std::vector<uint8_t>& src, int src_w, int src_h, int dst_w, int dst_h) {
    const bool need_horizontal = dst_w != src_w;
    const bool need_vertical = dst_h != src_h;
    if (!need_horizontal && !need_vertical)
        return src;

    if (need_horizontal && need_vertical) {
        const Weights horiz = precompute_weights(src_w, dst_w);
        const Weights vert = precompute_weights(src_h, dst_h);
        const std::vector<uint8_t> temp = resample_horizontal(src.data(), src_w, src_h, dst_w, horiz);
        return resample_vertical(temp.data(), dst_w, dst_h, vert);
    }
    if (need_horizontal) {
        const Weights horiz = precompute_weights(src_w, dst_w);
        return resample_horizontal(src.data(), src_w, src_h, dst_w, horiz);
    }
    const Weights vert = precompute_weights(src_h, dst_h);
    return resample_vertical(src.data(), src_w, dst_h, vert);
}

// llama.cpp mtmd's dyn-size calc_size_preserved_ratio: round both edges half-even to the alignment (SmartResize),
// or round-scale the longest edge half-even to its limit then ceil both to the alignment (LongestEdge), then fit the
// pixel budget with a scale factor (floor for the max, ceil for the min), never below one token side for SmartResize.
// The float math mirrors mtmd's, including its float square root, so the same size is chosen.
TargetSize target_size(int width, int height, const PreprocessConfig& config) {
    const int factor = config.patch * config.spatial_merge;
    const auto round_by_factor = [factor](float x) {
        return static_cast<int>(std::nearbyint(x / static_cast<float>(factor))) * factor;
    };
    const auto ceil_by_factor = [factor](float x) {
        return static_cast<int>(std::ceil(x / static_cast<float>(factor))) * factor;
    };
    const auto floor_by_factor = [factor](float x) {
        return static_cast<int>(std::floor(x / static_cast<float>(factor))) * factor;
    };

    int w_bar = 0;
    int h_bar = 0;
    if (config.target_size_rule == TargetSizeRule::LongestEdge) {
        int w = width;
        int h = height;
        if (std::max(w, h) > config.longest_edge) {
            const double ratio = double(std::max(w, h)) / double(config.longest_edge);
            w = std::max(1, static_cast<int>(std::nearbyint(double(w) / ratio)));
            h = std::max(1, static_cast<int>(std::nearbyint(double(h) / ratio)));
        }
        w_bar = ceil_by_factor(static_cast<float>(w));
        h_bar = ceil_by_factor(static_cast<float>(h));
        if (config.max_pixels > 0 && int64_t(h_bar) * w_bar > config.max_pixels) {
            const float beta =
                std::sqrt(static_cast<float>(h) * static_cast<float>(w) / static_cast<float>(config.max_pixels));
            h_bar = std::max(factor, floor_by_factor(static_cast<float>(h) / beta));
            w_bar = std::max(factor, floor_by_factor(static_cast<float>(w) / beta));
        } else if (config.min_pixels > 0 && int64_t(h_bar) * w_bar < config.min_pixels) {
            const float beta =
                std::sqrt(static_cast<float>(config.min_pixels) / (static_cast<float>(h) * static_cast<float>(w)));
            h_bar = ceil_by_factor(static_cast<float>(h) * beta);
            w_bar = ceil_by_factor(static_cast<float>(w) * beta);
        }
    } else {
        w_bar = std::max(factor, round_by_factor(static_cast<float>(width)));
        h_bar = std::max(factor, round_by_factor(static_cast<float>(height)));
        if (int64_t(h_bar) * w_bar > config.max_pixels) {
            const float beta = std::sqrt(static_cast<float>(height) * static_cast<float>(width) /
                                         static_cast<float>(config.max_pixels));
            h_bar = std::max(factor, floor_by_factor(static_cast<float>(height) / beta));
            w_bar = std::max(factor, floor_by_factor(static_cast<float>(width) / beta));
        } else if (int64_t(h_bar) * w_bar < config.min_pixels) {
            const float beta = std::sqrt(static_cast<float>(config.min_pixels) /
                                         (static_cast<float>(height) * static_cast<float>(width)));
            h_bar = ceil_by_factor(static_cast<float>(height) * beta);
            w_bar = ceil_by_factor(static_cast<float>(width) * beta);
        }
    }
    return TargetSize{w_bar, h_bar};
}

// OpenCV-style float bicubic (A = -0.75), separable rows then columns, replicated borders, no clipping. Returns
// interleaved RGB floats divided by 255, matching mistral-common and llama.cpp PR #35028/#35025.
std::vector<float> resize_bicubic_float(const std::vector<uint8_t>& src, int src_w, int src_h, int dst_w, int dst_h) {
    struct Taps {
        int idx[4];
        float w[4];
    };
    const auto make_taps = [](int n_dst, int n_src) {
        constexpr float a = -0.75f;
        const double scale = static_cast<double>(n_src) / n_dst;
        std::vector<Taps> res(static_cast<size_t>(n_dst));
        for (int i = 0; i < n_dst; ++i) {
            float f = static_cast<float>((static_cast<double>(i) + 0.5) * scale - 0.5);
            const int i0 = static_cast<int>(std::floor(f));
            f -= static_cast<float>(i0);
            Taps& t = res[static_cast<size_t>(i)];
            t.w[0] = ((a * (f + 1.0f) - 5.0f * a) * (f + 1.0f) + 8.0f * a) * (f + 1.0f) - 4.0f * a;
            t.w[1] = ((a + 2.0f) * f - (a + 3.0f)) * f * f + 1.0f;
            const float g = 1.0f - f;
            t.w[2] = ((a + 2.0f) * g - (a + 3.0f)) * g * g + 1.0f;
            t.w[3] = 1.0f - t.w[0] - t.w[1] - t.w[2];
            for (int k = 0; k < 4; ++k)
                t.idx[k] = std::min(std::max(i0 - 1 + k, 0), n_src - 1);
        }
        return res;
    };

    const std::vector<Taps> tx = make_taps(dst_w, src_w);
    const std::vector<Taps> ty = make_taps(dst_h, src_h);
    std::vector<float> tmp(static_cast<size_t>(src_h) * dst_w * 3);
    for (int y = 0; y < src_h; ++y) {
        for (int x = 0; x < dst_w; ++x) {
            const Taps& t = tx[static_cast<size_t>(x)];
            for (int c = 0; c < 3; ++c) {
                float v = 0.0f;
                for (int k = 0; k < 4; ++k)
                    v += t.w[k] * static_cast<float>(src[(static_cast<size_t>(y) * src_w + t.idx[k]) * 3 + c]);
                tmp[(static_cast<size_t>(y) * dst_w + x) * 3 + c] = v;
            }
        }
    }
    std::vector<float> out(static_cast<size_t>(dst_h) * dst_w * 3);
    for (int y = 0; y < dst_h; ++y) {
        const Taps& t = ty[static_cast<size_t>(y)];
        for (int x = 0; x < dst_w; ++x) {
            for (int c = 0; c < 3; ++c) {
                float v = 0.0f;
                for (int k = 0; k < 4; ++k)
                    v += t.w[k] * tmp[(static_cast<size_t>(t.idx[k]) * dst_w + x) * 3 + c];
                out[(static_cast<size_t>(y) * dst_w + x) * 3 + c] = v / 255.0f;
            }
        }
    }
    return out;
}

} // namespace

Result<Image> load(std::span<const std::byte> bytes) {
    if (bytes.empty())
        return make_error("image data is empty");
    if (bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        return make_error("image data is too large to decode: {} bytes", bytes.size());

    int width = 0;
    int height = 0;
    int channels = 0;
    stbi_uc* pixels = stbi_load_from_memory(reinterpret_cast<const stbi_uc*>(bytes.data()),
                                            static_cast<int>(bytes.size()), &width, &height, &channels, 3);
    if (pixels == nullptr)
        return make_error("cannot decode image: {}", stbi_failure_reason());
    const std::unique_ptr<stbi_uc, void (*)(void*)> guard(pixels, stbi_image_free);

    Image image;
    image.width = width;
    image.height = height;
    image.rgb8.assign(pixels, pixels + static_cast<size_t>(width) * height * 3);
    return image;
}

Result<Preprocessed> preprocess(const Image& image, const PreprocessConfig& config) {
    if (image.width <= 0 || image.height <= 0)
        return make_error("image size {}x{} is not positive", image.width, image.height);
    const size_t pixels = static_cast<size_t>(image.width) * image.height;
    if (image.rgb8.size() != pixels * 3)
        return make_error("image buffer has {} bytes, expected {} for {}x{} RGB8", image.rgb8.size(), pixels * 3,
                          image.width, image.height);
    if (config.patch <= 0 || config.spatial_merge <= 0 || config.patch > (1 << 15) || config.spatial_merge > (1 << 15))
        return make_error("invalid patch {} x spatial merge {}", config.patch, config.spatial_merge);
    if (config.target_size_rule == TargetSizeRule::LongestEdge) {
        if (config.longest_edge <= 0 || config.longest_edge > kMaxTargetSide)
            return make_error("invalid longest edge {} (must be in [1, {}])", config.longest_edge, kMaxTargetSide);
        if (config.min_pixels < 0 || config.max_pixels < 0 ||
            (config.max_pixels > 0 && config.min_pixels > config.max_pixels))
            return make_error("invalid pixel limits [{}, {}]", config.min_pixels, config.max_pixels);
    } else if (config.min_pixels <= 0 || config.max_pixels < config.min_pixels) {
        return make_error("invalid pixel limits [{}, {}]", config.min_pixels, config.max_pixels);
    }
    if (config.extra_cols_per_row < 0)
        return make_error("invalid extra_cols_per_row {}", config.extra_cols_per_row);
    for (int c = 0; c < 3; ++c)
        if (config.std[c] == 0.0f)
            return make_error("image std[{}] is zero", c);

    const TargetSize target = target_size(image.width, image.height, config);
    if (target.width > kMaxTargetSide || target.height > kMaxTargetSide)
        return make_error("image {}x{} would resize to {}x{}, over the {} pixel per-side limit", image.width,
                          image.height, target.width, target.height, kMaxTargetSide);

    Preprocessed out;
    out.width = target.width;
    out.height = target.height;
    out.grid = {target.width / (config.patch * config.spatial_merge) + config.extra_cols_per_row,
                target.height / (config.patch * config.spatial_merge)};
    out.data.resize(static_cast<size_t>(target.width) * target.height * 3);

    const size_t plane = static_cast<size_t>(target.width) * target.height;
    if (config.resize_filter == ResizeFilter::FloatBicubic) {
        const std::vector<float> resized =
            resize_bicubic_float(image.rgb8, image.width, image.height, target.width, target.height);
        for (int y = 0; y < target.height; ++y) {
            for (int x = 0; x < target.width; ++x) {
                const size_t src = (static_cast<size_t>(y) * target.width + x) * 3;
                const size_t dst = static_cast<size_t>(y) * target.width + x;
                for (int c = 0; c < 3; ++c) {
                    const float v = resized[src + c];
                    out.data[static_cast<size_t>(c) * plane + dst] = (v - config.mean[c]) / config.std[c];
                }
            }
        }
    } else {
        const std::vector<uint8_t> resized =
            resize_bicubic(image.rgb8, image.width, image.height, target.width, target.height);
        for (int y = 0; y < target.height; ++y) {
            for (int x = 0; x < target.width; ++x) {
                const size_t src = (static_cast<size_t>(y) * target.width + x) * 3;
                const size_t dst = static_cast<size_t>(y) * target.width + x;
                for (int c = 0; c < 3; ++c) {
                    const float v = static_cast<float>(resized[src + c]) / 255.0f;
                    out.data[static_cast<size_t>(c) * plane + dst] = (v - config.mean[c]) / config.std[c];
                }
            }
        }
    }
    return out;
}

} // namespace am::vision