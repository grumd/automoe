#pragma once

#include "base/result.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace am::vision {

// A decoded RGB8 image. Pixels are interleaved RGBRGB... row-major (stb_image's output order), with alpha
// dropped. This is the only stage that touches the compressed bytes.
struct Image {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb8; // width * height * 3 bytes
};

// The Qwen3-VL preprocessing constants. The defaults are this model's: patch 16 x spatial merge 2 = a 32-pixel
// image-token side, limits 8 and 4096 image tokens of 32x32 pixels (llama.cpp mtmd set_limit_image_tokens(8,
// 4096)), and mean/std 0.5 (clip.vision.image_mean/image_std).
struct PreprocessConfig {
    int patch = 16;
    int spatial_merge = 2;
    int min_pixels = 8 * 32 * 32;    // 8,192
    int max_pixels = 4096 * 32 * 32; // 4,194,304
    std::array<float, 3> mean{0.5f, 0.5f, 0.5f};
    std::array<float, 3> std{0.5f, 0.5f, 0.5f};
};

// The image-token grid: one token per patch * spatial_merge square.
struct Grid {
    int nx = 0;
    int ny = 0;
};

// The largest resized width or height preprocess() accepts. max_pixels bounds the area but not a single side: a
// 1-pixel-tall image can target millions of pixels wide, whose resize weights and tensor would be enormous, so a
// degenerate aspect ratio is rejected before any allocation.
constexpr int kMaxTargetSide = 65536;

struct Preprocessed {
    int width = 0;  // the resized width, a multiple of patch * spatial_merge
    int height = 0; // the resized height
    Grid grid;
    // Normalized f32 in planar [W, H, 3] order: data[c * W * H + y * W + x], value (pixel/255 - mean[c]) / std[c].
    // This is the ggml tensor [W, H, 3] the patch conv consumes (ne0 = x fastest), the same layout as the reference
    // fixture's inp_raw, so the parity comparison is element for element.
    std::vector<float> data;

    int image_tokens() const { return grid.nx * grid.ny; }
    int prompt_tokens() const { return image_tokens() + 2; } // <|vision_start|> and <|vision_end|>
};

// Decodes PNG/JPEG/BMP/GIF/TGA/PSD/HDR/PIC/PNM bytes to RGB8 with stb_image. Alpha is dropped; EXIF orientation
// is not applied (llama.cpp mtmd decodes the stored pixels too). Errors name stb_image's decode failure.
Result<Image> load(std::span<const std::byte> bytes);

// Resizes with Pillow's bicubic filter to the smart_resize target, normalizes, and returns the planar tensor and
// the token grid. The target keeps the aspect ratio, rounds both edges to a multiple of patch * spatial_merge
// (round-half-even, as Python's round()), fits [min_pixels, max_pixels], and is never below one token side.
Result<Preprocessed> preprocess(const Image& image, const PreprocessConfig& config);

} // namespace am::vision
