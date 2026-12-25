#pragma once

#include "base/result.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace am::vision {

// A decoded RGB8 image. Pixels are interleaved RGBRGB... row-major (stb_image's output order), with alpha
// dropped. This is the only stage that touches the compressed bytes.
struct Image {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb8; // width * height * 3 bytes
};

// How preprocess() picks the resized dimensions.
enum class TargetSizeRule {
    // Qwen3-VL smart_resize: round both edges half-even to `patch * spatial_merge`, then fit the area budget
    // [min_pixels, max_pixels] preserving the aspect ratio, never below one token side.
    SmartResize,
    // Pixtral longest-edge resize: when the longest side exceeds `longest_edge`, round-scale it to that limit
    // (round-half-even, each side at least 1, matching Python round() in mistral-common), then ceil-align both edges
    // up to `patch * spatial_merge` (still clamped by the area budget when one is set).
    LongestEdge,
};

// How preprocess() resamples the RGB pixels before normalization.
enum class ResizeFilter {
    // Qwen3-VL: Pillow's separable fixed-point bicubic (A = -0.5) on RGB8, rounded/clipped to 8 bits.
    PillowBicubic,
    // Pixtral / Mistral: float separable bicubic matching OpenCV INTER_CUBIC (A = -0.75, aligned centers, 4 taps,
    // replicated borders, no antialiasing or clipping) applied to float pixels, then normalized in float.
    FloatBicubic,
};

// The image preprocessing constants. The defaults are Qwen3-VL's: patch 16 x spatial merge 2 = a 32-pixel
// image-token side, limits 8 and 4096 image tokens of 32x32 pixels (llama.cpp mtmd set_limit_image_tokens(8,
// 4096)), and mean/std 0.5 (clip.vision.image_mean/image_std). A LongestEdge config sets its own rule and longest_edge.
struct PreprocessConfig {
    int patch = 16;
    int spatial_merge = 2;
    TargetSizeRule target_size_rule = TargetSizeRule::SmartResize;
    int min_pixels = 8 * 32 * 32;    // 8,192
    int max_pixels = 4096 * 32 * 32; // 4,194,304
    int longest_edge = 0;            // TargetSizeRule::LongestEdge only: max resized side before alignment
    std::array<float, 3> mean{0.5f, 0.5f, 0.5f};
    std::array<float, 3> std{0.5f, 0.5f, 0.5f};
    ResizeFilter resize_filter = ResizeFilter::PillowBicubic;
    // Extra output columns appended per row by the projector (e.g., 1 for a per-row newline embedding).
    int extra_cols_per_row = 0;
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
};

// How one image grid expands into prompt tokens.
enum class PromptLayout {
    // A start marker, nx*ny image tokens row-major, and an end marker: 2 + nx*ny prompt tokens.
    StartPadsEnd,
    // Each row is nx image tokens followed by a break marker, except the last row whose marker is the end marker:
    // nx*ny + ny prompt tokens. The image embeddings sit only on the image tokens (row breaks make cells
    // non-contiguous).
    RowsBreakEnd,
};

// The model family's image-prompt expansion capability. Token texts are looked up in the tokenizer as special tokens.
struct PromptSpec {
    PromptLayout layout = PromptLayout::StartPadsEnd;
    std::string start_token; // StartPadsEnd: emitted before the first image token
    std::string image_token; // one per merged patch, receives one image embedding row
    std::string break_token; // RowsBreakEnd: row separator; unused when empty
    std::string end_token;   // ends the image
    // True when the prompt carries a per-cell (t, y, x, z) M-RoPE position table; false leaves positions empty so the
    // engine uses sequential cell positions (and next_pos is the prompt cell count).
    bool mrope = true;

    int prompt_tokens(const Grid& grid) const {
        if (grid.nx <= 0 || grid.ny <= 0)
            return 0;
        switch (layout) {
        case PromptLayout::StartPadsEnd:
            return grid.nx * grid.ny + 2;
        case PromptLayout::RowsBreakEnd:
            return grid.nx * grid.ny + grid.ny;
        }
        return 0;
    }
};

// Decodes PNG/JPEG/BMP/GIF/TGA/PSD/HDR/PIC/PNM bytes to RGB8 with stb_image. Alpha is dropped; EXIF orientation
// is not applied (llama.cpp mtmd decodes the stored pixels too). Errors name stb_image's decode failure.
Result<Image> load(std::span<const std::byte> bytes);

// Resizes with the configured bicubic filter to the configured target size, normalizes, and returns the planar tensor
// and the token grid. SmartResize keeps the aspect ratio, rounds both edges to a multiple of patch * spatial_merge
// (round-half-even, as Python's round()), fits [min_pixels, max_pixels], and is never below one token side.
// LongestEdge round-scales the longest side to longest_edge (half-even, at least 1 pixel), then ceil-aligns both
// edges. FloatBicubic keeps the resized pixels in float (no uint8 rounding/clipping) before normalization.
Result<Preprocessed> preprocess(const Image& image, const PreprocessConfig& config);

} // namespace am::vision
