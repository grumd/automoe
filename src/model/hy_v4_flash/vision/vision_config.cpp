#include "model/hy_v4_flash/vision/vision_config.h"

#include <cmath>
#include <format>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace am::hy_v4_flash::vision {

namespace {

std::string floats_str(std::span<const double> values) {
    std::string s = "[";
    for (size_t i = 0; i < values.size(); ++i)
        s += std::format("{}{}", i ? ", " : "", float(values[i]));
    return s + "]";
}

Result<int> checked_int(std::string_view key, int64_t v, int64_t min) {
    if (v < min || v > std::numeric_limits<int>::max())
        return make_error("{} is {}, expected at least {}", key, v, min);
    return int(v);
}

Result<int> required_int(const GgufMeta& m, std::string_view key, int64_t min = 1) {
    AM_TRY(int64_t v, m.i64(key));
    return checked_int(key, v, min);
}

Result<int> optional_int(const GgufMeta& m, std::string_view key, int fallback, int64_t min = 1) {
    if (!m.has(key))
        return fallback;
    AM_TRY(int64_t v, m.i64(key));
    return checked_int(key, v, min);
}

Result<float> required_positive_f32(const GgufMeta& m, std::string_view key) {
    AM_TRY(double v, m.f64(key));
    if (!(v > 0.0) || !std::isfinite(v))
        return make_error("{} is {}, expected a positive finite value", key, v);
    return float(v);
}

Result<std::array<float, 3>> optional_channel_values(const GgufMeta& m, std::string_view key, bool positive) {
    if (!m.has(key))
        return std::array<float, 3>{0.5f, 0.5f, 0.5f};
    AM_TRY(std::vector<double> values, m.floats(key));
    const std::span<const double> v(values);
    if (v.size() != 3 || !std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2]) ||
        (positive && (v[0] <= 0.0 || v[1] <= 0.0 || v[2] <= 0.0)))
        return make_error("{} is {}, expected three {} values", key, floats_str(v), positive ? "positive" : "finite");
    return std::array<float, 3>{float(v[0]), float(v[1]), float(v[2])};
}

} // namespace

Result<Config> Config::from_mmproj(const GgufModel& model) {
    if (!model.has_mmproj())
        return make_error("no mmproj companion was opened");
    const GgufMeta m = model.mmproj_meta();
    Config c;

    AM_TRY(c.projector_type, m.str("clip.projector_type"));
    if (c.projector_type != "hy_v4_flash")
        return make_error("clip.projector_type is '{}', expected 'hy_v4_flash'", c.projector_type);
    if (m.has("clip.has_vision_encoder")) {
        AM_TRY(bool has_vision, m.boolean("clip.has_vision_encoder"));
        if (!has_vision)
            return make_error("clip.has_vision_encoder is false");
    }

    AM_TRY(c.block_count, required_int(m, "clip.vision.block_count"));
    AM_TRY(c.hidden, required_int(m, "clip.vision.embedding_length"));
    AM_TRY(c.ffn, required_int(m, "clip.vision.feed_forward_length"));
    AM_TRY(c.n_head, required_int(m, "clip.vision.attention.head_count"));
    AM_TRY(c.patch, required_int(m, "clip.vision.patch_size"));
    AM_TRY(c.spatial_merge, optional_int(m, "clip.vision.spatial_merge_size", 2));
    AM_TRY(c.eps, required_positive_f32(m, "clip.vision.attention.layer_norm_epsilon"));
    AM_TRY(c.image_mean, optional_channel_values(m, "clip.vision.image_mean", false));
    AM_TRY(c.image_std, optional_channel_values(m, "clip.vision.image_std", true));

    if (c.hidden % c.n_head != 0)
        return make_error(
            "clip.vision.embedding_length ({}) is not a multiple of clip.vision.attention.head_count ({})", c.hidden,
            c.n_head);
    c.head_dim = c.hidden / c.n_head;
    if (c.head_dim != 72)
        return make_error("clip.vision.embedding_length / head_count is head_dim {}, expected 72", c.head_dim);

    const int64_t side = int64_t(c.patch) * c.spatial_merge;
    if (side <= 0 || side > (1 << 15) || int64_t(c.patch) * c.patch * 3 > std::numeric_limits<int>::max())
        return make_error("invalid patch {} x spatial_merge {}", c.patch, c.spatial_merge);
    const int64_t default_min = 4 * side * side;
    const int64_t default_max = 4096 * side * side;
    if (default_max > std::numeric_limits<int>::max())
        return make_error("patch {} x spatial_merge {} overflows default image pixel budget", c.patch, c.spatial_merge);
    AM_TRY(c.min_pixels, optional_int(m, "clip.vision.image_min_pixels", int(default_min)));
    AM_TRY(c.max_pixels, optional_int(m, "clip.vision.image_max_pixels", int(default_max)));
    if (c.max_pixels < c.min_pixels || c.max_pixels < side * side)
        return make_error("invalid pixel budget [{}, {}] for {}x{} token side", c.min_pixels, c.max_pixels, side, side);

    const TensorInfo* pos = model.tensor("v.position_embd.weight");
    if (pos == nullptr || pos->file_index != model.mmproj_file())
        return make_error("missing tensor 'v.position_embd.weight' in mmproj");
    if (pos->ne[2] != 1 || pos->ne[3] != 1 || pos->type != QuantType::F32 || pos->ne[0] != c.hidden || pos->ne[1] <= 0)
        return make_error("v.position_embd.weight must be 2D F32 [{}, n_grid^2]", c.hidden);
    const int64_t n_pos = pos->ne[1];
    const int64_t grid = std::llround(std::sqrt(double(n_pos)));
    if (grid <= 0 || grid * grid != n_pos || grid > std::numeric_limits<int>::max())
        return make_error("v.position_embd.weight ne[1] = {} is not a square grid", n_pos);
    c.n_grid = int(grid);

    const TensorInfo* mm0 = model.tensor("mm.0.weight");
    if (mm0 == nullptr || mm0->file_index != model.mmproj_file())
        return make_error("missing tensor 'mm.0.weight' in mmproj");
    if (mm0->n_dims != 4 || mm0->ne[3] <= 0 || mm0->ne[3] > std::numeric_limits<int>::max())
        return make_error("mm.0.weight must be 4D [merge, merge, hidden, oc_mid]");
    c.oc_mid = int(mm0->ne[3]);

    AM_TRY(int64_t n_embd, model.i64("hy_v4_flash.embedding_length"));
    if (n_embd <= 0 || n_embd > std::numeric_limits<int>::max())
        return make_error("hy_v4_flash.embedding_length ({}) is invalid", n_embd);
    if (m.has("clip.vision.projection_dim")) {
        AM_TRY(c.projection_dim, required_int(m, "clip.vision.projection_dim"));
        if (c.projection_dim != n_embd)
            return make_error(
                "clip.vision.projection_dim is {}, but the text model's hy_v4_flash.embedding_length is {}",
                c.projection_dim, n_embd);
    } else {
        c.projection_dim = int(n_embd);
    }

    const int64_t max_patch = int64_t(c.max_merged_tokens()) * c.spatial_merge * c.spatial_merge;
    if (max_patch <= 0 || max_patch * c.hidden > std::numeric_limits<int>::max())
        return make_error("clip.vision.image_max_pixels ({}) gives an oversized token grid", c.max_pixels);
    return c;
}

} // namespace am::hy_v4_flash::vision
