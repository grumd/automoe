#include "model/nemochonk/vision/vision_config.h"

#include <cmath>
#include <format>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace am::nemochonk::vision {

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

Result<float> required_positive_f32(const GgufMeta& m, std::string_view key) {
    AM_TRY(double v, m.f64(key));
    if (!(v > 0.0) || !std::isfinite(v))
        return make_error("{} is {}, expected a positive finite value", key, v);
    return float(v);
}

Result<std::array<float, 3>> channel_values(const GgufMeta& m, std::string_view key, bool positive) {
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
    if (c.projector_type != "pixtral")
        return make_error("clip.projector_type is '{}', expected 'pixtral'", c.projector_type);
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
    AM_TRY(c.image_size, required_int(m, "clip.vision.image_size"));
    AM_TRY(c.max_image_size, required_int(m, "clip.vision.preproc_image_size"));
    AM_TRY(c.spatial_merge, required_int(m, "clip.vision.spatial_merge_size"));
    if (c.spatial_merge != 2)
        return make_error("clip.vision.spatial_merge_size is {}, expected 2", c.spatial_merge);
    if (c.max_image_size != c.image_size)
        return make_error("clip.vision.preproc_image_size is {}, expected clip.vision.image_size {}", c.max_image_size,
                          c.image_size);
    AM_TRY(c.eps, required_positive_f32(m, "clip.vision.attention.layer_norm_epsilon"));

    // The converter stores the Pixtral 2D rope base on the clip arch; accept the vision-nested spelling too.
    const char* rope_key = m.has("clip.vision.rope.freq_base") ? "clip.vision.rope.freq_base" : "clip.rope.freq_base";
    if (!m.has(rope_key))
        return make_error("missing metadata 'clip.vision.rope.freq_base' (or 'clip.rope.freq_base')");
    AM_TRY(c.rope_theta, required_positive_f32(m, rope_key));

    AM_TRY(c.image_mean, channel_values(m, "clip.vision.image_mean", false));
    AM_TRY(c.image_std, channel_values(m, "clip.vision.image_std", true));

    const char* silu_key = m.has("clip.use_silu") ? "clip.use_silu" : "clip.vision.use_silu";
    if (!m.has(silu_key))
        return make_error("missing metadata 'clip.use_silu' (or 'clip.vision.use_silu')");
    AM_TRY(c.use_silu, m.boolean(silu_key));
    if (!c.use_silu)
        return make_error("{} is false, expected true", silu_key);
    if (m.has("clip.use_gelu")) {
        AM_TRY(bool use_gelu, m.boolean("clip.use_gelu"));
        if (use_gelu)
            return make_error("clip.use_gelu is true, expected the Pixtral SiLU SwiGLU tower");
    }

    AM_TRY(c.image_resize_algo, m.str("clip.vision.image_resize_algo"));
    if (c.image_resize_algo != "bicubic_opencv" && c.image_resize_algo != "bicubic_f32")
        return make_error("clip.vision.image_resize_algo is '{}', expected 'bicubic_opencv' or 'bicubic_f32'",
                          c.image_resize_algo);

    if (c.hidden % c.n_head != 0)
        return make_error(
            "clip.vision.embedding_length ({}) is not a multiple of clip.vision.attention.head_count ({})", c.hidden,
            c.n_head);
    c.head_dim = c.hidden / c.n_head;
    if (c.head_dim != 128)
        return make_error("clip.vision.embedding_length / head_count is head_dim {}, expected the Pixtral tower's 128",
                          c.head_dim);

    const int64_t side = int64_t(c.patch) * c.spatial_merge;
    if (side <= 0 || side > std::numeric_limits<int>::max() ||
        int64_t(c.patch) * c.patch * 3 > std::numeric_limits<int>::max())
        return make_error("invalid Pixtral patch {} x merge {}", c.patch, c.spatial_merge);
    const int64_t tokens_per_side = (int64_t(c.max_image_size) + side - 1) / side;
    const int64_t patch_side = tokens_per_side * c.spatial_merge;
    if (tokens_per_side <= 0 || patch_side * patch_side > std::numeric_limits<int>::max() ||
        patch_side * patch_side * c.hidden > std::numeric_limits<int>::max())
        return make_error("clip.vision.preproc_image_size ({}) gives an oversized Pixtral token grid", c.max_image_size);

    AM_TRY(c.projection_dim, required_int(m, "clip.vision.projection_dim"));
    AM_TRY(int64_t n_embd, model.i64("nemochonk.embedding_length"));
    if (c.projection_dim != n_embd)
        return make_error("clip.vision.projection_dim is {}, but the text model's nemochonk.embedding_length is {}",
                          c.projection_dim, n_embd);
    return c;
}

} // namespace am::nemochonk::vision
