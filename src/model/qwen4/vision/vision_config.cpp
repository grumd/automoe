#include "model/qwen4/vision/vision_config.h"

#include <format>
#include <limits>
#include <string_view>
#include <vector>

namespace am::vision {

namespace {

std::string floats_str(std::span<const double> values) {
    std::string s = "[";
    for (size_t i = 0; i < values.size(); ++i)
        s += std::format("{}{}", i ? ", " : "", float(values[i]));
    return s + "]";
}

Result<int> checked_int(std::string_view key, int64_t v) {
    if (v < 0 || v > std::numeric_limits<int>::max())
        return make_error("{} is {}, not a positive int", key, v);
    return int(v);
}

Result<int> exact_int(const GgufMeta& m, std::string_view key, int64_t expected) {
    AM_TRY(int64_t v, m.i64(key));
    if (v != expected)
        return make_error("{} is {}, expected {}", key, v, expected);
    return checked_int(key, v);
}

Result<int> required_int(const GgufMeta& m, std::string_view key) {
    AM_TRY(int64_t v, m.i64(key));
    return checked_int(key, v);
}

Result<float> exact_f32(const GgufMeta& m, std::string_view key, float expected) {
    AM_TRY(double v, m.f64(key));
    if (float(v) != expected)
        return make_error("{} is {}, expected {}", key, v, expected);
    return expected;
}

Result<std::string> exact_str(const GgufMeta& m, std::string_view key, std::string_view expected) {
    AM_TRY(std::string v, m.str(key));
    if (v != expected)
        return make_error("{} is '{}', expected '{}'", key, v, expected);
    return v;
}

Result<std::array<float, 3>> channel_values(const GgufMeta& m, std::string_view key) {
    AM_TRY(std::vector<double> values, m.floats(key));
    const std::span<const double> v(values);
    if (v.size() != 3 || v[0] != 0.5 || v[1] != 0.5 || v[2] != 0.5)
        return make_error("{} is {}, expected [0.5, 0.5, 0.5]", key, floats_str(v));
    return std::array<float, 3>{0.5f, 0.5f, 0.5f};
}

} // namespace

Result<Config> Config::from_mmproj(const GgufModel& model) {
    if (!model.has_mmproj())
        return make_error("no mmproj companion was opened");
    const GgufMeta m = model.mmproj_meta();
    Config c;

    AM_TRY(c.projector_type, exact_str(m, "clip.projector_type", "qwen3vl_merger"));
    AM_TRY(c.block_count, exact_int(m, "clip.vision.block_count", 27));
    AM_TRY(c.hidden, exact_int(m, "clip.vision.embedding_length", 1152));
    AM_TRY(c.ffn, exact_int(m, "clip.vision.feed_forward_length", 4304));
    AM_TRY(c.n_head, exact_int(m, "clip.vision.attention.head_count", 16));
    AM_TRY(c.patch, exact_int(m, "clip.vision.patch_size", 16));
    AM_TRY(c.image_size, exact_int(m, "clip.vision.image_size", 768));
    AM_TRY(c.spatial_merge, exact_int(m, "clip.vision.spatial_merge_size", 2));
    AM_TRY(c.eps, exact_f32(m, "clip.vision.attention.layer_norm_epsilon", 1e-6f));
    AM_TRY(c.image_mean, channel_values(m, "clip.vision.image_mean"));
    AM_TRY(c.image_std, channel_values(m, "clip.vision.image_std"));
    AM_TRY(c.use_gelu, m.boolean("clip.use_gelu"));
    if (!c.use_gelu)
        return make_error("clip.use_gelu is false, expected true");

    if (c.hidden % c.n_head != 0)
        return make_error(
            "clip.vision.embedding_length ({}) is not a multiple of clip.vision.attention.head_count ({})", c.hidden,
            c.n_head);
    c.head_dim = c.hidden / c.n_head;
    c.position_grid = c.image_size / c.patch;

    AM_TRY(c.projection_dim, required_int(m, "clip.vision.projection_dim"));
    auto n_embd = model.i64("qwen4exp.embedding_length");
    if (!n_embd)
        return make_error("text model {}: {}", model.files().front(), n_embd.error().message);
    if (c.projection_dim != n_embd.value())
        return make_error("clip.vision.projection_dim is {}, but the text model's qwen4exp.embedding_length is {}",
                          c.projection_dim, n_embd.value());

    // No deepstack: the merger then outputs projection_dim per token. A file with deepstack layers would need the
    // concatenated 3 x hidden inputs wired through the text model, which this engine does not have.
    if (m.has("clip.vision.is_deepstack_layers")) {
        AM_TRY(std::vector<bool> deepstack, m.bools("clip.vision.is_deepstack_layers"));
        if (deepstack.size() != size_t(c.block_count))
            return make_error("clip.vision.is_deepstack_layers has {} entries, expected one per block ({})",
                              deepstack.size(), c.block_count);
        for (size_t i = 0; i < deepstack.size(); ++i)
            if (deepstack[i])
                return make_error("clip.vision.is_deepstack_layers marks block {}: deepstack is not supported", i);
    }
    return c;
}

} // namespace am::vision
