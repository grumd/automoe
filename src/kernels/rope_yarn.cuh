#pragma once

// YaRN RoPE scaling helpers (matching ggml/src/ggml.c and ggml/src/ggml-cuda/rope.cu).

#include "base/log.h"
#include "kernels/rope.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace am::kernels {

struct RopeYarnDevice {
    float freq_scale = 1.0f;
    float ext_factor = 0.0f;
    float attn_factor = 1.0f;
    float corr_dim0 = 0.0f;
    float corr_dim1 = 0.0f;
};

inline float rope_yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    constexpr float kPi = 3.14159265358979323846f;
    return float(n_dims) * std::log(float(n_ctx_orig) / (n_rot * 2.0f * kPi)) / (2.0f * std::log(base));
}

inline RopeYarnDevice prepare_rope_yarn(const RopeYarn& y, int64_t rope_dims, float freq_base, const char* caller) {
    if (!(y.freq_scale > 0.0f) || !std::isfinite(y.freq_scale))
        fatal("{}: yarn.freq_scale ({}) must be finite and positive", caller, y.freq_scale);
    if (y.ext_factor < 0.0f || !std::isfinite(y.ext_factor))
        fatal("{}: yarn.ext_factor ({}) must be finite and non-negative", caller, y.ext_factor);
    if (!(y.attn_factor > 0.0f) || !std::isfinite(y.attn_factor))
        fatal("{}: yarn.attn_factor ({}) must be finite and positive", caller, y.attn_factor);
    RopeYarnDevice d{
        .freq_scale = y.freq_scale,
        .ext_factor = y.ext_factor,
        .attn_factor = y.attn_factor,
    };
    if (y.ext_factor != 0.0f) {
        if (y.n_ctx_orig <= 0)
            fatal("{}: yarn.n_ctx_orig ({}) must be positive when ext_factor != 0", caller, y.n_ctx_orig);
        if (!(y.beta_fast > 0.0f) || !std::isfinite(y.beta_fast) || !(y.beta_slow > 0.0f) ||
            !std::isfinite(y.beta_slow))
            fatal("{}: yarn.beta_fast ({}) and beta_slow ({}) must be finite and positive", caller, y.beta_fast,
                  y.beta_slow);
        const float start = std::floor(rope_yarn_corr_dim(int(rope_dims), int(y.n_ctx_orig), y.beta_fast, freq_base));
        const float end = std::ceil(rope_yarn_corr_dim(int(rope_dims), int(y.n_ctx_orig), y.beta_slow, freq_base));
        d.corr_dim0 = std::max(0.0f, start);
        d.corr_dim1 = std::min(float(rope_dims - 1), end);
    }
    return d;
}

#ifdef __CUDACC__
__device__ __forceinline__ float rope_yarn_ramp(float low, float high, int i0) {
    const float y = (float(i0 / 2) - low) / fmaxf(0.001f, high - low);
    return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

__device__ __forceinline__ void rope_yarn_cos_sin(float theta_extrap, int pair_idx, RopeYarnDevice yarn,
                                                  float& cos_theta, float& sin_theta) {
    float mscale = yarn.attn_factor;
    const float theta_interp = yarn.freq_scale * theta_extrap;
    float theta = theta_interp;
    if (yarn.ext_factor != 0.0f) {
        const float ramp_mix = rope_yarn_ramp(yarn.corr_dim0, yarn.corr_dim1, 2 * pair_idx) * yarn.ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / yarn.freq_scale);
    }
    cos_theta = cosf(theta) * mscale;
    sin_theta = sinf(theta) * mscale;
}
#endif

} // namespace am::kernels
