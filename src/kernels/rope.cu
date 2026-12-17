// kernels::rope_neox: partial NEOX RoPE for text positions.
// kernels::rope_mrope: the same rotation with IMROPE positions (t, y, x, z per token).
// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/rope.cu (rope_neox / rope_multi). MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/quant/common.cuh"
#include "kernels/rope.h"
#include "kernels/rope_mrope.cuh"

#include <algorithm>
#include <cmath>

namespace am::kernels {

namespace {

constexpr int kRopeBlockSize = 256;

// The mrope template flag only changes the position lookup: text reads one position per token, IMROPE picks the
// section of the rotated pair p. With four equal values both paths compute the same float expression, so their
// output is bit-identical.
// has_ff divides pair p's angle by freq_factors[p]; without it the expression is the one rope_neox always had.
template <bool inplace, bool mrope, bool has_ff>
__global__ void k_rope_neox(const float* x, const int32_t* __restrict__ positions, float* out, int n_heads,
                            int head_dim, int half_rope, float theta_scale, int64_t n_tokens, MropeSections sections,
                            const float* __restrict__ freq_factors) {
    const int p = int(blockIdx.y) * int(blockDim.x) + int(threadIdx.x);
    const int half_dim = head_dim / 2;
    if (p >= half_dim)
        return;

    const int64_t row = blockIdx.x;
    const int64_t tok = row / n_heads;
    const float* xr = x + row * head_dim;
    float* dr = out + row * head_dim;

    if (p < half_rope) {
        const float base = [&] {
            if constexpr (mrope) {
                return float(positions[int64_t(mrope_section_of_pair(p, sections)) * n_tokens + tok]);
            } else {
                return float(positions[tok]);
            }
        }();
        // ggml divides the base angle by the pair's factor (rope_yarn with freq_scale 1 and no extrapolation).
        const float theta = [&] {
            if constexpr (has_ff) {
                return base * powf(theta_scale, float(p)) / freq_factors[p];
            } else {
                return base * powf(theta_scale, float(p));
            }
        }();
        const float cos_t = cosf(theta);
        const float sin_t = sinf(theta);
        const float x0 = xr[p];
        const float x1 = xr[p + half_rope];
        dr[p] = x0 * cos_t - x1 * sin_t;
        dr[p + half_rope] = x0 * sin_t + x1 * cos_t;
    } else if constexpr (!inplace) {
        const int col = 2 * p;
        dr[col] = xr[col];
        dr[col + 1] = xr[col + 1];
    }
}

} // namespace

void rope_neox(const float* x, const int32_t* positions, float* out, int64_t n_tokens, int64_t n_heads,
               int64_t head_dim, int64_t rope_dims, float freq_base, cudaStream_t stream, const float* freq_factors) {
    if (n_tokens <= 0 || n_heads <= 0)
        return;
    if (head_dim <= 0 || (head_dim & 1) != 0)
        fatal("rope_neox: head_dim {} must be positive and even", head_dim);
    if (rope_dims <= 0 || (rope_dims & 1) != 0 || rope_dims > head_dim)
        fatal("rope_neox: rope_dims {} must be even and in (0, {}]", rope_dims, head_dim);
    if (freq_base <= 0.0f)
        fatal("rope_neox: freq_base {} must be positive", freq_base);

    const int64_t n_rows = n_tokens * n_heads;
    const int half_rope = int(rope_dims / 2);
    const int half_dim = int(head_dim / 2);
    const float theta_scale = std::pow(freq_base, -2.0f / float(rope_dims));
    const bool inplace = (x == out);

    const int work_pairs = inplace ? half_rope : half_dim;
    const int block_x = std::min(kRopeBlockSize, AM_PAD(work_pairs, WARP_SIZE));
    const int grid_y = (work_pairs + block_x - 1) / block_x;
    const dim3 grid(unsigned(n_rows), unsigned(grid_y), 1);

    const MropeSections sections{};
    const int nh = int(n_heads), hd = int(head_dim);
    if (freq_factors == nullptr) {
        if (inplace)
            k_rope_neox<true, false, false>
                <<<grid, block_x, 0, stream>>>(x, positions, out, nh, hd, half_rope, theta_scale, 0, sections, nullptr);
        else
            k_rope_neox<false, false, false>
                <<<grid, block_x, 0, stream>>>(x, positions, out, nh, hd, half_rope, theta_scale, 0, sections, nullptr);
    } else {
        if (inplace)
            k_rope_neox<true, false, true><<<grid, block_x, 0, stream>>>(x, positions, out, nh, hd, half_rope,
                                                                         theta_scale, 0, sections, freq_factors);
        else
            k_rope_neox<false, false, true><<<grid, block_x, 0, stream>>>(x, positions, out, nh, hd, half_rope,
                                                                          theta_scale, 0, sections, freq_factors);
    }

    gpu::check_last_error("rope_neox");
}

void rope_mrope(const float* x, const int32_t* positions, float* out, int64_t n_tokens, int64_t n_heads,
                int64_t head_dim, int64_t rope_dims, const int32_t* sections, float freq_base, cudaStream_t stream) {
    if (n_tokens <= 0 || n_heads <= 0)
        return;
    if (head_dim <= 0 || (head_dim & 1) != 0)
        fatal("rope_mrope: head_dim {} must be positive and even", head_dim);
    if (rope_dims <= 0 || (rope_dims & 1) != 0 || rope_dims > head_dim)
        fatal("rope_mrope: rope_dims {} must be even and in (0, {}]", rope_dims, head_dim);
    if (freq_base <= 0.0f)
        fatal("rope_mrope: freq_base {} must be positive", freq_base);
    if (positions == nullptr || sections == nullptr)
        fatal("rope_mrope: positions and sections are required");
    const MropeSections sec{sections[0], sections[1], sections[2], sections[3]};
    if (sec.t < 0 || sec.y < 0 || sec.x < 0 || sec.z < 0 || sec.t + sec.y + sec.x + sec.z != rope_dims / 2)
        fatal("rope_mrope: sections {{ {}, {}, {}, {} }} must be non-negative and sum to rope_dims / 2 ({})", sec.t,
              sec.y, sec.x, sec.z, rope_dims / 2);

    const int64_t n_rows = n_tokens * n_heads;
    const int half_rope = int(rope_dims / 2);
    const int half_dim = int(head_dim / 2);
    const float theta_scale = std::pow(freq_base, -2.0f / float(rope_dims));
    const bool inplace = (x == out);

    const int work_pairs = inplace ? half_rope : half_dim;
    const int block_x = std::min(kRopeBlockSize, AM_PAD(work_pairs, WARP_SIZE));
    const int grid_y = (work_pairs + block_x - 1) / block_x;
    const dim3 grid(unsigned(n_rows), unsigned(grid_y), 1);

    if (inplace)
        k_rope_neox<true, true, false><<<grid, block_x, 0, stream>>>(x, positions, out, int(n_heads), int(head_dim),
                                                                     half_rope, theta_scale, n_tokens, sec, nullptr);
    else
        k_rope_neox<false, true, false><<<grid, block_x, 0, stream>>>(x, positions, out, int(n_heads), int(head_dim),
                                                                      half_rope, theta_scale, n_tokens, sec, nullptr);

    gpu::check_last_error("rope_mrope");
}

} // namespace am::kernels
