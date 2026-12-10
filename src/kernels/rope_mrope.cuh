#pragma once

// IMROPE (ggml GGML_ROPE_TYPE_IMROPE) section selection for one rotated pair. Shared by rope_mrope and the pooled
// indexer key rotation in qsa_pool_keys, which must agree bit for bit with it.
// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, ggml/src/ggml-cuda/rope.cu (rope_mrope_pos_idx). MIT license,
// Copyright (c) 2023-2026 The ggml authors.

#include <cstdint>

namespace am::kernels {

// Section values of a position: t (temporal), y (height), x (width), z (unused while z == 0).
struct MropeSections {
    int32_t t = 0;
    int32_t y = 0;
    int32_t x = 0;
    int32_t z = 0;
};

// The section of rotated pair p: y when p % 3 == 1, x when p % 3 == 2, t when p % 3 == 0 (ggml's IMROPE rule).
__device__ __forceinline__ int mrope_section_of_pair(int p, MropeSections s) {
    const int sect_dims = s.t + s.y + s.x + s.z;
    const int sector = p % sect_dims;
    if (sector % 3 == 1 && sector < 3 * s.y)
        return 1;
    if (sector % 3 == 2 && sector < 3 * s.x)
        return 2;
    if (sector % 3 == 0 && sector < 3 * s.t)
        return 0;
    return 3;
}

} // namespace am::kernels
