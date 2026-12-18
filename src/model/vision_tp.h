#pragma once

// Common tensor-parallel slice helper for the vision towers' matmul weights (Qwen4 and NemoChonk). Slices are
// 16-aligned so float matmul K rows stay aligned; quantized types also check their block divisibility in upload.

#include <algorithm>
#include <cstdint>

namespace am::vision {

constexpr int64_t kFloatMatmulAlign = 16;

struct TpSlice {
    int64_t start = 0;
    int64_t count = 0;
};

// Splits a 16-aligned dimension (such as ffn = 4304) into `tp_size` 16-aligned slices for float matmul K alignment.
inline TpSlice tp_aligned_slice(int64_t total, int tp_rank, int tp_size) {
    if (tp_size <= 1)
        return {0, total};
    const int64_t blocks = total / kFloatMatmulAlign;
    const int64_t base = blocks / tp_size;
    const int64_t rem = blocks % tp_size;
    const int64_t start = (int64_t(tp_rank) * base + std::min<int64_t>(tp_rank, rem)) * kFloatMatmulAlign;
    const int64_t count = (base + (tp_rank < rem ? 1 : 0)) * kFloatMatmulAlign;
    return {start, count};
}

} // namespace am::vision
