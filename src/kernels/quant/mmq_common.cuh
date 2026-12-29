#pragma once

// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// files ggml/src/ggml-cuda/mmq.cuh and mmq-config-ampere.cuh. MIT license, Copyright (c) 2023-2026 The ggml authors.
// Trimmed to NVIDIA SM 7.5+ (int8 tensor cores) and the quant types of quant_types.h.

#include "kernels/quant/common.cuh"

namespace am::kernels {

#define MMQ_ITER_K 256

// How the activation blocks store their scales; each weight type reads one layout.
enum MmqDsLayout {
    MMQ_Q8_1_DS_LAYOUT_D4,  // 1 float scale per 32 values
    MMQ_Q8_1_DS_LAYOUT_DS4, // 1 half scale + 1 half partial sum per 32 values
};

// The same for the few-row MMQ, whose activations also follow the order in which a type's decoder yields its values.
enum class MmqFewLayout {
    d4,
    ds4,
    d4_nvfp4, // d4 with a thread's 4 values being 2m, 2m + 8, 2m + 1, 2m + 9 of 16 (2 bytes of block_nvfp4)
};

static constexpr int QK8_1_MMQ = 4 * QK8_1;

// Activations for MMQ: blocks of 128 values, transposed so a tile of columns is one contiguous copy to shared
// memory. The 16 bytes of padding per block avoid bank conflicts and hold the scales and partial sums.
struct block_q8_1_mmq {
    union {
        float d4[4];
        half2 ds4[4];
    };
    int8_t qs[QK8_1_MMQ];
};
static_assert(sizeof(block_q8_1_mmq) == QK8_1_MMQ + 4 * sizeof(half2));
static_assert(sizeof(block_q8_1_mmq) == 4 * sizeof(block_q8_1));

// Shared memory tiles: the K dimension of a tile holds 1*MMQ_TILE_NE_K (y) or 2*MMQ_TILE_NE_K (x, typically) 32 bit
// elements of quantized data, padded against bank conflicts to K % 8 == 4.
#define MMQ_TILE_NE_K 32

// block_q8_1_mmq has 128 8-bit ints == 32 32-bit ints + 4 32-bit scales
#define MMQ_TILE_Y_K (MMQ_TILE_NE_K + MMQ_TILE_NE_K / QI8_1)

// Shared memory row layout of the weight tile.
enum MmqSramLayout {
    MMQ_SRAM_LAYOUT_Q8_0,
    MMQ_SRAM_LAYOUT_Q8_1,
    MMQ_SRAM_LAYOUT_Q6_K,
    MMQ_SRAM_LAYOUT_Q3_K, // one scale per 16 values
};

static constexpr __host__ __device__ int mmq_sram_stride(MmqSramLayout layout) {
    switch (layout) {
    case MMQ_SRAM_LAYOUT_Q8_0:
        return 2 * MMQ_TILE_NE_K + 2 * MMQ_TILE_NE_K / QI8_0 + 4;
    case MMQ_SRAM_LAYOUT_Q8_1:
        return 2 * MMQ_TILE_NE_K + 2 * MMQ_TILE_NE_K / QI8_1 + 4;
    case MMQ_SRAM_LAYOUT_Q6_K:
        return 2 * MMQ_TILE_NE_K + MMQ_TILE_NE_K / QI6_K + MMQ_TILE_NE_K / 8 + 7;
    case MMQ_SRAM_LAYOUT_Q3_K:
        return 2 * MMQ_TILE_NE_K + MMQ_TILE_NE_K / 2 + 4;
    }
    return -1;
}
static_assert(mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_0) % 8 == 4);
static_assert(mmq_sram_stride(MMQ_SRAM_LAYOUT_Q8_1) % 8 == 4);
static_assert(mmq_sram_stride(MMQ_SRAM_LAYOUT_Q6_K) % 8 == 4);
static_assert(mmq_sram_stride(MMQ_SRAM_LAYOUT_Q3_K) % 8 == 4);

// ---------------------------------------------------------------------------------------------------------------------
// Tile configs. They change only speed, register pressure and shared memory use, never results.

struct MmqConfig {
    int nthreads;  // threads per block
    int occupancy; // targeted blocks per SM
    int I;         // tile height in weight rows (dst columns)
    int J;         // tile width in activation rows (tokens); 0 if (J, fallback) has no config on this architecture
    bool stream_k; // stream-k decomposition instead of one block per tile

    constexpr __host__ __device__ int rows_per_warp() const { return J >= 48 && J % 16 == 0 ? 32 : 16; }
};

// ggml's mmq-config-ampere.cuh, which covers every architecture from Volta on and every type here.
// fallback: the weight has a row count that isn't a multiple of 128, so the last tile is partial.
static constexpr __host__ __device__ MmqConfig mmq_config(int J, bool fallback) {
    const bool ok = J == 8 || J == 16 || J == 32 || J == 64 || J == 128 ||
                    (!fallback && (J == 24 || J == 40 || J == 48 || J == 80 || J == 96 || J == 112));
    return {256, 1, 128, ok ? J : 0, true};
}

// The same, in the device code's terms (ggml's tables are per type).
static constexpr __device__ MmqConfig mmq_get_config(QuantType /*type*/, int J, bool fallback) {
    return mmq_config(J, fallback);
}

static inline bool mmq_needs_fallback(int64_t nrows_x) {
    return nrows_x % 128 != 0;
}

// Row i of the weight tile that starts at block kbx0.
template <typename block_t>
static __device__ __forceinline__ const block_t* mmq_x_row(const char* __restrict__ x, const int kbx0, const int i,
                                                           const int stride) {
    return (const block_t*)x + kbx0 + i * stride;
}

} // namespace am::kernels
