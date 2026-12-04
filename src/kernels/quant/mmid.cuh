#pragma once

// Route compaction for routed MMQ, ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, files ggml/src/ggml-cuda/mmid.cu and mmid.cuh. MIT license,
// Copyright (c) 2023-2026 The ggml authors.

#include <cstdint>
#include <driver_types.h>

namespace am::kernels {

// One MMQ column tile: columns [col_low, col_high) of the compact activations, all routed to `expert`.
struct MmidTileSpec {
    int32_t expert;
    int32_t col_low;
    int32_t col_high;
    int32_t padding;
};
static_assert(sizeof(MmidTileSpec) == 16);

// Sorts the n_tokens * n_routes routes in ids by matrix into compact columns:
//   ids_src1_inv[t * n_routes + j]: the compact column of route (t, j)
//   ids_dst[c]: the dst row t * n_routes + j of compact column c
//   tile_spec: the first ceil(n_tokens * n_routes / tile_width) entries describe the tiles at the columns that are
//     multiples of tile_width, the next n_experts entries hold at most one extra tile per matrix between them.
// Routes with a negative id sort after all others into empty tiles, so MMQ skips them.
void launch_mm_ids_helper(const int32_t* ids, int32_t* ids_src1_inv, int32_t* ids_dst, MmidTileSpec* tile_spec,
                          int n_experts, int n_tokens, int n_routes, int tile_width, cudaStream_t stream);

// Lets the helper use all of the device's shared memory; once per device at startup.
void mm_ids_helper_init();

} // namespace am::kernels
