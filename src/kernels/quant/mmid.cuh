#pragma once

// Route compaction for routed MMQ. The output layout is ggml's mm_ids_helper (llama.cpp mmid.cu at commit
// c59af87cb91392d754ec61674829e3cd2644682c, MIT license); the sort is a counting sort, so its cost doesn't grow with
// the matrices a bank holds, only with the ones a call uses.

#include <cstddef>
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

// Sorts the n_rows = n_tokens * n_routes routes in ids into compact columns, matrix by matrix in the order of each
// matrix's first route, and each matrix's routes in route order:
//   ids_src1_inv[r]: the compact column of route r
//   ids_dst[c]: the route of compact column c
//   tile_spec: the first ceil(n_rows / tile_width) entries describe the tiles at the columns that are multiples of
//     tile_width, the next max_used entries hold at most one extra tile per used matrix, in the same order.
// The layout depends only on which routes share a matrix, not on the matrix ids. Routes with an id < 0 or
// >= n_matrices sort after all others into empty tiles, so MMQ skips them. A call routing to more than max_used
// matrices traps. One block; `ws` holds route_sort_workspace_bytes().
size_t route_sort_workspace_bytes(int64_t n_matrices, int64_t max_used);
void route_sort(const int32_t* ids, int32_t* ids_src1_inv, int32_t* ids_dst, MmidTileSpec* tile_spec, void* ws,
                int n_matrices, int max_used, int n_rows, int tile_width, cudaStream_t stream);

} // namespace am::kernels
