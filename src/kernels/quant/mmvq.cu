// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/mmvq.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.
// Trimmed to NVIDIA SM 7.5+ and the quant types of quant_types.h. Changes: no fusion, no PDL; routes with a negative
// id are skipped; a last row group that would read past the matrix moves back into it instead. The
// GB10 and Orin parameter tables are dropped (those devices use the generic one). Warps per block and rows per block
// are the plan mmvq_plan picks for the shape instead of the kernel's template arguments.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/pdl.cuh"
#include "kernels/quant/mmvq.cuh"
#include "kernels/quant/quant_traits.cuh"
#include "kernels/quant/quant_types.h"

namespace am::kernels {

namespace {

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_TURING,
};

mmvq_parameter_table_id get_device_table_id(int arch) {
    return arch < CC_AMPERE ? MMVQ_PARAMETERS_TURING : MMVQ_PARAMETERS_GENERIC;
}

mmvq_parameter_table_id current_table_id() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    return get_device_table_id(highest_compiled_arch(info.cc_major * 100 + info.cc_minor * 10));
}

constexpr bool is_k_quant(QuantType type) {
    return type == QuantType::Q4_K || type == QuantType::Q5_K || type == QuantType::Q6_K;
}

constexpr int calc_nwarps(QuantType type, int ncols_dst, mmvq_parameter_table_id table_id) {
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1)
            return is_k_quant(type) ? 2 : 4;
        return ncols_dst <= 4 ? 4 : ncols_dst <= 8 ? 2 : 1;
    }
    return ncols_dst <= 4 ? 4 : ncols_dst <= 8 ? 2 : 1;
}

// Rows per block by how much of a row the block covers in one K pass. One row per block is the default; when one
// warp's pass spans the whole row (small K) each warp takes its own row, and when one block pass spans it (Q6_K and
// Q5_K rows of 2048) two rows per block double the loads in flight. Each of these splits a row's K over the same
// lanes in the same order as one row per block, so the bits do not change. At more than one token the block splits K
// across all its warps over two rows (the historical table).
template <QuantType type>
MmvqPlan plan_for(int ncols_dst, int64_t n_in, mmvq_parameter_table_id table_id) {
    using T = QuantTraits<type>;
    const int nwarps = calc_nwarps(type, ncols_dst, table_id);
    if (ncols_dst != 1)
        return {nwarps, 2};
    const int blocks_per_row_x = int(n_in) / T::qk;
    const int blocks_per_warp_pass = T::vdr_mmvq * WARP_SIZE / T::qi;
    if (nwarps > 1 && blocks_per_row_x <= blocks_per_warp_pass)
        return {nwarps, nwarps};
    return {nwarps, blocks_per_row_x <= nwarps * blocks_per_warp_pass ? 2 : 1};
}

// The warps of a block that work on one row, and how many warps' partial sums a row's owner reads back.
constexpr __host__ __device__ int mmvq_warps_per_row(int ncols_dst, int nwarps, int rows_per_block) {
    return ncols_dst == 1 && rows_per_block == nwarps ? 1 : nwarps;
}
constexpr __host__ __device__ int mmvq_shared_warps(int ncols_dst, int nwarps, int rows_per_block) {
    return mmvq_warps_per_row(ncols_dst, nwarps, rows_per_block) - 1 > 0
               ? mmvq_warps_per_row(ncols_dst, nwarps, rows_per_block) - 1
               : 1;
}

// One row group of one matrix: compute `rows_per_block` rows starting at `block * rows_per_block`. Shared among the
// kernels below so the single and the paired launch run the same per-row code.
//
// The block's warps split each row's K. The single exception is the single-token plan whose rows_per_block is the
// block's warp count (small K, where one warp iteration covers a whole row): then each warp takes one row instead,
// which is what that plan is for and leaves no warp idle. Either way a row's products are summed by the same lanes
// in the same order.
template <QuantType type, int ncols_dst, int nwarps, int rows_per_block>
__device__ __forceinline__ void mmvq_row_group(
    const void* __restrict__ vx, const block_q8_1* __restrict__ y, float* __restrict__ dst, uint32_t ncols_x,
    uint32_t nrows_x, uint32_t stride_row_x, uint32_t stride_col_y, uint32_t stride_col_dst, uint32_t dst_offset,
    int channel_x, uint32_t stride_channel_x, uint32_t block, float out_scale,
    float (&tmp_shared)[mmvq_shared_warps(ncols_dst, nwarps, rows_per_block)][ncols_dst][rows_per_block][WARP_SIZE]) {
    using T = QuantTraits<type>;
    constexpr int qk = T::qk;
    constexpr int qi = T::qi;
    constexpr int vdr = T::vdr_mmvq;
    constexpr int warp_size = WARP_SIZE;
    constexpr int warps_per_row = mmvq_warps_per_row(ncols_dst, nwarps, rows_per_block);
    constexpr int rows_per_thread = warps_per_row == nwarps ? rows_per_block : 1;
    static_assert(nwarps % warps_per_row == 0);
    static_assert(rows_per_block % (nwarps / warps_per_row) == 0);

    const int row_group = rows_per_block * int(block);
    // A last row group past the end moves back into the matrix and writes only its own rows; matrices with fewer
    // rows than rows_per_block clamp their extra lanes to the last valid row.
    const int row0_x = rows_per_block == 1 ? row_group : max(min(row_group, int(nrows_x) - rows_per_block), 0);
    const int row_i = (int(threadIdx.y) / warps_per_row) * rows_per_thread;
    const int warps_in_row = int(threadIdx.y) % warps_per_row;
    const int tid = warps_in_row * warp_size + threadIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warps_per_row * warp_size / qi;
    const int chan_offset = channel_x * int(stride_channel_x);
    int row_kbx[rows_per_thread];
#pragma unroll
    for (int i = 0; i < rows_per_thread; ++i)
        row_kbx[i] = chan_offset + min(row0_x + row_i + i, int(nrows_x) - 1) * int(stride_row_x);

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_thread] = {{0.0f}};

    // Two iterations in flight for the one-row plan at one token: its weight loads of the next K chunk overlap the
    // current dot products, which is what a long row (8192 values, one CTA per row) is otherwise waiting on. At more
    // tokens or with more rows per thread those rows already provide the overlap, and the unroll measured slower there
    // (it cost the LM head 3%). The per-thread accumulation order is unchanged either way.
#pragma unroll(ncols_dst == 1 && rows_per_block == 1 ? 2 : 1)
    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi / vdr));

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_thread; ++i) {
                tmp[j][i] += T::vec_dot(vx, &y[j * stride_col_y + kby], row_kbx[i] + kbx, kqs);
            }
        }
    }

    if (warps_in_row > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_thread; ++i) {
                tmp_shared[warps_in_row - 1][j][row_i + i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (warps_in_row > 0) {
        return;
    }

    const int row = row0_x + row_i;
    dst += int(dst_offset) + row;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_thread; ++i) {
#pragma unroll
            for (int l = 0; l < warps_per_row - 1; ++l) {
                tmp[j][i] += tmp_shared[l][j][row_i + i][threadIdx.x];
            }

            tmp[j][i] = warp_reduce_sum<warp_size, true>(tmp[j][i]);

            if (threadIdx.x == i && (rows_per_block == 1 || (row + i >= row_group && row + i < int(nrows_x)))) {
                dst[j * stride_col_dst + i] = tmp[j][i] * out_scale;
            }
        }
    }
}

template <QuantType type, int ncols_dst, int nwarps, int rows_per_block>
__launch_bounds__(nwarps* WARP_SIZE, 1) __global__
    void mul_mat_vec_q_kernel(const void* __restrict__ vx, const int64_t* __restrict__ x_offsets,
                              const void* __restrict__ vy, const int32_t* __restrict__ ids, float* __restrict__ dst,
                              const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t stride_row_x,
                              const uint32_t stride_col_y, const uint32_t stride_col_dst,
                              const uint32_t stride_channel_x, const uint32_t stride_channel_dst,
                              const uint32_t stride_channel_y, const OutScale out_scale) {
    __shared__ float tmp_shared[mmvq_shared_warps(ncols_dst, nwarps, rows_per_block)][ncols_dst][rows_per_block]
                               [WARP_SIZE];

    // With ids each block row (blockIdx.y) is one route of the only token.
    const uint32_t channel_dst = blockIdx.y;
    pdl_wait();
    const int channel_x = ids ? ids[channel_dst] : 0;
    if (channel_x < 0)
        return;
    const int64_t x_byte_off = (ids && x_offsets) ? x_offsets[channel_x] : 0;
    const void* vx_cur = static_cast<const char*>(vx) + x_byte_off;
    const int eff_channel = (ids && x_offsets) ? 0 : channel_x;
    const uint32_t dst_offset = ids ? channel_dst * stride_channel_dst : 0u;
    const block_q8_1* y_cur = ((const block_q8_1*)vy) + (ids ? channel_dst * stride_channel_y : 0u);
    const float sc = ids ? out_scale.routed(channel_dst, channel_x) : out_scale.dense;
    mmvq_row_group<type, ncols_dst, nwarps, rows_per_block>(vx_cur, y_cur, dst, ncols_x, nrows_x, stride_row_x,
                                                            stride_col_y, stride_col_dst, dst_offset, eff_channel,
                                                            stride_channel_x, blockIdx.x, sc, tmp_shared);
}

// Up to kMmvqMultiMax matrices on one q8_1 activation in one launch. `blocks_end` holds the exclusive cumulative
// row-group counts for matrices 0..n_matrices-1.
struct MmvqMultiParams {
    const void* vx[kMmvqMultiMax];
    float* dst[kMmvqMultiMax];
    uint32_t nrows_x[kMmvqMultiMax];
    uint32_t stride_col_dst[kMmvqMultiMax];
    uint32_t blocks_end[kMmvqMultiMax];
    float out_scale[kMmvqMultiMax];
};

template <QuantType type, int ncols_dst, int nwarps, int rows_per_block>
__launch_bounds__(nwarps* WARP_SIZE, 1) __global__
    void mul_mat_vec_q_multi_kernel(const MmvqMultiParams p, const void* __restrict__ vy, const uint32_t ncols_x,
                                    const uint32_t stride_row_x, const uint32_t stride_col_y, const int n_matrices) {
    __shared__ float tmp_shared[mmvq_shared_warps(ncols_dst, nwarps, rows_per_block)][ncols_dst][rows_per_block]
                               [WARP_SIZE];

    const uint32_t block = blockIdx.x;
    int m = 0;
    for (; m + 1 < n_matrices && block >= p.blocks_end[m]; ++m) {
    }
    const uint32_t local_block = m == 0 ? block : block - p.blocks_end[m - 1];
    pdl_wait();
    mmvq_row_group<type, ncols_dst, nwarps, rows_per_block>(p.vx[m], (const block_q8_1*)vy, p.dst[m], ncols_x,
                                                            p.nrows_x[m], stride_row_x, stride_col_y,
                                                            p.stride_col_dst[m], 0u, 0, 0u, local_block, p.out_scale[m],
                                                            tmp_shared);
}

// Routed matmul for several tokens. Grid: (row groups, routes), block: (warp_size, tokens); each warp handles one
// token on its own, so there is no shared memory reduction.
template <QuantType type, int c_rows_per_block>
__launch_bounds__(MMVQ_MAX_BATCH_SIZE* WARP_SIZE, 1) __global__
    void mul_mat_vec_q_moe_kernel(const void* __restrict__ vx, const int64_t* __restrict__ x_offsets,
                                  const void* __restrict__ vy, const int32_t* __restrict__ ids, float* __restrict__ dst,
                                  const uint32_t ncols_x, const uint32_t nrows_x, const uint32_t stride_row_x,
                                  const uint32_t stride_col_y, const uint32_t stride_col_dst,
                                  const uint32_t stride_channel_x, const uint32_t stride_channel_dst,
                                  const uint32_t stride_channel_y, const uint32_t ncols_dst, const uint32_t ids_stride,
                                  const OutScale out_scale) {
    using T = QuantTraits<type>;
    constexpr int qk = T::qk;
    constexpr int qi = T::qi;
    constexpr int vdr = T::vdr_mmvq;
    constexpr int warp_size = WARP_SIZE;

    const uint32_t token_idx = threadIdx.y;
    const int row0 = c_rows_per_block * blockIdx.x;
    const int row0_x = max(min(row0, int(nrows_x) - c_rows_per_block), 0); // as in mul_mat_vec_q_kernel
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    pdl_wait();
    const uint32_t channel_x = ids[channel_dst + token_idx * ids_stride];
    if (int32_t(channel_x) < 0)
        return;

    const block_q8_1* y = ((const block_q8_1*)vy) + token_idx * stride_col_y + channel_dst * stride_channel_y;
    const int64_t x_byte_off = x_offsets ? x_offsets[channel_x] : 0;
    const void* vx_cur = static_cast<const char*>(vx) + x_byte_off;
    const int chan_offset = x_offsets ? 0 : int(channel_x * stride_channel_x);
    int row_kbx[c_rows_per_block];
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i)
        row_kbx[i] = chan_offset + min(row0_x + i, int(nrows_x) - 1) * int(stride_row_x);

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += T::vec_dot(vx_cur, &y[kby], row_kbx[i] + kbx, kqs);
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
    }

    const int row = row0_x + int(threadIdx.x);
    if (threadIdx.x < c_rows_per_block && row >= row0 && row < int(nrows_x)) {
        const float sc = out_scale.routed(channel_dst + token_idx * ids_stride, channel_x);
        dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row] = tmp[threadIdx.x] * sc;
    }
}

template <QuantType type, int ncols_dst, int nwarps, int rows_per_block>
void launch_mmvq(const MmvqArgs& a, cudaStream_t stream) {
    const dim3 block_nums(unsigned((a.nrows_x + rows_per_block - 1) / rows_per_block),
                          a.ids ? unsigned(a.nchannels_dst) : 1u, 1);
    const dim3 block_dims(WARP_SIZE, unsigned(nwarps), 1);
    launch_pdl(mul_mat_vec_q_kernel<type, ncols_dst, nwarps, rows_per_block>, block_nums, block_dims, 0, stream, a.x,
               a.x_offsets, a.y, a.ids, a.dst, a.ncols_x, a.nrows_x, a.stride_row_x, a.stride_col_y, a.stride_col_dst,
               a.stride_channel_x, a.stride_channel_dst, a.stride_channel_y, a.out_scale);
}

// The plans the shape gate times and the dispatch can return, instantiated per token count: 2-8 warps and 1-4 rows
// per block, the rows dividing the warps.
template <QuantType type, int ncols_dst, int nwarps>
void launch_mmvq_rows(const MmvqArgs& a, int rows_per_block, cudaStream_t stream) {
    if (rows_per_block == 1) {
        launch_mmvq<type, ncols_dst, nwarps, 1>(a, stream);
        return;
    }
    if constexpr (nwarps >= 2 && nwarps % 2 == 0) {
        if (rows_per_block == 2) {
            launch_mmvq<type, ncols_dst, nwarps, 2>(a, stream);
            return;
        }
    }
    if constexpr (nwarps >= 4 && nwarps % 4 == 0) {
        if (rows_per_block == 4) {
            launch_mmvq<type, ncols_dst, nwarps, 4>(a, stream);
            return;
        }
    }
    fatal("mul_mat_vec_q: no kernel for {} warps and {} rows per block", nwarps, rows_per_block);
}

template <QuantType type, int ncols_dst, int nwarps, int rows_per_block>
void launch_mmvq_multi(const MmvqMultiArgs& a, cudaStream_t stream) {
    MmvqMultiParams p{};
    uint32_t total_blocks = 0;
    for (int m = 0; m < a.n_matrices; ++m) {
        p.vx[m] = a.x[m];
        p.dst[m] = a.dst[m];
        p.nrows_x[m] = uint32_t(a.nrows_x[m]);
        p.stride_col_dst[m] = uint32_t(a.stride_col_dst[m]);
        p.out_scale[m] = a.out_scale[m];
        total_blocks += uint32_t((a.nrows_x[m] + rows_per_block - 1) / rows_per_block);
        p.blocks_end[m] = total_blocks;
    }
    const dim3 block_nums(total_blocks, 1, 1);
    const dim3 block_dims(WARP_SIZE, unsigned(nwarps), 1);
    launch_pdl(mul_mat_vec_q_multi_kernel<type, ncols_dst, nwarps, rows_per_block>, block_nums, block_dims, 0, stream,
               p, a.y, uint32_t(a.ncols_x), uint32_t(a.stride_row_x), uint32_t(a.stride_col_y), a.n_matrices);
}

template <QuantType type, int ncols_dst, int nwarps>
void launch_mmvq_multi_rows(const MmvqMultiArgs& a, int rows_per_block, cudaStream_t stream) {
    if (rows_per_block == 1) {
        launch_mmvq_multi<type, ncols_dst, nwarps, 1>(a, stream);
        return;
    }
    if constexpr (nwarps >= 2 && nwarps % 2 == 0) {
        if (rows_per_block == 2) {
            launch_mmvq_multi<type, ncols_dst, nwarps, 2>(a, stream);
            return;
        }
    }
    if constexpr (nwarps >= 4 && nwarps % 4 == 0) {
        if (rows_per_block == 4) {
            launch_mmvq_multi<type, ncols_dst, nwarps, 4>(a, stream);
            return;
        }
    }
    fatal("mul_mat_vec_q_multi: no kernel for {} warps and {} rows per block", nwarps, rows_per_block);
}

template <QuantType type, int ncols_dst>
void launch_mmvq_multi_plan(const MmvqMultiArgs& a, MmvqPlan plan, cudaStream_t stream) {
    if constexpr (ncols_dst <= 4) {
        switch (plan.nwarps) {
        case 2:
            launch_mmvq_multi_rows<type, ncols_dst, 2>(a, plan.rows_per_block, stream);
            return;
        case 4:
            launch_mmvq_multi_rows<type, ncols_dst, 4>(a, plan.rows_per_block, stream);
            return;
        default:
            break;
        }
    } else if (plan.nwarps == 2 && plan.rows_per_block == 2) {
        launch_mmvq_multi<type, ncols_dst, 2, 2>(a, stream);
        return;
    }
    fatal("mul_mat_vec_q_multi: no kernel for {} warps and {} rows per block", plan.nwarps, plan.rows_per_block);
}

template <QuantType type>
void mul_mat_vec_q_multi_type(const MmvqMultiArgs& a, MmvqPlan plan, cudaStream_t stream) {
    switch (a.ncols_dst) {
    case 1:
        launch_mmvq_multi_plan<type, 1>(a, plan, stream);
        return;
    case 2:
        launch_mmvq_multi_plan<type, 2>(a, plan, stream);
        return;
    case 3:
        launch_mmvq_multi_plan<type, 3>(a, plan, stream);
        return;
    case 4:
        launch_mmvq_multi_plan<type, 4>(a, plan, stream);
        return;
    case 5:
        launch_mmvq_multi_plan<type, 5>(a, plan, stream);
        return;
    case 6:
        launch_mmvq_multi_plan<type, 6>(a, plan, stream);
        return;
    case 7:
        launch_mmvq_multi_plan<type, 7>(a, plan, stream);
        return;
    case 8:
        launch_mmvq_multi_plan<type, 8>(a, plan, stream);
        return;
    default:
        fatal("mul_mat_vec_q_multi: {} tokens, at most {} supported", a.ncols_dst, MMVQ_MAX_BATCH_SIZE);
    }
}

template <QuantType type, int ncols_dst>
void launch_mmvq_plan(const MmvqArgs& a, MmvqPlan plan, cudaStream_t stream) {
    if constexpr (ncols_dst <= 4) {
        switch (plan.nwarps) {
        case 2:
            launch_mmvq_rows<type, ncols_dst, 2>(a, plan.rows_per_block, stream);
            return;
        case 4:
            launch_mmvq_rows<type, ncols_dst, 4>(a, plan.rows_per_block, stream);
            return;
        default:
            break;
        }
    } else if (plan.nwarps == 2 && plan.rows_per_block == 2) {
        // More than 4 tokens: the batch kernel's own layout (one warp per token) is above; this is the dense plan.
        launch_mmvq<type, ncols_dst, 2, 2>(a, stream);
        return;
    }
    fatal("mul_mat_vec_q: no kernel for {} warps and {} rows per block", plan.nwarps, plan.rows_per_block);
}

template <QuantType type>
void mul_mat_vec_q_type(const MmvqArgs& a, MmvqPlan plan, cudaStream_t stream) {
    if (a.ids && a.ncols_dst > 1) {
        constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
        const dim3 block_nums(unsigned((a.nrows_x + rows_per_block - 1) / rows_per_block), unsigned(a.nchannels_dst));
        const dim3 block_dims(WARP_SIZE, unsigned(a.ncols_dst));
        launch_pdl(mul_mat_vec_q_moe_kernel<type, rows_per_block>, block_nums, block_dims, 0, stream, a.x, a.x_offsets,
                   a.y, a.ids, a.dst, a.ncols_x, a.nrows_x, a.stride_row_x, a.stride_col_y, a.stride_col_dst,
                   a.stride_channel_x, a.stride_channel_dst, a.stride_channel_y, a.ncols_dst, a.ids_stride,
                   a.out_scale);
        return;
    }

    switch (a.ncols_dst) {
    case 1:
        launch_mmvq_plan<type, 1>(a, plan, stream);
        return;
    case 2:
        launch_mmvq_plan<type, 2>(a, plan, stream);
        return;
    case 3:
        launch_mmvq_plan<type, 3>(a, plan, stream);
        return;
    case 4:
        launch_mmvq_plan<type, 4>(a, plan, stream);
        return;
    case 5:
        launch_mmvq_plan<type, 5>(a, plan, stream);
        return;
    case 6:
        launch_mmvq_plan<type, 6>(a, plan, stream);
        return;
    case 7:
        launch_mmvq_plan<type, 7>(a, plan, stream);
        return;
    case 8:
        launch_mmvq_plan<type, 8>(a, plan, stream);
        return;
    default:
        fatal("mul_mat_vec_q: {} tokens, at most {} supported", a.ncols_dst, MMVQ_MAX_BATCH_SIZE);
    }
}

} // namespace

MmvqPlan mmvq_plan(QuantType type, int ncols_dst, int64_t n_in) {
    if (ncols_dst < 1 || ncols_dst > MMVQ_MAX_BATCH_SIZE)
        fatal("mmvq_plan: {} tokens, at most {} supported", ncols_dst, MMVQ_MAX_BATCH_SIZE);
    switch (type) {
#define AM_MMVQ_PLAN_CASE_(name)                                                                                       \
    case QuantType::name:                                                                                              \
        return plan_for<QuantType::name>(ncols_dst, n_in, current_table_id());
        AM_GPU_QUANT_TYPES(AM_MMVQ_PLAN_CASE_)
#undef AM_MMVQ_PLAN_CASE_
    default:
        fatal("mmvq_plan: no kernel for this quant type");
    }
}

void mul_mat_vec_q(const MmvqArgs& args, cudaStream_t stream, MmvqPlan plan) {
    if (plan.nwarps == 0)
        plan = mmvq_plan(args.type, args.ncols_dst, args.ncols_x);
    switch (args.type) {
#define AM_MMVQ_CASE_(name)                                                                                            \
    case QuantType::name:                                                                                              \
        mul_mat_vec_q_type<QuantType::name>(args, plan, stream);                                                       \
        break;
        AM_GPU_QUANT_TYPES(AM_MMVQ_CASE_)
#undef AM_MMVQ_CASE_
    default:
        fatal("mul_mat_vec_q: no kernel for this quant type");
    }
    gpu::check_last_error("mul_mat_vec_q");
}

bool mmvq_pair_fits(const MmvqArgs& a, const MmvqArgs& b) {
    return a.type == b.type && a.ncols_x == b.ncols_x && a.ncols_dst == b.ncols_dst &&
           a.stride_row_x == b.stride_row_x && a.stride_col_y == b.stride_col_y && a.y == b.y && a.ids == nullptr &&
           b.ids == nullptr && a.x_offsets == nullptr && b.x_offsets == nullptr;
}

void mul_mat_vec_q_multi(const MmvqMultiArgs& args, cudaStream_t stream) {
    if (args.n_matrices < 1 || args.n_matrices > kMmvqMultiMax)
        fatal("mul_mat_vec_q_multi: {} matrices (expected 1..{})", args.n_matrices, kMmvqMultiMax);
    const MmvqPlan plan = mmvq_plan(args.type, args.ncols_dst, args.ncols_x);
    switch (args.type) {
#define AM_MMVQ_MULTI_CASE_(name)                                                                                      \
    case QuantType::name:                                                                                              \
        mul_mat_vec_q_multi_type<QuantType::name>(args, plan, stream);                                                 \
        break;
        AM_GPU_QUANT_TYPES(AM_MMVQ_MULTI_CASE_)
#undef AM_MMVQ_MULTI_CASE_
    default:
        fatal("mul_mat_vec_q_multi: no kernel for this quant type");
    }
    gpu::check_last_error("mul_mat_vec_q_multi");
}

void mul_mat_vec_q_pair(const MmvqArgs& a, const MmvqArgs& b, cudaStream_t stream) {
    if (!mmvq_pair_fits(a, b))
        fatal("mul_mat_vec_q_pair: the two calls must be dense, share the weight row layout and read the same q8_1 "
              "activations");
    MmvqMultiArgs m{};
    m.type = a.type;
    m.y = a.y;
    m.ncols_x = a.ncols_x;
    m.ncols_dst = a.ncols_dst;
    m.stride_row_x = a.stride_row_x;
    m.stride_col_y = a.stride_col_y;
    m.n_matrices = 2;
    m.x[0] = a.x;
    m.x[1] = b.x;
    m.dst[0] = a.dst;
    m.dst[1] = b.dst;
    m.nrows_x[0] = a.nrows_x;
    m.nrows_x[1] = b.nrows_x;
    m.stride_col_dst[0] = a.stride_col_dst;
    m.stride_col_dst[1] = b.stride_col_dst;
    m.out_scale[0] = a.out_scale.dense;
    m.out_scale[1] = b.out_scale.dense;
    mul_mat_vec_q_multi(m, stream);
}

} // namespace am::kernels
