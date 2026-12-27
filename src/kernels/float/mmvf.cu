// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/mmvf.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.
// Trimmed to NVIDIA, F32, F16 and BF16 weights with fp32 activations; routed (ids) columns for expert banks and the
// multi-row (rows > 1, past ggml's 8 tokens) and fused multi-matrix matvec variants are automoe's own. Changes: no
// fusion of norms/projections, no PDL, no FP8 weights, no BF16 activations.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/float/mmvf.cuh"
#include "kernels/float/packed.cuh"
#include "kernels/pdl.cuh"
#include "kernels/quant/common.cuh"

#include <algorithm>

namespace am::kernels {

namespace {

__host__ __device__ constexpr int pow2_ceil(int n) {
    return n <= 1 ? 1 : 2 * pow2_ceil((n + 1) / 2);
}

// Sums S values over the lanes of a warp, S a power of two: each step, a lane keeps half of its values and adds its
// partner's copy of that half (once a lane holds one value, the remaining steps are plain shuffles). Afterwards a lane
// holds max(S / 32, 1) consecutive sums, from index `first`: about S shuffles, where reducing each value takes 5 S.
template <int S, int offset>
__device__ __forceinline__ void warp_reduce_halving(float* v, int lane, int& first) {
    if constexpr (offset > 0) {
        if constexpr (S > 1) {
            constexpr int H = S / 2;
            const bool upper = lane & offset;
#pragma unroll
            for (int i = 0; i < H; ++i) {
                const float keep = upper ? v[H + i] : v[i];
                const float give = upper ? v[i] : v[H + i];
                v[i] = keep + ggml_cuda_shfl_xor(give, offset);
            }
            if (upper)
                first += H;
            warp_reduce_halving<H, offset / 2>(v, lane, first);
        } else {
            v[0] += ggml_cuda_shfl_xor(v[0], offset);
            warp_reduce_halving<1, offset / 2>(v, lane, first);
        }
    }
}

// One block per `rows` rows and ncols_dst tokens (blockIdx.y picks the chunk of tokens; the last chunk may hold fewer,
// ncols_total in all). With rows == 1 this is ggml's kernel, reduction included, and takes all tokens in one chunk.
// With more rows, the rows share each load of y, which is what limits the one-row kernel past a few tokens; the
// partial sums then meet with a halving reduction in each warp and across the warps in shared memory.
template <typename T, int ncols_dst, int block_size, int rows, bool do_pdl_wait = true>
__device__ __forceinline__ void mul_mat_vec_f_body(const T* __restrict__ x, const float* __restrict__ y,
                                                   float* __restrict__ dst, const int ncols2, const int64_t stride_row,
                                                   const int64_t stride_col_y2, const int64_t stride_col_dst,
                                                   const int nrows, const int ncols_total) {
    const int row0 = blockIdx.x * rows;
    const int tid = threadIdx.x;
    // This chunk's tokens; past its last one, y's columns repeat the last and are not written.
    const int ncols = min(ncols_dst, ncols_total - int(blockIdx.y) * ncols_dst);
    y += int64_t(blockIdx.y) * ncols_dst * stride_col_y2 * 2;
    dst += int64_t(blockIdx.y) * ncols_dst * stride_col_dst;
    constexpr int warp_size = WARP_SIZE;

    extern __shared__ char data_mmv[];
    float* buf_iw = (float*)data_mmv;

    if (rows == 1 && block_size > warp_size) {
        if (tid < warp_size)
            buf_iw[tid] = 0.0f;
        __syncthreads();
    }

    // Rows past the matrix (multi-row tail) read its last row and are not written.
    const T* xr[rows];
#pragma unroll
    for (int r = 0; r < rows; ++r)
        xr[r] = x + int64_t(min(row0 + r, nrows - 1)) * stride_row;

    float sumf[rows][ncols_dst] = {};

    if constexpr (do_pdl_wait)
        pdl_wait();
    const float2* y2 = (const float2*)y;
    for (int col2 = tid; col2 < ncols2; col2 += block_size) {
        float2 tmpx[rows];
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            if constexpr (std::is_same_v<T, float>) {
                tmpx[r] = ((const float2*)xr[r])[col2];
            } else {
                const typename Packed2<T>::type b = ((const typename Packed2<T>::type*)xr[r])[col2];
                tmpx[r] = make_float2(float(b.x), float(b.y));
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float2 tmpy = y2[(rows == 1 ? j : min(j, ncols - 1)) * stride_col_y2 + col2];
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                sumf[r][j] += tmpx[r].x * tmpy.x;
                sumf[r][j] += tmpx[r].y * tmpy.y;
            }
        }
    }

    pdl_trigger();
    if constexpr (rows == 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            sumf[0][j] = warp_reduce_sum<warp_size>(sumf[0][j]);

            if (block_size > warp_size) {
                // one write per warp
                if (tid % warp_size == 0)
                    buf_iw[tid / warp_size] = sumf[0][j];
                __syncthreads();
                if (tid < warp_size) {
                    sumf[0][j] = buf_iw[tid];
                    sumf[0][j] = warp_reduce_sum<warp_size>(sumf[0][j]);
                }
                if (j < ncols_dst)
                    __syncthreads();
            }
        }

        if (tid >= ncols_dst)
            return;

        dst[tid * stride_col_dst + row0] = sumf[0][tid];
    } else {
        constexpr int n_sums = rows * ncols_dst;
        constexpr int n_pad = pow2_ceil(n_sums);
        const int warp = tid / warp_size, lane = tid % warp_size;
        const float (&sums)[n_sums] = reinterpret_cast<const float (&)[n_sums]>(sumf);
        float v[n_pad];
#pragma unroll
        for (int k = 0; k < n_pad; ++k)
            v[k] = k < n_sums ? sums[k] : 0.0f;
        int first = 0;
        warp_reduce_halving<n_pad, warp_size / 2>(v, lane, first);
        // With fewer than 32 sums, the lanes that differ only in the low bits hold the same ones: the lowest writes.
        constexpr int held = n_pad >= warp_size ? n_pad / warp_size : 1;
        constexpr int copies = n_pad >= warp_size ? 1 : warp_size / n_pad;
        if (lane % copies == 0) {
#pragma unroll
            for (int k = 0; k < held; ++k)
                if (first + k < n_sums)
                    buf_iw[warp * n_sums + first + k] = v[k];
        }
        __syncthreads();
        for (int k = tid; k < n_sums; k += block_size) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < block_size / warp_size; ++w)
                s += buf_iw[w * n_sums + k];
            const int r = k / ncols_dst, j = k % ncols_dst;
            if (row0 + r < nrows && j < ncols)
                dst[j * stride_col_dst + row0 + r] = s;
        }
    }
}

template <typename T, int ncols_dst, int block_size>
__global__ void mul_mat_vec_f_kernel(const T* __restrict__ x, const float* __restrict__ y, float* __restrict__ dst,
                                     const int ncols2, const int64_t stride_row, const int64_t stride_col_y2,
                                     const int64_t stride_col_dst, const int nrows, const int ncols_total) {
    mul_mat_vec_f_body<T, ncols_dst, block_size, 1>(x, y, dst, ncols2, stride_row, stride_col_y2, stride_col_dst, nrows,
                                                    ncols_total);
}

// __launch_bounds__ lets the compiler spend the registers to issue all of an iteration's loads before the products:
// otherwise it waits on each load of y in turn for some token counts, at up to 1.5x the time. (The one-row kernel is
// slower with it.)
template <typename T, int ncols_dst, int block_size, int rows>
__launch_bounds__(block_size, 1) __global__
    void mul_mat_vec_f_multi_kernel(const T* __restrict__ x, const float* __restrict__ y, float* __restrict__ dst,
                                    const int ncols2, const int64_t stride_row, const int64_t stride_col_y2,
                                    const int64_t stride_col_dst, const int nrows, const int ncols_total) {
    mul_mat_vec_f_body<T, ncols_dst, block_size, rows>(x, y, dst, ncols2, stride_row, stride_col_y2, stride_col_dst,
                                                       nrows, ncols_total);
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused multi-matrix matvec for decode. The fused matrices share the activation columns and the same type; their
// output rows are concatenated, and each block handles kFusedRows consecutive rows (from any of the matrices),
// loading each y fragment once for all of them. The reduction matches the multi-row kernel above.

constexpr int kFusedRows = 4;

int64_t mmvf_block_size(int64_t ncols);

struct MmvfFusedDesc {
    const void* x[MMVF_MAX_MATRICES];
    float* dst[MMVF_MAX_MATRICES];
    int64_t nrows[MMVF_MAX_MATRICES];
    int64_t stride_row[MMVF_MAX_MATRICES]; // in elements
    int64_t cum[MMVF_MAX_MATRICES + 1];
    const float* y;
    int64_t ncols_x;
    int64_t stride_col_y; // in floats
    int n_matrices;
    int ncols_dst;
    int64_t total_rows;
};

template <typename T, int ncols_dst, int block_size>
__launch_bounds__(block_size, 1) __global__ void mul_mat_vec_f_fused_kernel(const MmvfFusedDesc d) {
    constexpr int ROWS = kFusedRows;
    constexpr int warp_size = WARP_SIZE;
    const int tid = int(threadIdx.x);
    const int ncols2 = int(d.ncols_x / 2);
    const int64_t base = int64_t(blockIdx.x) * ROWS;

    const T* xrow[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int64_t row_gid = base + r;
        // Past the end, read the last row's data but do not write it.
        const int64_t gid = row_gid < d.total_rows ? row_gid : d.total_rows - 1;
        int m = 0;
#pragma unroll
        for (int k = 1; k < MMVF_MAX_MATRICES; ++k)
            if (k < d.n_matrices && gid >= d.cum[k])
                m = k;
        const int64_t row = gid - d.cum[m];
        xrow[r] = static_cast<const T*>(d.x[m]) + row * d.stride_row[m];
    }

    const float2* y2[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j)
        y2[j] = reinterpret_cast<const float2*>(d.y + int64_t(j) * d.stride_col_y);

    float sumf[ROWS][ncols_dst] = {};
    pdl_wait();
    for (int col2 = tid; col2 < ncols2; col2 += block_size) {
        float2 tmpx[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if constexpr (std::is_same_v<T, float>) {
                tmpx[r] = __ldg(reinterpret_cast<const float2*>(xrow[r]) + col2);
            } else {
                const unsigned raw = __ldg(reinterpret_cast<const unsigned*>(xrow[r]) + col2);
                const typename Packed2<T>::type b = *reinterpret_cast<const typename Packed2<T>::type*>(&raw);
                tmpx[r] = make_float2(float(b.x), float(b.y));
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const float2 tmpy = __ldg(y2[j] + col2);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                sumf[r][j] += tmpx[r].x * tmpy.x;
                sumf[r][j] += tmpx[r].y * tmpy.y;
            }
        }
    }

    pdl_trigger();
    extern __shared__ char data_mmv[];
    float* buf_iw = reinterpret_cast<float*>(data_mmv);
    constexpr int n_sums = ROWS * ncols_dst;
    constexpr int n_pad = pow2_ceil(n_sums);
    const int warp = tid / warp_size, lane = tid % warp_size;
    const float (&sums)[n_sums] = reinterpret_cast<const float (&)[n_sums]>(sumf);
    float v[n_pad];
#pragma unroll
    for (int k = 0; k < n_pad; ++k)
        v[k] = k < n_sums ? sums[k] : 0.0f;
    int first = 0;
    warp_reduce_halving<n_pad, warp_size / 2>(v, lane, first);
    constexpr int held = n_pad >= warp_size ? n_pad / warp_size : 1;
    constexpr int copies = n_pad >= warp_size ? 1 : warp_size / n_pad;
    if (lane % copies == 0) {
#pragma unroll
        for (int k = 0; k < held; ++k)
            if (first + k < n_sums)
                buf_iw[warp * n_sums + first + k] = v[k];
    }
    __syncthreads();
    for (int k = tid; k < n_sums; k += block_size) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < block_size / warp_size; ++w)
            s += buf_iw[w * n_sums + k];
        const int r = k / ncols_dst, j = k % ncols_dst;
        const int64_t row_gid = base + r;
        if (row_gid < d.total_rows) {
            int m = 0;
#pragma unroll
            for (int q = 1; q < MMVF_MAX_MATRICES; ++q)
                if (q < d.n_matrices && row_gid >= d.cum[q])
                    m = q;
            const int64_t row = row_gid - d.cum[m];
            d.dst[m][row + int64_t(j) * d.nrows[m]] = s;
        }
    }
}

template <typename T, int ncols_dst>
void launch_fused_bs(const MmvfFusedDesc& d, int block_size_best, unsigned grid_x, int nbytes_shared,
                     cudaStream_t stream) {
    const dim3 block_nums(grid_x, 1, 1);
    const dim3 block_dims(unsigned(block_size_best), 1, 1);
    const auto go = [&]<int block_size>() {
        launch_pdl(mul_mat_vec_f_fused_kernel<T, ncols_dst, block_size>, block_nums, block_dims, size_t(nbytes_shared),
                   stream, d);
    };
    switch (block_size_best) {
    case 32:
        go.template operator()<32>();
        break;
    case 64:
        go.template operator()<64>();
        break;
    case 96:
        go.template operator()<96>();
        break;
    case 128:
        go.template operator()<128>();
        break;
    case 160:
        go.template operator()<160>();
        break;
    case 192:
        go.template operator()<192>();
        break;
    case 224:
        go.template operator()<224>();
        break;
    case 256:
        go.template operator()<256>();
        break;
    default:
        fatal("mul_mat_vec_f_multi: bad block size {}", block_size_best);
    }
}

template <typename T>
void launch_fused(const MmvfFusedDesc& d, cudaStream_t stream) {
    const int block_size_best = int(mmvf_block_size(d.ncols_x));
    const int nbytes_shared =
        int(std::max<int64_t>(WARP_SIZE, int64_t(block_size_best) / WARP_SIZE * kFusedRows * d.ncols_dst)) * 4;
    const unsigned grid_x = unsigned((d.total_rows + kFusedRows - 1) / kFusedRows);
    switch (d.ncols_dst) {
    case 1:
        launch_fused_bs<T, 1>(d, block_size_best, grid_x, nbytes_shared, stream);
        break;
    case 2:
        launch_fused_bs<T, 2>(d, block_size_best, grid_x, nbytes_shared, stream);
        break;
    case 3:
        launch_fused_bs<T, 3>(d, block_size_best, grid_x, nbytes_shared, stream);
        break;
    case 4:
        launch_fused_bs<T, 4>(d, block_size_best, grid_x, nbytes_shared, stream);
        break;
    case 5:
        launch_fused_bs<T, 5>(d, block_size_best, grid_x, nbytes_shared, stream);
        break;
    case 6:
        launch_fused_bs<T, 6>(d, block_size_best, grid_x, nbytes_shared, stream);
        break;
    case 7:
        launch_fused_bs<T, 7>(d, block_size_best, grid_x, nbytes_shared, stream);
        break;
    case 8:
        launch_fused_bs<T, 8>(d, block_size_best, grid_x, nbytes_shared, stream);
        break;
    default:
        fatal("mul_mat_vec_f_multi: bad ncols_dst {}", d.ncols_dst);
    }
}

// The block size with the fewest iterations over a row, smallest first (ggml's choice for NVIDIA).
int64_t mmvf_block_size(int64_t ncols) {
    constexpr int warp_size = WARP_SIZE;
    int64_t block_size_best = warp_size;
    int64_t niter_best = (ncols + 2 * warp_size - 1) / (2 * warp_size);
    for (int64_t block_size = 2 * warp_size; block_size <= 256; block_size += warp_size) {
        const int64_t niter = (ncols + 2 * block_size - 1) / (2 * block_size);
        if (niter < niter_best) {
            niter_best = niter;
            block_size_best = block_size;
        }
    }
    return block_size_best;
}

template <typename T, int ncols_dst, int rows>
void launch(const MmvfArgs& a, int n_chunks, cudaStream_t stream) {
    constexpr int warp_size = WARP_SIZE;
    const int64_t block_size_best = mmvf_block_size(a.ncols_x);
    const int nbytes_shared = int(std::max<int64_t>(warp_size, block_size_best / warp_size * rows * ncols_dst)) * 4;
    const dim3 block_nums(unsigned((a.nrows_x + rows - 1) / rows), unsigned(n_chunks), 1);
    const dim3 block_dims(unsigned(block_size_best), 1, 1);
    const T* x = static_cast<const T*>(a.x);
    const int ncols2 = int(a.ncols_x / 2);
    const auto go = [&]<int block_size>() {
        const auto kernel = [] {
            if constexpr (rows == 1)
                return mul_mat_vec_f_kernel<T, ncols_dst, block_size>;
            else
                return mul_mat_vec_f_multi_kernel<T, ncols_dst, block_size, rows>;
        }();
        launch_pdl(kernel, block_nums, block_dims, size_t(nbytes_shared), stream, x, a.y, a.dst, ncols2, a.stride_row_x,
                   a.stride_col_y / 2, a.stride_col_dst, int(a.nrows_x), a.ncols_dst);
    };
    switch (block_size_best) {
    case 32:
        go.template operator()<32>();
        break;
    case 64:
        go.template operator()<64>();
        break;
    case 96:
        go.template operator()<96>();
        break;
    case 128:
        go.template operator()<128>();
        break;
    case 160:
        go.template operator()<160>();
        break;
    case 192:
        go.template operator()<192>();
        break;
    case 224:
        go.template operator()<224>();
        break;
    case 256:
        go.template operator()<256>();
        break;
    default:
        fatal("mul_mat_vec_f: bad block size {}", block_size_best);
    }
}

// Calls launch<T, first + i, rows> for the i with first + i == ncols.
template <typename T, int rows, int first, int... i>
void switch_ncols(const MmvfArgs& a, int ncols, int n_chunks, cudaStream_t stream, std::integer_sequence<int, i...>) {
    const bool found = ((ncols == first + i ? (launch<T, first + i, rows>(a, n_chunks, stream), true) : false) || ...);
    if (!found)
        fatal("mul_mat_vec_f: {} tokens", a.ncols_dst);
}

// Past ggml's limit, blocks of kMultiRows rows and chunks of at most kMultiMaxCols tokens, as even as they can be:
// kernels_matmul_bench measured these the fastest on the reference GPU.
constexpr int kMultiRows = 8;
constexpr int kMultiMaxCols = 16;

// A call's tokens split into multi_chunks(ncols) chunks of multi_cols(ncols) tokens (the last may hold fewer).
constexpr int multi_chunks(int ncols) {
    return (ncols + kMultiMaxCols - 1) / kMultiMaxCols;
}
constexpr int multi_cols(int ncols) {
    return (ncols + multi_chunks(ncols) - 1) / multi_chunks(ncols);
}
constexpr int min_multi_cols() {
    int m = kMultiMaxCols;
    for (int n = MMVF_ONE_ROW_MAX_BATCH_SIZE + 1; n <= MMVF_MAX_BATCH_SIZE; ++n)
        m = std::min(m, multi_cols(n));
    return m;
}
constexpr int kMultiMinCols = min_multi_cols();

// Routed launch: one block per (row group, token x route column) of the bank. A column is one matrix against one
// token's activations, so the block runs the multi-row body with one token. The grid's y dimension holds the columns,
// chunked to its limit; the pointer offsets a column reads are all computed here.
template <typename T, int block_size>
__launch_bounds__(block_size, 1) __global__
    void mul_mat_vec_f_ids_kernel(const T* __restrict__ x, const int64_t* __restrict__ x_offsets,
                                  const float* __restrict__ y, const int32_t* __restrict__ ids, float* __restrict__ dst,
                                  const int ncols2, const int64_t stride_row, const int64_t stride_channel_x,
                                  const int nrows, const int n_routes, const int64_t col0) {
    const int col = int(col0) + int(blockIdx.y);
    pdl_wait();
    const int e = ids[col];
    if (e < 0)
        return;
    const int token = col / n_routes;
    const T* xe = x_offsets ? reinterpret_cast<const T*>(reinterpret_cast<const char*>(x) + x_offsets[e])
                            : x + int64_t(e) * stride_channel_x;
    // ncols_total = blockIdx.y + 1 keeps the body's chunk arithmetic at this one column (it advances y and dst by
    // blockIdx.y * stride_col_y2 / stride_col_dst, both passed as 0).
    mul_mat_vec_f_body<T, 1, block_size, kMultiRows, false>(xe, y + int64_t(token) * 2 * ncols2,
                                                            dst + int64_t(col) * nrows, ncols2, stride_row, 0, 0, nrows,
                                                            int(blockIdx.y) + 1);
}

template <typename T>
void launch_ids(const MmvfArgs& a, cudaStream_t stream) {
    constexpr int warp_size = WARP_SIZE;
    const int64_t block_size_best = mmvf_block_size(a.ncols_x);
    const int nbytes_shared = int(std::max<int64_t>(warp_size, block_size_best / warp_size * kMultiRows)) * 4;
    const int64_t n_cols = int64_t(a.ncols_dst) * a.ids_stride;
    // grid.y holds at most 65535 columns; later chunks start at their column offset.
    constexpr int64_t kMaxCols = 65535;
    const T* x = static_cast<const T*>(a.x);
    const auto go = [&]<int block_size>() {
        for (int64_t c0 = 0; c0 < n_cols; c0 += kMaxCols) {
            const int cols = int(std::min(kMaxCols, n_cols - c0));
            const dim3 block_nums(unsigned((a.nrows_x + kMultiRows - 1) / kMultiRows), unsigned(cols), 1);
            launch_pdl(mul_mat_vec_f_ids_kernel<T, block_size>, block_nums, unsigned(block_size_best),
                       size_t(nbytes_shared), stream, x, a.x_offsets, a.y, a.ids, a.dst, int(a.ncols_x / 2),
                       a.stride_row_x, a.stride_channel_x, int(a.nrows_x), int(a.ids_stride), c0);
        }
    };
    switch (block_size_best) {
    case 32:
        go.template operator()<32>();
        break;
    case 64:
        go.template operator()<64>();
        break;
    case 96:
        go.template operator()<96>();
        break;
    case 128:
        go.template operator()<128>();
        break;
    case 160:
        go.template operator()<160>();
        break;
    case 192:
        go.template operator()<192>();
        break;
    case 224:
        go.template operator()<224>();
        break;
    case 256:
        go.template operator()<256>();
        break;
    default:
        fatal("mul_mat_vec_f: bad block size {}", block_size_best);
    }
}

template <typename T>
void switch_rows(const MmvfArgs& a, cudaStream_t stream) {
    if (a.ncols_dst <= MMVF_ONE_ROW_MAX_BATCH_SIZE) {
        switch_ncols<T, 1, 1>(a, a.ncols_dst, 1, stream,
                              std::make_integer_sequence<int, MMVF_ONE_ROW_MAX_BATCH_SIZE>{});
        return;
    }
    switch_ncols<T, kMultiRows, kMultiMinCols>(a, multi_cols(a.ncols_dst), multi_chunks(a.ncols_dst), stream,
                                               std::make_integer_sequence<int, kMultiMaxCols - kMultiMinCols + 1>{});
}

} // namespace

int64_t mul_mat_vec_f_blocks(int64_t nrows_x, int ncols_dst) {
    if (ncols_dst <= MMVF_ONE_ROW_MAX_BATCH_SIZE)
        return nrows_x;
    return (nrows_x + kMultiRows - 1) / kMultiRows * multi_chunks(ncols_dst);
}

void mul_mat_vec_f(const MmvfArgs& a, cudaStream_t stream) {
    if (a.ncols_dst < 1 || (a.ids == nullptr && a.ncols_dst > MMVF_MAX_BATCH_SIZE))
        fatal("mul_mat_vec_f: {} tokens", a.ncols_dst);
    if (a.ids != nullptr && a.ids_stride < 1)
        fatal("mul_mat_vec_f: {} routes", a.ids_stride);
    const auto dispatch = [&]<typename T>() {
        if (a.ids != nullptr)
            launch_ids<T>(a, stream);
        else
            switch_rows<T>(a, stream);
    };
    switch (a.type) {
    case QuantType::F32:
        dispatch.template operator()<float>();
        break;
    case QuantType::F16:
        dispatch.template operator()<__half>();
        break;
    case QuantType::BF16:
        dispatch.template operator()<nv_bfloat16>();
        break;
    default:
        fatal("mul_mat_vec_f: unsupported type");
    }
    gpu::check_last_error("mul_mat_vec_f");
}

void mul_mat_vec_f_multi(const MmvfMultiArgs& a, cudaStream_t stream) {
    if (a.n_matrices < 1 || a.n_matrices > MMVF_MAX_MATRICES)
        fatal("mul_mat_vec_f_multi: {} matrices (at most {})", a.n_matrices, MMVF_MAX_MATRICES);
    if (a.ncols_dst < 1 || a.ncols_dst > MMVF_ONE_ROW_MAX_BATCH_SIZE)
        fatal("mul_mat_vec_f_multi: {} tokens (supported 1..{})", a.ncols_dst, MMVF_ONE_ROW_MAX_BATCH_SIZE);
    if (a.ncols_x <= 0 || a.ncols_x % 2 != 0)
        fatal("mul_mat_vec_f_multi: n_in {} must be a positive even count", a.ncols_x);
    MmvfFusedDesc d{};
    d.y = a.y;
    d.ncols_x = a.ncols_x;
    d.stride_col_y = a.stride_col_y;
    d.n_matrices = a.n_matrices;
    d.ncols_dst = a.ncols_dst;
    d.cum[0] = 0;
    for (int m = 0; m < a.n_matrices; ++m) {
        if (a.nrows_x[m] < 1)
            fatal("mul_mat_vec_f_multi: matrix {} has {} rows", m, a.nrows_x[m]);
        d.x[m] = a.x[m];
        d.dst[m] = a.dst[m];
        d.nrows[m] = a.nrows_x[m];
        d.stride_row[m] = a.stride_row_x[m];
        d.cum[m + 1] = d.cum[m] + a.nrows_x[m];
    }
    d.total_rows = d.cum[a.n_matrices];
    const auto dispatch = [&]<typename T>() { launch_fused<T>(d, stream); };
    switch (a.type) {
    case QuantType::F32:
        dispatch.template operator()<float>();
        break;
    case QuantType::F16:
        dispatch.template operator()<__half>();
        break;
    case QuantType::BF16:
        dispatch.template operator()<nv_bfloat16>();
        break;
    default:
        fatal("mul_mat_vec_f_multi: unsupported type");
    }
    gpu::check_last_error("mul_mat_vec_f_multi");
}

} // namespace am::kernels
