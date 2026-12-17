// Native MXFP4 (E8M0-scaled E2M1 nibbles, 17 bytes per 32 values) dense and routed matmuls.
//
// Rows are packed 17-byte blocks, so neither a block nor a row is guaranteed to be 16-byte aligned; every access here
// goes through byte loads. Small batches decode on the fly into fp32; larger batches tile weights and activations into
// fp16 shared memory and use the f16 tensor-core mma path (mma.cuh). Routed calls either take the route-major kernel
// (few rows) or group (token, route) rows by matrix id and share a decoded weight tile across 32 rows.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/quant/common.cuh"
#include "kernels/quant/mma.cuh"
#include "kernels/quant/mxfp4.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int64_t kQk = 32;
constexpr int64_t kBlockBytes = 17;
constexpr int kTcRows = 64;
constexpr int kTcCols = 32;
constexpr int kTcStride = 40; // half elements per shared row (40 * 2 B = 80 B, ldmatrix rows hit distinct banks)

__host__ __device__ constexpr int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

void check_mxfp4_rows(const char* what, int64_t n_in, uint64_t row_bytes, uint64_t matrix_bytes) {
    if (n_in <= 0 || n_in % kQk != 0)
        fatal("{}: MXFP4 n_in {} is not a positive multiple of {}", what, n_in, kQk);
    if (row_bytes % kBlockBytes != 0 || row_bytes < uint64_t(n_in / kQk) * uint64_t(kBlockBytes))
        fatal("{}: MXFP4 row_bytes {} is not a whole number of 17-byte blocks covering n_in {}", what, row_bytes, n_in);
    if (matrix_bytes % kBlockBytes != 0)
        fatal("{}: MXFP4 matrix_bytes {} is not a whole number of 17-byte blocks", what, matrix_bytes);
}

// ---------------------------------------------------------------------------------------------------------------------
// Small-batch fp32 kernels

template <int NT>
__global__ void k_mxfp4_dense_small(const uint8_t* __restrict__ weights, uint64_t row_bytes, int64_t n_in,
                                    int64_t n_out, const float* __restrict__ x, float* __restrict__ y) {
    const int warp = int(threadIdx.x) / 32;
    const int lane = int(threadIdx.x) % 32;
    const int64_t row = int64_t(blockIdx.x) * 4 + warp;
    if (row >= n_out)
        return;
    const int64_t nb = n_in / kQk;
    const uint8_t* wrow = weights + uint64_t(row) * row_bytes;
    float acc[NT] = {};
    for (int64_t b = lane; b < nb; b += 32) {
        const uint8_t* blk = wrow + uint64_t(b) * kBlockBytes;
        const float scale = mxfp4_scale_half(blk[0]);
        const uint8_t* qs = blk + 1;
        const int64_t off = b * kQk;
        for (int j = 0; j < 16; ++j) {
            const float w0 = scale * float(kMxfp4Values[qs[j] & 0x0F]);
            const float w1 = scale * float(kMxfp4Values[qs[j] >> 4]);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xt = x + int64_t(t) * n_in + off;
                acc[t] += w0 * xt[j] + w1 * xt[j + 16];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = warp_reduce_sum<WARP_SIZE>(acc[t]);
        if (lane == 0)
            y[int64_t(t) * n_out + row] = acc[t];
    }
}

__global__ void k_mxfp4_routed_small(const uint8_t* __restrict__ data, const int64_t* __restrict__ offsets,
                                     uint64_t row_bytes, uint64_t matrix_bytes, int64_t n_in, int64_t n_out,
                                     const float* __restrict__ x, const int32_t* __restrict__ ids, int64_t n_rows,
                                     int n_routes, float* __restrict__ y) {
    const int64_t r = int64_t(blockIdx.x);
    const int64_t o = int64_t(blockIdx.y) * int64_t(blockDim.x) + int64_t(threadIdx.x);
    if (r >= n_rows || o >= n_out)
        return;
    const int32_t m = ids[r];
    if (m < 0)
        return;
    const uint8_t* mat = data + (offsets != nullptr ? offsets[m] : int64_t(m) * int64_t(matrix_bytes));
    const uint8_t* wrow = mat + uint64_t(o) * row_bytes;
    const int64_t tok = r / n_routes;
    const float* xr = x + tok * n_in;
    const int64_t nb = n_in / kQk;
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = wrow + uint64_t(b) * kBlockBytes;
        const float scale = mxfp4_scale_half(blk[0]);
        const uint8_t* qs = blk + 1;
        const int64_t off = b * kQk;
        float sum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            sum += float(kMxfp4Values[qs[j] & 0x0F]) * xr[off + j];
            sum += float(kMxfp4Values[qs[j] >> 4]) * xr[off + j + 16];
        }
        acc += scale * sum;
    }
    y[r * n_out + o] = acc;
}

// ---------------------------------------------------------------------------------------------------------------------
// Tensor-core (fp16 m16n8k16, fp32 accumulation) tiles

__device__ __forceinline__ void load_mxfp4_a_tile(__half* __restrict__ sA, const uint8_t* __restrict__ mat, int o0,
                                                  int64_t n_out, uint64_t row_bytes, int kt, int tid) {
    // 128 threads: two per row of the 64-row tile, each decoding half of one 32-value block.
    const int row = tid / 2;
    const int half = tid % 2;
    const int o = o0 + row;
    __half* dst = sA + row * kTcStride;
    if (o >= n_out) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = half * 8 + j;
            dst[col] = __float2half(0.0f);
            dst[col + 16] = __float2half(0.0f);
        }
        return;
    }
    const uint8_t* blk = mat + uint64_t(o) * row_bytes + uint64_t(kt) * kBlockBytes;
    const float scale = mxfp4_scale_half(blk[0]);
    const uint8_t* qs = blk + 1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = half * 8 + j;
        const uint8_t q = qs[col];
        dst[col] = __float2half(scale * float(kMxfp4Values[q & 0x0F]));
        dst[col + 16] = __float2half(scale * float(kMxfp4Values[q >> 4]));
    }
}

// 128 threads: four per row of the 32-row tile, eight floats each. `tok` is the activation row (a token index), or
// -1 for a padding row.
__device__ __forceinline__ void load_x_tile(__half* __restrict__ sB, const float* __restrict__ x, int64_t tok,
                                            int64_t n_in, int k0, int tid) {
    const int row = tid / 4;
    const int c0 = (tid % 4) * 8;
    __half* dst = sB + row * kTcStride;
    const float* xr = tok >= 0 ? x + tok * n_in + k0 : nullptr;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = c0 + j;
        dst[col] = __float2half(xr != nullptr ? xr[col] : 0.0f);
    }
}

__device__ __forceinline__ void store_tc_tile(const mma::tile<16, 8, float> (&acc)[4], float* __restrict__ y, int o0,
                                              int t0, int64_t n_tokens, int64_t n_out, int warp) {
    for (int j = 0; j < 4; ++j) {
        for (int l = 0; l < 4; ++l) {
            const int o = o0 + warp * 16 + mma::tile<16, 8, float>::get_i(l);
            const int t = t0 + j * 8 + mma::tile<16, 8, float>::get_j(l);
            if (o < n_out && t < n_tokens)
                y[int64_t(t) * n_out + o] = acc[j].x[l];
        }
    }
}

__global__ void __launch_bounds__(128)
    k_mxfp4_dense_tc(const uint8_t* __restrict__ weights, uint64_t row_bytes, int64_t n_in, int64_t n_out,
                     const float* __restrict__ x, float* __restrict__ y, int64_t n_tokens) {
    __shared__ __align__(16) __half sA[kTcRows * kTcStride];
    __shared__ __align__(16) __half sB[kTcCols * kTcStride];
    const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int o0 = int(blockIdx.x) * kTcRows;
    const int t0 = int(blockIdx.y) * kTcCols;
    const int n_kt = int(n_in / kQk);

    mma::tile<16, 8, float> acc[4];
    const int b_row = tid / 4;
    const int t = t0 + b_row;
    const int64_t b_tok = t < n_tokens ? t : -1;
    for (int kt = 0; kt < n_kt; ++kt) {
        load_mxfp4_a_tile(sA, weights, o0, n_out, row_bytes, kt, tid);
        load_x_tile(sB, x, b_tok, n_in, kt * int(kQk), tid);
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < int(kQk); kk += 16) {
            mma::tile<16, 8, __half2> a;
            mma::load_ldmatrix(a, reinterpret_cast<const __half2*>(sA + warp * 16 * kTcStride + kk), kTcStride / 2);
            mma::tile<8, 8, __half2> b[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                mma::load_ldmatrix(b[j], reinterpret_cast<const __half2*>(sB + j * 8 * kTcStride + kk), kTcStride / 2);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                mma::mma(acc[j], a, b[j]);
        }
        __syncthreads();
    }
    store_tc_tile(acc, y, o0, t0, n_tokens, n_out, warp);
}

// ---------------------------------------------------------------------------------------------------------------------
// Routed prefill: count/scatter (token, route) rows by matrix id, then a matrix-major tensor-core GEMM.

struct RoutedWorkspace {
    size_t counts = 0;
    size_t offsets = 0;
    size_t cursor = 0;
    size_t used = 0;
    size_t n_used = 0;
    size_t entries = 0;
    size_t total = 0;
};

size_t align256(size_t v) {
    return (v + 255) / 256 * 256;
}

RoutedWorkspace routed_layout(int64_t n_matrices, int64_t n_rows) {
    RoutedWorkspace w;
    const size_t nm = size_t(n_matrices);
    const size_t nr = size_t(n_rows);
    size_t off = 0;
    auto take = [&](size_t* field, size_t bytes) {
        *field = off;
        off += align256(bytes);
    };
    take(&w.counts, nm * sizeof(int32_t));
    take(&w.offsets, (nm + 1) * sizeof(int32_t));
    take(&w.cursor, nm * sizeof(int32_t));
    take(&w.used, nm * sizeof(int32_t));
    take(&w.n_used, sizeof(int32_t));
    take(&w.entries, nr * sizeof(int32_t));
    w.total = off;
    return w;
}

__global__ void k_mxfp4_zero_counts(int32_t* __restrict__ counts, int n_matrices) {
    for (int m = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x); m < n_matrices;
         m += int(blockDim.x) * int(gridDim.x))
        counts[m] = 0;
}

__global__ void k_mxfp4_count_routes(int32_t* __restrict__ counts, const int32_t* __restrict__ ids, int64_t n_rows) {
    for (int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < n_rows; r += int64_t(blockDim.x) * gridDim.x) {
        const int32_t m = ids[r];
        if (m >= 0)
            atomicAdd(&counts[m], 1);
    }
}

__global__ void k_mxfp4_scan(const int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
                             int32_t* __restrict__ cursor, int32_t* __restrict__ used, int32_t* __restrict__ n_used,
                             int n_matrices) {
    __shared__ int32_t chunk_sum[256];
    const int tid = int(threadIdx.x);
    const int nthreads = int(blockDim.x);
    const int chunk = (n_matrices + nthreads - 1) / nthreads;
    const int begin = tid * chunk;
    const int end = min(n_matrices, begin + chunk);
    int32_t sum = 0;
    for (int m = begin; m < end; ++m)
        sum += counts[m];
    chunk_sum[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        int32_t total = 0;
        for (int t = 0; t < nthreads; ++t) {
            const int32_t v = chunk_sum[t];
            chunk_sum[t] = total;
            total += v;
        }
        offsets[n_matrices] = total;
        *n_used = 0;
    }
    __syncthreads();
    int32_t run = chunk_sum[tid];
    for (int m = begin; m < end; ++m) {
        offsets[m] = run;
        cursor[m] = run;
        if (counts[m] > 0) {
            const int pos = atomicAdd(n_used, 1);
            used[pos] = m;
        }
        run += counts[m];
    }
}

__global__ void k_mxfp4_scatter(int32_t* __restrict__ cursor, const int32_t* __restrict__ ids,
                                int32_t* __restrict__ entries, int64_t n_rows) {
    for (int64_t r = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < n_rows; r += int64_t(blockDim.x) * gridDim.x) {
        const int32_t m = ids[r];
        if (m >= 0) {
            const int pos = atomicAdd(&cursor[m], 1);
            entries[pos] = int32_t(r);
        }
    }
}

__global__ void __launch_bounds__(128)
    k_mxfp4_routed_grouped(const uint8_t* __restrict__ data, const int64_t* __restrict__ offsets_mat,
                           uint64_t row_bytes, uint64_t matrix_bytes, int64_t n_in, int64_t n_out,
                           const float* __restrict__ x, int64_t n_routes, float* __restrict__ y,
                           const int32_t* __restrict__ offsets, const int32_t* __restrict__ entries,
                           const int32_t* __restrict__ used, const int32_t* __restrict__ n_used_ptr) {
    __shared__ __align__(16) __half sA[kTcRows * kTcStride];
    __shared__ __align__(16) __half sB[kTcCols * kTcStride];
    const int tid = int(threadIdx.y) * 32 + int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int o0 = int(blockIdx.x) * kTcRows;
    const int n_kt = int(n_in / kQk);
    const int n_used = *n_used_ptr;
    for (int ui = int(blockIdx.y); ui < n_used; ui += int(gridDim.y)) {
        const int m = used[ui];
        const int begin = offsets[m];
        const int end = offsets[m + 1];
        if (begin >= end)
            continue;
        const uint8_t* mat = data + (offsets_mat != nullptr ? offsets_mat[m] : int64_t(m) * int64_t(matrix_bytes));
        for (int start = begin; start < end; start += kTcCols) {
            mma::tile<16, 8, float> acc[4];
            const int b_row = tid / 4;
            int64_t b_tok = -1;
            if (start + b_row < end)
                b_tok = int64_t(entries[start + b_row]) / n_routes;
            for (int kt = 0; kt < n_kt; ++kt) {
                load_mxfp4_a_tile(sA, mat, o0, n_out, row_bytes, kt, tid);
                load_x_tile(sB, x, b_tok, n_in, kt * int(kQk), tid);
                __syncthreads();
#pragma unroll
                for (int kk = 0; kk < int(kQk); kk += 16) {
                    mma::tile<16, 8, __half2> a;
                    mma::load_ldmatrix(a, reinterpret_cast<const __half2*>(sA + warp * 16 * kTcStride + kk),
                                       kTcStride / 2);
                    mma::tile<8, 8, __half2> b[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        mma::load_ldmatrix(b[j], reinterpret_cast<const __half2*>(sB + j * 8 * kTcStride + kk),
                                           kTcStride / 2);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        mma::mma(acc[j], a, b[j]);
                }
                __syncthreads();
            }
            for (int j = 0; j < 4; ++j) {
                for (int l = 0; l < 4; ++l) {
                    const int o = o0 + warp * 16 + mma::tile<16, 8, float>::get_i(l);
                    const int row = j * 8 + mma::tile<16, 8, float>::get_j(l);
                    if (o < n_out && start + row < end) {
                        const int32_t route = entries[start + row];
                        y[int64_t(route) * n_out + o] = acc[j].x[l];
                    }
                }
            }
        }
    }
}

} // namespace

size_t mxfp4_matmul_ids_workspace_bytes(int64_t n_matrices, int64_t n_rows) {
    if (n_matrices <= 0 || n_rows <= kMxfp4RoutedSmallMaxRows)
        return 0;
    return routed_layout(n_matrices, n_rows).total;
}

void mxfp4_matmul(const WeightView& w, const float* x, float* y, int64_t n_tokens, cudaStream_t stream) {
    check_mxfp4_rows("matmul", w.n_in, w.row_bytes, 0);
    if (n_tokens <= 0 || w.n_out <= 0)
        return;
    const auto* weights = static_cast<const uint8_t*>(w.data);
    if (n_tokens <= 8) {
        const dim3 grid(unsigned((w.n_out + 3) / 4));
        switch (n_tokens) {
        case 1:
            k_mxfp4_dense_small<1><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        case 2:
            k_mxfp4_dense_small<2><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        case 3:
            k_mxfp4_dense_small<3><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        case 4:
            k_mxfp4_dense_small<4><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        case 5:
            k_mxfp4_dense_small<5><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        case 6:
            k_mxfp4_dense_small<6><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        case 7:
            k_mxfp4_dense_small<7><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        default:
            k_mxfp4_dense_small<8><<<grid, 128, 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y);
            break;
        }
    } else {
        const dim3 grid(unsigned(ceil_div(w.n_out, kTcRows)), unsigned(ceil_div(n_tokens, kTcCols)));
        k_mxfp4_dense_tc<<<grid, dim3(32, 4), 0, stream>>>(weights, w.row_bytes, w.n_in, w.n_out, x, y, n_tokens);
    }
    gpu::check_last_error("mxfp4_matmul");
}

void mxfp4_matmul_ids(const BankView& bank, const float* x, const int32_t* ids, int64_t n_tokens, int n_routes,
                      float* y, Workspace ws, cudaStream_t stream) {
    check_mxfp4_rows("matmul_ids", bank.n_in, bank.row_bytes, bank.matrix_bytes);
    if (n_tokens <= 0 || n_routes <= 0 || bank.n_out <= 0)
        return;
    if (bank.n_matrices <= 0)
        fatal("matmul_ids: MXFP4 bank has {} matrices", bank.n_matrices);
    const int64_t n_rows = n_tokens * n_routes;
    const auto* data = static_cast<const uint8_t*>(bank.data);
    const uint64_t row_bytes = bank.row_bytes;
    const uint64_t matrix_bytes = bank.matrix_bytes;

    if (n_rows <= kMxfp4RoutedSmallMaxRows) {
        const dim3 grid(unsigned(n_rows), unsigned(ceil_div(bank.n_out, 128)));
        k_mxfp4_routed_small<<<grid, 128, 0, stream>>>(data, bank.offsets, row_bytes, matrix_bytes, bank.n_in,
                                                       bank.n_out, x, ids, n_rows, n_routes, y);
        gpu::check_last_error("mxfp4_matmul_ids");
        return;
    }

    const RoutedWorkspace wl = routed_layout(bank.n_matrices, n_rows);
    if (ws.data == nullptr || ws.bytes < wl.total)
        fatal("matmul_ids: MXFP4 grouped workspace of {} bytes, got {}", wl.total, ws.bytes);
    if (uintptr_t(ws.data) % 256 != 0)
        fatal("matmul_ids: MXFP4 workspace must be 256-byte aligned");
    auto* base = static_cast<std::byte*>(ws.data);
    auto* counts = reinterpret_cast<int32_t*>(base + wl.counts);
    auto* offsets = reinterpret_cast<int32_t*>(base + wl.offsets);
    auto* cursor = reinterpret_cast<int32_t*>(base + wl.cursor);
    auto* used = reinterpret_cast<int32_t*>(base + wl.used);
    auto* n_used = reinterpret_cast<int32_t*>(base + wl.n_used);
    auto* entries = reinterpret_cast<int32_t*>(base + wl.entries);

    const int n_matrices = int(bank.n_matrices);
    const int zero_blocks = std::max(1, int(ceil_div(bank.n_matrices, 256)));
    k_mxfp4_zero_counts<<<unsigned(zero_blocks), 256, 0, stream>>>(counts, n_matrices);
    const int route_blocks = int(std::min<int64_t>(ceil_div(n_rows, 256), 65535));
    k_mxfp4_count_routes<<<unsigned(route_blocks), 256, 0, stream>>>(counts, ids, n_rows);
    k_mxfp4_scan<<<1, 256, 0, stream>>>(counts, offsets, cursor, used, n_used, n_matrices);
    k_mxfp4_scatter<<<unsigned(route_blocks), 256, 0, stream>>>(cursor, ids, entries, n_rows);

    const int row_tiles = int(ceil_div(bank.n_out, kTcRows));
    const int grid_y = int(std::min<int64_t>(bank.n_matrices, 256));
    const dim3 grid(unsigned(row_tiles), unsigned(std::max(grid_y, 1)));
    k_mxfp4_routed_grouped<<<grid, dim3(32, 4), 0, stream>>>(data, bank.offsets, row_bytes, matrix_bytes, bank.n_in,
                                                             bank.n_out, x, n_routes, y, offsets, entries, used,
                                                             n_used);
    gpu::check_last_error("mxfp4_matmul_ids");
}

} // namespace am::kernels
