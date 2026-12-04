// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// file ggml/src/ggml-cuda/mmvq.cu. MIT license, Copyright (c) 2023-2026 The ggml authors.
// Trimmed to NVIDIA SM 6.1+ and the quant types of quant_types.h. Changes: no fusion, no PDL; routes with a negative
// id are skipped; a last row group that would read past the matrix moves back into it instead. The
// GB10 and Orin parameter tables are dropped (those devices use the generic one).

#include "gpu/device.h"
#include "kernels/quant/mmvq.cuh"
#include "kernels/quant/quant_traits.cuh"
#include "kernels/quant/quant_types.h"

#include "base/log.h"

namespace am::kernels {

namespace {

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
};

constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= CC_VOLTA && __CUDA_ARCH__ < CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= CC_DP4A && __CUDA_ARCH__ < CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

mmvq_parameter_table_id get_device_table_id(int arch) {
    if (arch >= CC_VOLTA && arch < CC_AMPERE)
        return MMVQ_PARAMETERS_TURING;
    if (arch >= CC_DP4A && arch < CC_VOLTA)
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    return MMVQ_PARAMETERS_GENERIC;
}

constexpr __host__ __device__ bool is_k_quant(QuantType type) {
    return type == QuantType::Q2_K || type == QuantType::Q3_K || type == QuantType::Q4_K || type == QuantType::Q5_K ||
           type == QuantType::Q6_K;
}

constexpr __host__ __device__ int calc_nwarps(QuantType type, int ncols_dst, mmvq_parameter_table_id table_id) {
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1)
            return is_k_quant(type) ? 2 : 4;
        return ncols_dst <= 4 ? 4 : ncols_dst <= 8 ? 2 : 1;
    }
    // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
    if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1)
        return 2;
    return ncols_dst <= 4 ? 4 : ncols_dst <= 8 ? 2 : 1;
}

// small_k: K fits into one iteration of the whole block, so each warp gets its own row.
constexpr __host__ __device__ int calc_rows_per_block(int ncols_dst, bool small_k, int nwarps) {
    if (ncols_dst == 1)
        return small_k ? nwarps : 1;
    return ncols_dst <= 8 ? 2 : 1;
}

template <QuantType type, int ncols_dst, bool small_k>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id()) * WARP_SIZE, 1) __global__
    void mul_mat_vec_q_kernel(const void* __restrict__ vx, const void* __restrict__ vy, const int32_t* __restrict__ ids,
                              float* __restrict__ dst, const uint32_t ncols_x, const uint32_t nrows_x,
                              const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
                              const uint32_t stride_channel_x, const uint32_t stride_channel_dst) {
    using T = QuantTraits<type>;
    constexpr int qk = T::qk;
    constexpr int qi = T::qi;
    constexpr int vdr = T::vdr_mmvq;
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id);
    constexpr int rows_per_cuda_block = calc_rows_per_block(ncols_dst, small_k, nwarps);
    constexpr int warp_size = WARP_SIZE;

    const int tid = warp_size * threadIdx.y + threadIdx.x;
    const int row0 = rows_per_cuda_block * blockIdx.x;
    // A last row group past the end moves back into the matrix and writes only its own rows (needs n_out >= rows
    // per block); one base row keeps the register count of ggml's kernel.
    const int row0_x = rows_per_cuda_block == 1 ? row0 : max(min(row0, int(nrows_x) - rows_per_cuda_block), 0);
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps * warp_size / qi;

    // With ids each block row (blockIdx.y) is one route of the only token.
    const uint32_t channel_dst = blockIdx.y;
    const int channel_x = ids ? ids[channel_dst] : 0;
    if (channel_x < 0)
        return;

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1* y = (const block_q8_1*)vy;
    const int kbx_offset = channel_x * stride_channel_x + row0_x * stride_row_x;

    for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi / vdr));

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += T::vec_dot(vx, &y[j * stride_col_y + kby], kbx_offset + i * stride_row_x + kbx, kqs);
            }
        }
    }

    __shared__ float tmp_shared[nwarps - 1 > 0 ? nwarps - 1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += channel_dst * stride_channel_dst + row0_x;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps - 1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
            }

            tmp[j][i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[j][i]) : warp_reduce_sum<warp_size>(tmp[j][i]);

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || (row0_x + i >= row0 && row0_x + i < int(nrows_x)))) {
                dst[j * stride_col_dst + i] = tmp[j][i];
            }
        }
    }
}

// Routed matmul for several tokens. Grid: (row groups, routes), block: (warp_size, tokens); each warp handles one
// token on its own, so there is no shared memory reduction.
template <QuantType type, int c_rows_per_block>
__launch_bounds__(MMVQ_MAX_BATCH_SIZE* WARP_SIZE, 1) __global__
    void mul_mat_vec_q_moe_kernel(const void* __restrict__ vx, const void* __restrict__ vy,
                                  const int32_t* __restrict__ ids, float* __restrict__ dst, const uint32_t ncols_x,
                                  const uint32_t nrows_x, const uint32_t stride_row_x, const uint32_t stride_col_y,
                                  const uint32_t stride_col_dst, const uint32_t stride_channel_x,
                                  const uint32_t stride_channel_dst, const uint32_t ncols_dst,
                                  const uint32_t ids_stride) {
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

    const uint32_t channel_x = ids[channel_dst + token_idx * ids_stride];
    if (int32_t(channel_x) < 0)
        return;

    const block_q8_1* y = ((const block_q8_1*)vy) + token_idx * stride_col_y;
    const int kbx_offset = channel_x * stride_channel_x + row0_x * stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += T::vec_dot(vx, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum<warp_size, true>(tmp[i]) : warp_reduce_sum<warp_size>(tmp[i]);
    }

    const int row = row0_x + int(threadIdx.x);
    if (threadIdx.x < c_rows_per_block && row >= row0 && row < int(nrows_x)) {
        dst[channel_dst * stride_channel_dst + token_idx * stride_col_dst + row] = tmp[threadIdx.x];
    }
}

template <QuantType type, int c_ncols_dst, bool small_k>
void launch_mmvq(const MmvqArgs& a, mmvq_parameter_table_id table_id, cudaStream_t stream) {
    const int nwarps = calc_nwarps(type, c_ncols_dst, table_id);
    const int rpb = calc_rows_per_block(c_ncols_dst, small_k, nwarps);
    const dim3 block_nums(unsigned((a.nrows_x + rpb - 1) / rpb), a.ids ? unsigned(a.nchannels_dst) : 1u, 1);
    const dim3 block_dims(WARP_SIZE, unsigned(nwarps), 1);
    mul_mat_vec_q_kernel<type, c_ncols_dst, small_k><<<block_nums, block_dims, 0, stream>>>(
        a.x, a.y, a.ids, a.dst, a.ncols_x, a.nrows_x, a.stride_row_x, a.stride_col_y, a.stride_col_dst,
        a.stride_channel_x, a.stride_channel_dst);
}

template <QuantType type>
void mul_mat_vec_q_type(const MmvqArgs& a, cudaStream_t stream) {
    using T = QuantTraits<type>;
    const int arch = highest_compiled_arch(gpu::current_device_info().cc_major * 100 +
                                           gpu::current_device_info().cc_minor * 10);
    const mmvq_parameter_table_id table_id = get_device_table_id(arch);

    if (a.ids && a.ncols_dst > 1) {
        constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
        const dim3 block_nums(unsigned((a.nrows_x + rows_per_block - 1) / rows_per_block), unsigned(a.nchannels_dst));
        const dim3 block_dims(WARP_SIZE, unsigned(a.ncols_dst));
        mul_mat_vec_q_moe_kernel<type, rows_per_block><<<block_nums, block_dims, 0, stream>>>(
            a.x, a.y, a.ids, a.dst, a.ncols_x, a.nrows_x, a.stride_row_x, a.stride_col_y, a.stride_col_dst,
            a.stride_channel_x, a.stride_channel_dst, a.ncols_dst, a.ids_stride);
        return;
    }

    switch (a.ncols_dst) {
    case 1: {
        // When K is small, give each warp its own row so that a block's single K iteration keeps all threads busy.
        const int blocks_per_row_x = a.ncols_x / T::qk;
        const int blocks_per_iter_1warp = T::vdr_mmvq * WARP_SIZE / T::qi;
        const int nwarps = calc_nwarps(type, 1, table_id);
        if (nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp)
            launch_mmvq<type, 1, true>(a, table_id, stream);
        else
            launch_mmvq<type, 1, false>(a, table_id, stream);
        break;
    }
    case 2:
        launch_mmvq<type, 2, false>(a, table_id, stream);
        break;
    case 3:
        launch_mmvq<type, 3, false>(a, table_id, stream);
        break;
    case 4:
        launch_mmvq<type, 4, false>(a, table_id, stream);
        break;
    case 5:
        launch_mmvq<type, 5, false>(a, table_id, stream);
        break;
    case 6:
        launch_mmvq<type, 6, false>(a, table_id, stream);
        break;
    case 7:
        launch_mmvq<type, 7, false>(a, table_id, stream);
        break;
    case 8:
        launch_mmvq<type, 8, false>(a, table_id, stream);
        break;
    default:
        fatal("mul_mat_vec_q: {} tokens, at most {} supported", a.ncols_dst, MMVQ_MAX_BATCH_SIZE);
    }
}

} // namespace

void mul_mat_vec_q(const MmvqArgs& args, cudaStream_t stream) {
    switch (args.type) {
#define AM_MMVQ_CASE_(name)                                                                                            \
    case QuantType::name:                                                                                              \
        mul_mat_vec_q_type<QuantType::name>(args, stream);                                                             \
        break;
        AM_GPU_QUANT_TYPES(AM_MMVQ_CASE_)
#undef AM_MMVQ_CASE_
    default:
        fatal("mul_mat_vec_q: no kernel for this quant type");
    }
    gpu::check_last_error("mul_mat_vec_q");
}

} // namespace am::kernels
