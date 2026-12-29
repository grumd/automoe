// kernels::get_rows. The kernel is ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, file ggml/src/ggml-cuda/getrows.cu (k_get_rows). MIT license,
// Copyright (c) 2023-2026 The ggml authors. Trimmed to one table and a flat id list; no PDL.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/kernels.h"
#include "kernels/pdl.cuh"
#include "kernels/quant/quant_traits.cuh"
#include "kernels/quant/quant_types.h"

#include <algorithm>

namespace am::kernels {

namespace {

constexpr int kBlockSize = 256; // CUDA_GET_ROWS_BLOCK_SIZE

template <QuantType type>
__global__ void k_get_rows(const char* __restrict__ table, const int32_t* __restrict__ ids, float* __restrict__ dst,
                           const int64_t ne00, const uint64_t row_bytes, const float scale) {
    pdl_trigger();
    using Tr = QuantTraits<type>;
    constexpr int qk = Tr::qk, qr = Tr::qr;
    // The x and y dimensions of the grid are swapped because the maximum allowed grid size for x is higher.
    const int i10 = blockIdx.x;
    pdl_wait();
    const int i01 = ids[i10];
    float* dst_row = dst + int64_t(i10) * ne00;
    const char* src0_row = table + int64_t(i01) * row_bytes;
    for (int64_t i00 = 2 * (blockIdx.y * blockDim.x + threadIdx.x); i00 < ne00; i00 += 2 * gridDim.y * blockDim.x) {
        const int64_t ib = i00 / qk;         // block index
        const int iqs = int(i00 % qk) / qr;  // quant index
        const int64_t iybs = i00 - i00 % qk; // dst block start index
        constexpr int y_offset = qr == 1 ? 1 : qk / 2;

        float2 v;
        Tr::dequantize(src0_row, ib, iqs, v);

        dst_row[iybs + iqs + 0] = v.x * scale;
        dst_row[iybs + iqs + y_offset] = v.y * scale;
    }
}

} // namespace

bool gpu_gathers(QuantType type) {
    switch (type) {
#define AM_CASE_(name) case QuantType::name:
        AM_GPU_GATHER_TYPES(AM_CASE_)
#undef AM_CASE_
        return true;
    default:
        return false;
    }
}

void get_rows(QuantType type, const void* table, uint64_t row_bytes, int64_t n_cols, const int32_t* ids, int64_t n_ids,
              float* out, cudaStream_t stream, float scale) {
    const QuantInfo* q = quant_info(type);
    if (!gpu_gathers(type) || q == nullptr)
        fatal("get_rows: no GPU kernel for this quant type");
    if (n_cols % q->block_elems != 0 || row_bytes < am::row_bytes(*q, n_cols))
        fatal("get_rows: rows of {} values in {} bytes are not whole blocks", n_cols, row_bytes);
    // Every gather kernel writes two values per step, so a row must hold an even count: BF16 (block_elems 1) would
    // otherwise write one float into the next id's row, and for the last id past the allocation.
    if (n_cols % 2 != 0)
        fatal("get_rows: rows of {} values are not an even count (the kernels write value pairs)", n_cols);
    if (n_ids <= 0)
        return;
    const dim3 block_dims(kBlockSize, 1, 1);
    const int64_t block_num_y = (n_cols + 2 * kBlockSize - 1) / (2 * kBlockSize);
    const dim3 block_nums(unsigned(n_ids), unsigned(std::min<int64_t>(block_num_y, UINT16_MAX)), 1);
    const char* t = static_cast<const char*>(table);
    switch (type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        launch_pdl(k_get_rows<QuantType::name>, block_nums, block_dims, 0, stream, t, ids, out, n_cols, row_bytes,     \
                   scale);                                                                                             \
        break;
        AM_GPU_GATHER_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        break;
    }
    gpu::check_last_error("get_rows");
}

} // namespace am::kernels
