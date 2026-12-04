// Host side of MMQ, ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit
// c59af87cb91392d754ec61674829e3cd2644682c, file ggml/src/ggml-cuda/mmq.cu. MIT license,
// Copyright (c) 2023-2026 The ggml authors.

#include "kernels/quant/mmq.cuh"

namespace am::kernels {

namespace {

int current_arch() {
    const gpu::DeviceInfo& info = gpu::current_device_info();
    return highest_compiled_arch(info.cc_major * 100 + info.cc_minor * 10);
}

size_t nbytes_shared(QuantType type, const MmqConfig& config, int arch) {
    switch (type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        return mmq_nbytes_shared<QuantType::name>(config, arch);
        AM_GPU_QUANT_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        fatal("mul_mat_q: no kernel for this quant type");
    }
}

} // namespace

int mmq_tile_width(QuantType type, int64_t ncols, bool fallback) {
    const int arch = current_arch();
    const size_t smpbo = gpu::current_device_info().smem_per_block_optin;

    int J_best = 0;
    int64_t ntiles_J_best = INT64_MAX;
    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const MmqConfig config = mmq_config_for_arch(arch, type, J, fallback);
        if (config.J == 0 || nbytes_shared(type, config, arch) > smpbo)
            continue;
        const int64_t ntiles = (ncols + J - 1) / J;
        if (ntiles < ntiles_J_best) {
            J_best = J;
            ntiles_J_best = ntiles;
        }
    }
    if (J_best == 0)
        fatal("mul_mat_q: no tile fits into {} bytes of shared memory", smpbo);
    return J_best;
}

size_t mmq_y_bytes(QuantType type, int64_t n_in, int64_t nrows) {
    // A tile of width J can read up to J - 1 rows past the end, rounded up to what one block loads at a time.
    const int arch = current_arch();
    size_t padding = 0;
    for (int J = 8; J <= 128; J += 8) {
        for (const bool fallback : {false, true}) {
            const MmqConfig config = mmq_config_for_arch(arch, type, J, fallback);
            if (config.J != 0)
                padding = std::max(padding, AM_PAD(size_t(J) * sizeof(block_q8_1_mmq),
                                                   size_t(config.nthreads) * sizeof(int)));
        }
    }
    const int64_t n_in_padded = AM_PAD(n_in, int64_t(MATRIX_ROW_PADDING));
    return size_t(nrows * n_in_padded) * sizeof(block_q8_1_mmq) / QK8_1_MMQ + padding;
}

size_t mmq_fixup_bytes(QuantType type) {
    // At most one partial tile per stream-k block, and there are at most as many blocks as SMs when fixups are needed.
    const int arch = current_arch();
    size_t tile = 0;
    for (int J = 8; J <= 128; J += 8) {
        for (const bool fallback : {false, true}) {
            const MmqConfig config = mmq_config_for_arch(arch, type, J, fallback);
            if (config.J != 0 && config.stream_k)
                tile = std::max(tile, size_t(J) * size_t(config.I) * sizeof(float));
        }
    }
    return size_t(gpu::current_device_info().sm_count) * tile;
}

void mul_mat_q(const MmqArgs& args, cudaStream_t stream) {
    switch (args.type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        mul_mat_q_case<QuantType::name>(args, stream);                                                                 \
        break;
        AM_GPU_QUANT_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        fatal("mul_mat_q: no kernel for this quant type");
    }
    gpu::check_last_error("mul_mat_q");
}

void mmq_init() {
#define AM_CASE_(name) mmq_init_type<QuantType::name>();
    AM_GPU_QUANT_TYPES(AM_CASE_)
#undef AM_CASE_
    gpu::check_last_error("mmq_init");
}

} // namespace am::kernels
