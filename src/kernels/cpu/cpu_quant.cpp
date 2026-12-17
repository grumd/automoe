#include "kernels/cpu_quant.h"

#include "base/log.h"
#include "kernels/cpu/cpu_quant_internal.h"
#include "kernels/kernels.h"
#include "kernels/quant/quant_types.h"

namespace am::kernels {

namespace {

CpuIsa clamp_isa(CpuIsa requested, CpuIsa host_max) {
    CpuIsa eff = requested < host_max ? requested : host_max;
#if defined(__x86_64__) || defined(_M_X64)
    if (eff == CpuIsa::Avx512Vnni)
        eff = CpuIsa::Avx512;
    return eff;
#else
    (void)eff;
    return CpuIsa::Scalar;
#endif
}

CpuIsa detected_isa() {
    static const CpuIsa kIsa = clamp_isa(detect_cpu().isa, detect_cpu().isa);
    return kIsa;
}

const cpu_detail::CpuQuantOps& ops_for_isa(CpuIsa isa) {
    const CpuIsa eff = clamp_isa(isa, detected_isa());
#if defined(__x86_64__) || defined(_M_X64)
    if (eff == CpuIsa::Avx512)
        return cpu_detail::ops_avx512();
    if (eff == CpuIsa::Avx2)
        return cpu_detail::ops_avx2();
#endif
    (void)eff;
    return cpu_detail::ops_scalar();
}

cpu_detail::GemmFn pick_fn(const cpu_detail::CpuQuantOps& ops, QuantType type) {
    switch (type) {
    case QuantType::Q8_0:
        return ops.q8_0;
    case QuantType::Q4_K:
        return ops.q4_k;
    case QuantType::Q5_K:
        return ops.q5_k;
    case QuantType::Q6_K:
        return ops.q6_k;
    case QuantType::Q4_0:
        return ops.q4_0;
    case QuantType::Q5_1:
        return ops.q5_1;
    case QuantType::BF16:
        return ops.bf16;
    default:
        return nullptr;
    }
}

void run_gemm(CpuIsa isa, QuantType type, const void* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin,
              int64_t row_end, const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    if (n_tokens < 0 || row_begin < 0 || row_end < row_begin) {
        fatal("cpu_quant_gemm: invalid range (n_tokens=%d, rows=[%lld, %lld))", n_tokens,
              static_cast<long long>(row_begin), static_cast<long long>(row_end));
    }
    if (n_tokens == 0 || row_begin == row_end)
        return;

    const QuantInfo* qi = quant_info(type);
    const cpu_detail::GemmFn fn = pick_fn(ops_for_isa(isa), type);
    if (!qi || !fn)
        fatal("cpu_quant_gemm: unsupported quant type %u", static_cast<unsigned>(type));
    if (n_in <= 0 || n_in % qi->block_elems != 0) {
        fatal("cpu_quant_gemm: n_in=%lld must be a positive multiple of %u for %s", static_cast<long long>(n_in),
              qi->block_elems, qi->name.data());
    }
    const uint64_t min_row_bytes = am::row_bytes(*qi, n_in);
    if (row_bytes < min_row_bytes) {
        fatal("cpu_quant_gemm: row_bytes=%llu < %llu for %s", static_cast<unsigned long long>(row_bytes),
              static_cast<unsigned long long>(min_row_bytes), qi->name.data());
    }
    if (!weights || !x_ptrs || !out)
        fatal("cpu_quant_gemm: null pointer argument");
    if (out_stride < (row_end - row_begin)) {
        fatal("cpu_quant_gemm: out_stride=%lld < rows=%lld", static_cast<long long>(out_stride),
              static_cast<long long>(row_end - row_begin));
    }

    fn(static_cast<const uint8_t*>(weights), row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

} // namespace

bool cpu_supports(QuantType type) {
    switch (type) {
#define AM_CASE_(name)                                                                                                 \
    case QuantType::name:                                                                                              \
        return true;
        AM_CPU_QUANT_TYPES(AM_CASE_)
#undef AM_CASE_
    default:
        return false;
    }
}

CpuIsa cpu_quant_isa() {
    return detected_isa();
}

void cpu_quant_gemm(QuantType type, const void* weights, uint64_t row_bytes, int64_t n_in, int64_t row_begin,
                    int64_t row_end, const float* const* x_ptrs, int n_tokens, float* out, int64_t out_stride) {
    run_gemm(detected_isa(), type, weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

void cpu_quant_gemm_for_isa(CpuIsa isa, QuantType type, const void* weights, uint64_t row_bytes, int64_t n_in,
                            int64_t row_begin, int64_t row_end, const float* const* x_ptrs, int n_tokens, float* out,
                            int64_t out_stride) {
    run_gemm(isa, type, weights, row_bytes, n_in, row_begin, row_end, x_ptrs, n_tokens, out, out_stride);
}

} // namespace am::kernels
