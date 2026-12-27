// kernels::glu, kernels::sigmoid_mul, kernels::scale and kernels::softcap.
// Ported from llama.cpp (https://github.com/ggml-org/llama.cpp) at commit c59af87cb91392d754ec61674829e3cd2644682c,
// files ggml/src/ggml-cuda/unary.cu, unary.cuh, scale.cu and softcap.cu.
// MIT license, Copyright (c) 2023-2026 The ggml authors.

#include "base/log.h"
#include "gpu/device.h"
#include "kernels/activations.h"
#include "kernels/pdl.cuh"
#include "kernels/quant/quantize.cuh"

#include <cmath>
#include <cstdint>

namespace am::kernels {

namespace {

constexpr int kActBlockSize = 256;

// Host-side contract of the fused q8_1 write: the producer's value index maps to one consumer row of q8_1.n_in.
void check_q8_1(const Q8_1Out& q8_1, int64_t n_total, const char* what) {
    if (q8_1.data == nullptr)
        return;
    if (q8_1.n_in <= 0 || q8_1.n_in % QK8_1 != 0 || n_total % q8_1.n_in != 0)
        fatal("{}: q8_1 row width {} does not tile {} values", what, q8_1.n_in, n_total);
}

void check_glu_clamp(GluAct act, float clamp) {
    if (!(clamp >= 0.0f) || !std::isfinite(clamp))
        fatal("glu: invalid clamp {} (must be finite and >= 0)", clamp);
    if (clamp > 0.0f && act != GluAct::Silu)
        fatal("glu: positive clamp {} requires GluAct::Silu", clamp);
}

// ggml_cuda_op_silu_single, ggml_cuda_op_gelu_single and ggml_cuda_op_swiglu_clamp_single (unary.cuh); the result
// is act(gate) * up as in ggml's unary_gated_op_kernel.
template <GluAct act>
__device__ __forceinline__ float glu_value(float g, float u, float clamp) {
    if constexpr (act == GluAct::Silu) {
        if (clamp > 0.0f) {
            g = fminf(g, clamp);
            u = fmaxf(fminf(u, clamp), -clamp);
        }
        return (g / (1.0f + expf(-g))) * u;
    } else {
        constexpr float kGeluCoefA = 0.044715f;
        constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f;
        return (0.5f * g * (1.0f + tanhf(kSqrt2OverPi * g * (1.0f + kGeluCoefA * g * g)))) * u;
    }
}

template <GluAct act>
__global__ void k_glu(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out,
                      int64_t n_total, int64_t row_size, int64_t gate_stride, int64_t up_stride, float clamp,
                      void* q8_1, int64_t q8_1_n_in) {
    pdl_trigger();
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_total)
        return;
    const int64_t row = i / row_size;
    const int64_t col = i - row * row_size;
    pdl_wait();
    const float v = glu_value<act>(gate[row * gate_stride + col], up[row * up_stride + col], clamp);
    out[i] = v;
    if (q8_1 != nullptr)
        q8_1_store_flat(v, i, q8_1_n_in, q8_1);
}

template <UnaryAct act>
__device__ __forceinline__ float unary_value(float x) {
    if constexpr (act == UnaryAct::ClampedSqrRelu) {
        const float t = fmaxf(16.0f * tanhf(x * (1.0f / 16.0f)), 0.0f);
        return t * t;
    } else {
        static_assert(act == UnaryAct::ClampedSqrRelu, "unsupported UnaryAct");
        return 0.0f;
    }
}

template <UnaryAct act>
__global__ void k_unary(const float* x, float* out, int64_t n, void* q8_1, int64_t q8_1_n_in) {
    pdl_trigger();
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    pdl_wait();
    const float v = unary_value<act>(x[i]);
    out[i] = v;
    if (q8_1 != nullptr)
        q8_1_store_flat(v, i, q8_1_n_in, q8_1);
}

__global__ void k_sigmoid_mul_flat(const float* x, const float* __restrict__ gate, float* out, int64_t n, void* q8_1,
                                   int64_t q8_1_n_in) {
    pdl_trigger();
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    pdl_wait();
    const float v = x[i] * (1.0f / (1.0f + expf(-gate[i])));
    out[i] = v;
    if (q8_1 != nullptr)
        q8_1_store_flat(v, i, q8_1_n_in, q8_1);
}

__global__ void k_add_inplace(float* dst, const float* __restrict__ src, int64_t n) {
    pdl_trigger();
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        pdl_wait();
        dst[i] += src[i];
    }
}

__global__ void k_sigmoid_mul_strided(const float* x, const float* __restrict__ gate, float* out, int64_t n_total,
                                      int64_t row_size, int64_t gate_stride, void* q8_1, int64_t q8_1_n_in) {
    pdl_trigger();
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_total)
        return;
    const int64_t row = i / row_size;
    const int64_t col = i - row * row_size;
    pdl_wait();
    const float v = x[i] * (1.0f / (1.0f + expf(-gate[row * gate_stride + col])));
    out[i] = v;
    if (q8_1 != nullptr)
        q8_1_store_flat(v, i, q8_1_n_in, q8_1);
}

__global__ void k_scale(const float* x, float* out, int64_t n, float s) {
    pdl_trigger();
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        pdl_wait();
        out[i] = s * x[i];
    }
}

__global__ void k_softcap(const float* x, float* out, int64_t n, float inv_cap, float cap) {
    pdl_trigger();
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        pdl_wait();
        out[i] = tanhf(inv_cap * x[i]) * cap;
    }
}

void launch_glu(GluAct act, const float* gate, const float* up, float* out, int64_t n_rows, int64_t row_size,
                int64_t gate_stride, int64_t up_stride, cudaStream_t stream, float clamp, const Q8_1Out& q8_1) {
    if (n_rows <= 0)
        return;
    if (row_size <= 0)
        fatal("glu: invalid row_size {}", row_size);
    const int64_t n_total = n_rows * row_size;
    check_q8_1(q8_1, n_total, "glu");
    const unsigned blocks = unsigned((n_total + kActBlockSize - 1) / kActBlockSize);
    switch (act) {
    case GluAct::Silu:
        launch_pdl(k_glu<GluAct::Silu>, blocks, kActBlockSize, 0, stream, gate, up, out, n_total, row_size, gate_stride,
                   up_stride, clamp, q8_1.data, q8_1.n_in);
        break;
    case GluAct::GeluTanh:
        launch_pdl(k_glu<GluAct::GeluTanh>, blocks, kActBlockSize, 0, stream, gate, up, out, n_total, row_size,
                   gate_stride, up_stride, clamp, q8_1.data, q8_1.n_in);
        break;
    default:
        fatal("glu: unknown activation {}", int(act));
    }
    gpu::check_last_error("glu");
}

} // namespace

void glu(GluAct act, const float* gate, const float* up, float* out, int64_t n_rows, int64_t row_size,
         cudaStream_t stream, float clamp, const Q8_1Out& q8_1) {
    check_glu_clamp(act, clamp);
    launch_glu(act, gate, up, out, n_rows, row_size, row_size, row_size, stream, clamp, q8_1);
}

void glu(GluAct act, const float* gate_up, float* out, int64_t n_rows, int64_t row_size, cudaStream_t stream,
         float clamp, const Q8_1Out& q8_1) {
    check_glu_clamp(act, clamp);
    if (n_rows <= 0)
        return;
    launch_glu(act, gate_up, gate_up + row_size, out, n_rows, row_size, 2 * row_size, 2 * row_size, stream, clamp,
               q8_1);
}

void unary_act(UnaryAct act, const float* x, float* out, int64_t n, cudaStream_t stream, const Q8_1Out& q8_1) {
    if (n <= 0)
        return;
    check_q8_1(q8_1, n, "unary_act");
    const unsigned blocks = unsigned((n + kActBlockSize - 1) / kActBlockSize);
    switch (act) {
    case UnaryAct::ClampedSqrRelu:
        launch_pdl(k_unary<UnaryAct::ClampedSqrRelu>, blocks, kActBlockSize, 0, stream, x, out, n, q8_1.data,
                   q8_1.n_in);
        break;
    default:
        fatal("unary_act: unknown activation {}", int(act));
    }
    gpu::check_last_error("unary_act");
}

void sigmoid_mul(const float* x, const float* gate, float* out, int64_t n, cudaStream_t stream, const Q8_1Out& q8_1) {
    if (n <= 0)
        return;
    check_q8_1(q8_1, n, "sigmoid_mul");
    const int64_t blocks = (n + kActBlockSize - 1) / kActBlockSize;
    launch_pdl(k_sigmoid_mul_flat, unsigned(blocks), kActBlockSize, 0, stream, x, gate, out, n, q8_1.data, q8_1.n_in);
    gpu::check_last_error("sigmoid_mul");
}

void sigmoid_mul(const float* x, const float* gate, float* out, int64_t n_rows, int64_t row_size, int64_t gate_stride,
                 cudaStream_t stream, const Q8_1Out& q8_1) {
    if (n_rows <= 0)
        return;
    if (row_size <= 0)
        fatal("sigmoid_mul: invalid row_size {}", row_size);
    if (gate_stride == 0 || gate_stride == row_size) {
        sigmoid_mul(x, gate, out, n_rows * row_size, stream, q8_1);
        return;
    }
    if (gate_stride < row_size)
        fatal("sigmoid_mul: gate_stride {} < row_size {}", gate_stride, row_size);
    const int64_t n_total = n_rows * row_size;
    check_q8_1(q8_1, n_total, "sigmoid_mul");
    const int64_t blocks = (n_total + kActBlockSize - 1) / kActBlockSize;
    launch_pdl(k_sigmoid_mul_strided, unsigned(blocks), kActBlockSize, 0, stream, x, gate, out, n_total, row_size,
               gate_stride, q8_1.data, q8_1.n_in);
    gpu::check_last_error("sigmoid_mul");
}

void scale(const float* x, float* out, int64_t n, float s, cudaStream_t stream) {
    if (n <= 0)
        return;
    const int64_t blocks = (n + kActBlockSize - 1) / kActBlockSize;
    launch_pdl(k_scale, unsigned(blocks), kActBlockSize, 0, stream, x, out, n, s);
    gpu::check_last_error("scale");
}

void softcap(const float* x, float* out, int64_t n, float cap, cudaStream_t stream) {
    if (n <= 0)
        return;
    if (!(cap > 0.0f))
        fatal("softcap: cap {} must be positive", cap);
    const int64_t blocks = (n + kActBlockSize - 1) / kActBlockSize;
    launch_pdl(k_softcap, unsigned(blocks), kActBlockSize, 0, stream, x, out, n, 1.0f / cap, cap);
    gpu::check_last_error("softcap");
}

void add_inplace(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    if (n <= 0)
        return;
    const int64_t blocks = (n + kActBlockSize - 1) / kActBlockSize;
    launch_pdl(k_add_inplace, unsigned(blocks), kActBlockSize, 0, stream, dst, src, n);
    gpu::check_last_error("add_inplace");
}

} // namespace am::kernels
