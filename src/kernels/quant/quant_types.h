#pragma once

// The quant types that have an MMQ (mmq.cu) and therefore a prefill path past mmvq's token limit. mmq.cu,
// mmq_tile_width, the MMQ activation layout switch and matmul.cu's dense/routed path gates iterate this list. IQ1_M's
// MMQ is our own kernel: llama.cpp has no loader for it and ggml_cuda_should_use_mmq excludes it, so ggml's wide-batch
// reference is its dequant+cuBLAS fallback.
// clang-format off
#define AM_GPU_MMQ_TYPES(X)                                                                                            \
    X(Q8_0)                                                                                                            \
    X(Q2_K) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K) X(Q4_0) X(Q4_1) X(Q5_0) X(Q5_1) X(IQ4_NL) X(IQ4_XS) X(IQ3_XXS) X(IQ3_S)    \
        X(IQ2_XXS) X(IQ2_XS) X(IQ2_S) X(IQ1_S) X(IQ1_M)
// clang-format on

// The quant types that have GPU matmul kernels. gpu_supports(), the mmvq dispatch and the oracle test iterate this
// list, so adding a type means a row here and its QuantTraits specialization (quant_traits.cuh) with its ported
// device functions (ARCHITECTURE.md section 3, variation points). F32, F16, BF16 and MXFP4 have their own matmul
// paths and are not in this list: the float types take the float matmul, MXFP4 the kernels in quant/mxfp4.cu.
#define AM_GPU_QUANT_TYPES(X) AM_GPU_MMQ_TYPES(X)

// The quant types that have the few-row MMQ (mmq_few.cu). Q4_0, Q5_1, the IQ1 types, IQ3_XXS and the IQ2 types have no
// few-row kernel in llama.cpp (ggml_cuda_mmq_few_min_ncols returns 0), so their verify-width matmuls take MMQ; the
// list keeps the few-row dispatch switches from instantiating a kernel that does not exist.
#define AM_GPU_FEW_TYPES(X) X(Q8_0) X(Q3_K) X(Q4_K) X(Q5_K) X(Q6_K) X(IQ4_XS) X(IQ3_S)

// The quant types get_rows dequantizes (gathered tables: token embeddings, PLE rows, DFlash2 selector rows). Each
// needs QuantTraits::qr and QuantTraits::dequantize; gather-only types (BF16, F8_E4M3, Q2_0) have no matmul traits
// here.
#define AM_GPU_GATHER_TYPES(X)                                                                                         \
    X(Q8_0)                                                                                                            \
    X(Q4_K)                                                                                                            \
    X(IQ4_NL)                                                                                                          \
    X(BF16) X(F8_E4M3) X(Q5_0) X(Q5_1) X(Q5_K) X(Q6_K) X(Q4_0) X(Q2_0) X(IQ3_S) X(Q3_K) X(Q2_K) X(IQ4_XS) X(Q4_1)

// The weight types that have CPU matmul kernels (kernels/cpu). cpu_supports() and the CPU oracle test iterate this
// list. Tied to AM_GPU_QUANT_TYPES so CPU and GPU quant support stay in compile-time lockstep (no silent CPU offload
// disablement when a new GPU quant type is added). BF16 is a float type (widened values, no block layout); MXFP4 has
// its own GPU path (quant/mxfp4.cu) outside AM_GPU_MMQ_TYPES.
#define AM_CPU_QUANT_TYPES(X) AM_GPU_QUANT_TYPES(X) X(BF16) X(MXFP4)
