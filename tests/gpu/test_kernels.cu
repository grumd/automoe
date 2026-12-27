#include "test_kernels.h"

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

namespace am::test {

namespace {

constexpr int kBlocks = 256;
constexpr int kThreads = 256;

void check_launch(const char* what) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "launch of %s failed: %s\n", what, cudaGetErrorString(err));
        std::abort();
    }
}

__device__ uint64_t global_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void k_sleep(uint64_t ns) {
    uint64_t start = global_ns();
    while (global_ns() - start < ns) {
    }
}

__global__ void k_store(uint32_t* dst, uint32_t value) {
    *dst = value;
}

__global__ void k_copy(uint32_t* dst, const uint32_t* src, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        dst[i] = src[i];
}

__global__ void k_transform(const float* in, float* out, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        out[i] = in[i] * in[i] * 0.75f + in[i] * 0.5f - 1.0f;
}

__global__ void k_fill(uint32_t* p, size_t words, uint32_t base) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x)
        p[i] = base + uint32_t(i);
}

__global__ void k_increment(uint32_t* p, size_t words) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x)
        p[i] += 1;
}

__global__ void k_mismatches(const uint32_t* p, size_t words_per_chunk, size_t chunks, const uint32_t* base,
                             unsigned long long* bad) {
    unsigned long long local = 0;
    size_t words = words_per_chunk * chunks;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x)
        local += p[i] != base[i / words_per_chunk] + uint32_t(i % words_per_chunk);
    if (local != 0)
        atomicAdd(bad, local);
}

__global__ void k_produce(uint64_t* ctr, uint64_t* in) {
    *ctr += 1;
    *reinterpret_cast<volatile uint64_t*>(in) = *ctr;
}

__global__ void k_consume(const uint64_t* ctr, const uint64_t* out, uint64_t* err) {
    if (*reinterpret_cast<const volatile uint64_t*>(out) != 3 * *ctr + 1)
        *err += 1;
}

} // namespace

void sleep_ns(cudaStream_t s, uint64_t ns) {
    k_sleep<<<1, 1, 0, s>>>(ns);
    check_launch("k_sleep");
}

void store_u32(cudaStream_t s, uint32_t* dst, uint32_t value) {
    k_store<<<1, 1, 0, s>>>(dst, value);
    check_launch("k_store");
}

void copy_u32(cudaStream_t s, uint32_t* dst, const uint32_t* src, size_t n) {
    k_copy<<<kBlocks, kThreads, 0, s>>>(dst, src, n);
    check_launch("k_copy");
}

void transform(cudaStream_t s, const float* in, float* out, size_t n) {
    k_transform<<<kBlocks, kThreads, 0, s>>>(in, out, n);
    check_launch("k_transform");
}

void fill_pattern(cudaStream_t s, uint32_t* p, size_t words, uint32_t base) {
    k_fill<<<kBlocks, kThreads, 0, s>>>(p, words, base);
    check_launch("k_fill");
}

void increment(cudaStream_t s, uint32_t* p, size_t words) {
    k_increment<<<kBlocks, kThreads, 0, s>>>(p, words);
    check_launch("k_increment");
}

void count_mismatches(cudaStream_t s, const uint32_t* p, size_t words_per_chunk, size_t chunks,
                      const uint32_t* expected_base, unsigned long long* bad) {
    k_mismatches<<<kBlocks, kThreads, 0, s>>>(p, words_per_chunk, chunks, expected_base, bad);
    check_launch("k_mismatches");
}

void produce(cudaStream_t s, uint64_t* ctr, uint64_t* in) {
    k_produce<<<1, 1, 0, s>>>(ctr, in);
    check_launch("k_produce");
}

void consume(cudaStream_t s, const uint64_t* ctr, const uint64_t* out, uint64_t* err) {
    k_consume<<<1, 1, 0, s>>>(ctr, out, err);
    check_launch("k_consume");
}

const void* copy_kernel_fn() {
    return reinterpret_cast<const void*>(&k_copy);
}

} // namespace am::test
