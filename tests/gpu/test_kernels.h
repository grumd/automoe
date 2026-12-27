#pragma once

// Test kernels (test_kernels.cu), launched on a raw stream (Stream::get()). Each aborts on a launch error.

#include <cstddef>
#include <cstdint>
#include <driver_types.h>

namespace am::test {

// One thread spins on the global timer for `ns`.
void sleep_ns(cudaStream_t s, uint64_t ns);
void store_u32(cudaStream_t s, uint32_t* dst, uint32_t value);
void copy_u32(cudaStream_t s, uint32_t* dst, const uint32_t* src, size_t n);
// out[i] = in[i] * in[i] * 0.75f + in[i] * 0.5f - 1.0f
void transform(cudaStream_t s, const float* in, float* out, size_t n);

// VMM checks: chunk c of `p` holds word j = base[c] + j.
void fill_pattern(cudaStream_t s, uint32_t* p, size_t words, uint32_t base);
void increment(cudaStream_t s, uint32_t* p, size_t words);
// Adds the number of words that differ from the pattern of `expected_base` (one entry per chunk) to `*bad`.
void count_mismatches(cudaStream_t s, const uint32_t* p, size_t words_per_chunk, size_t chunks,
                      const uint32_t* expected_base, unsigned long long* bad);

// Doorbell graph check: produce increments *ctr and stores it to the host word *in; consume counts a step whose
// host word *out isn't 3 * ctr + 1 in *err.
void produce(cudaStream_t s, uint64_t* ctr, uint64_t* in);
void consume(cudaStream_t s, const uint64_t* ctr, const uint64_t* out, uint64_t* err);

// Device function pointer for gpu::kernel_occupancy() tests.
const void* copy_kernel_fn();

} // namespace am::test
