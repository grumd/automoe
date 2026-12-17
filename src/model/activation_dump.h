#pragma once

#include "base/result.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <driver_types.h>
#include <fstream>
#include <span>
#include <string_view>
#include <vector>

namespace am {

// Writes a step's activations in the llama.cpp fixture format (tools/fixtures/README.md), readable by the tests'
// DumpReader: the families' --debug dump=layers output. Every write syncs the stream, so it is for eager steps only.
class ActivationDumper {
public:
    static Result<ActivationDumper> open(const char* dir, int64_t n_tokens, std::span<const int32_t> tokens);

    void write_f32(std::string_view name, const float* dev_ptr, std::array<int64_t, 4> ne, cudaStream_t stream);
    void write_i32(std::string_view name, const int32_t* dev_ptr, std::array<int64_t, 4> ne, cudaStream_t stream);
    // Rows of `ne[0]` floats separated by `row_stride` floats: an interleaved scratch dumps as a contiguous
    // [ne0, rows] tensor, the fixture's layout.
    Status write_f32_strided(std::string_view name, const float* dev_ptr, int64_t row_stride,
                             std::array<int64_t, 4> ne, cudaStream_t stream);

private:
    void write_host(std::string_view name, const char* type_str, std::array<int64_t, 4> ne, size_t nbytes);
    void write_impl(std::string_view name, const char* type_str, const void* dev_ptr, std::array<int64_t, 4> ne,
                    cudaStream_t stream);

    std::ofstream bin_;
    std::ofstream idx_;
    uint64_t offset_ = 0;
    std::vector<std::byte> host_buf_;
};

} // namespace am
