#pragma once

#include "base/result.h"
#include "gguf/quant.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace am {

struct TensorInfo {
    std::string name;
    QuantType type;
    int n_dims = 0;
    std::array<int64_t, 4> ne{1, 1, 1, 1}; // ggml order: ne[0] is the innermost (contiguous) dimension
    uint64_t bytes = 0;
    const std::byte* data = nullptr; // into the read-only mmap of its file
    int file_index = 0;              // into GgufModel::files()
    uint64_t file_offset = 0;        // absolute, for pread and O_DIRECT readers
};

// One model made of one or more GGUF files: split parts, plus companion files such as the engram (PLE)
// table or an MTP pack. Files are mmapped read-only; nothing is copied at open.
class GgufModel {
public:
    // Opens the given files. A path to the first part of a split ("-00001-of-0000N.gguf") pulls in its
    // siblings. Metadata comes from the file that defines general.architecture; tensor names must be
    // unique across files.
    static Result<GgufModel> open(std::span<const std::string> paths);

    GgufModel(GgufModel&&) noexcept;
    GgufModel& operator=(GgufModel&&) noexcept;
    ~GgufModel();

    std::string_view arch() const;
    std::span<const std::string> files() const;

    // Metadata. Integer getters accept any GGUF integer type that fits; float getters accept f32 and f64.
    bool has(std::string_view key) const;
    Result<uint64_t> u64(std::string_view key) const;
    Result<int64_t> i64(std::string_view key) const;
    Result<double> f64(std::string_view key) const;
    Result<bool> boolean(std::string_view key) const;
    Result<std::string> str(std::string_view key) const;
    Result<std::vector<int64_t>> ints(std::string_view key) const;
    Result<std::vector<double>> floats(std::string_view key) const;
    Result<std::vector<std::string>> strs(std::string_view key) const;
    // A key that may hold either one integer for every layer or a per-layer array (llama.cpp's get_key_or_arr).
    Result<std::vector<int64_t>> per_layer_ints(std::string_view key, int n_layers) const;

    const TensorInfo* tensor(std::string_view name) const; // nullptr when absent
    std::span<const TensorInfo> tensors() const;

private:
    struct Impl;
    explicit GgufModel(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
