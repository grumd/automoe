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
    const std::byte* data = nullptr; // non-null only for synthetic in-memory tensors (unit tests)
    int file_index = 0;              // into GgufModel::files()
    uint64_t file_offset = 0;        // absolute byte offset in its file
    int read_fd = -1;                // borrowed fd owned by GgufModel (-1 for in-memory tensors)
};

// Reads `bytes` of `tensor` starting at byte `offset` into `dst` (memcpy when `tensor.data` is set, else pread).
Status read_tensor_range(const TensorInfo& tensor, uint64_t offset, void* dst, size_t bytes);
Status read_tensor_range(const TensorInfo& tensor, uint64_t offset, std::span<std::byte> dst);
// Advises the OS to drop clean page-cache pages covering `[offset, offset + bytes)` of `tensor`.
void drop_tensor_cache(const TensorInfo& tensor, uint64_t offset, uint64_t bytes);
void drop_tensor_cache(const TensorInfo& tensor);

// GGUF metadata value types, with their ids in the file (ggml's gguf.h).
enum class GgufType : uint32_t { U8, I8, U16, I16, U32, I32, F32, Bool, Str, Array, U64, I64, F64 };
std::string_view gguf_type_name(GgufType type); // "u8", "str", ...

// One metadata entry as stored in the file; nothing is decoded or copied.
struct MetaValue {
    std::string_view key;
    GgufType type{}; // the element type for arrays
    bool is_array = false;
    uint64_t count = 1;             // elements; 1 for scalars
    std::span<const std::byte> raw; // scalars: the value (strings without their length); arrays: the element payload
};

// A file's metadata, with the same getters as GgufModel. GgufModel's own getters read the main file; the
// mmproj companion's metadata is reached through mmproj_meta() so its keys never leak into the text model's.
class GgufMeta {
public:
    GgufMeta() = default;
    explicit GgufMeta(std::span<const MetaValue> values) : values_(values) {}

    std::span<const MetaValue> values() const { return values_; }

    // Integer getters accept any GGUF integer type that fits; float getters accept f32 and f64.
    bool has(std::string_view key) const;
    Result<uint64_t> u64(std::string_view key) const;
    Result<int64_t> i64(std::string_view key) const;
    Result<double> f64(std::string_view key) const;
    Result<bool> boolean(std::string_view key) const;
    Result<std::string> str(std::string_view key) const;
    Result<std::vector<int64_t>> ints(std::string_view key) const;
    Result<std::vector<double>> floats(std::string_view key) const;
    Result<std::vector<std::string>> strs(std::string_view key) const;
    Result<std::vector<bool>> bools(std::string_view key) const;
    // A key that may hold either one integer for every layer or a per-layer array (llama.cpp's get_key_or_arr).
    Result<std::vector<int64_t>> per_layer_ints(std::string_view key, int n_layers) const;

private:
    std::span<const MetaValue> values_;
};

// One model made of one or more GGUF files: split parts, plus companion files such as the engram (PLE)
// table, an MTP pack, or a vision projector (mmproj). Files are mmapped read-only; nothing is copied at open.
class GgufModel {
public:
    // Opens the given files. A path to the first part of a split ("-00001-of-0000N.gguf") pulls in its
    // siblings; the other paths are companions. A sibling other than the first may be absent when another
    // file holds its tensors: the merged model must still reach the split's declared tensor count. Metadata
    // comes from the one file that defines general.architecture. Tensor names must be unique across files,
    // except that a companion holding only per_layer_token_embd.weight (and maybe its .scale) replaces that
    // tensor of the main file or split set, and an MTP pack companion (its tensors carry .nextn.) replaces the
    // main set's blk tensors with its own, dropping its token_embd and output replicas. Whenever a companion
    // replaces a main-set <stem>.weight, any main-set <stem>.scale / <stem>.input_scale sidecars are replaced or
    // dropped with it. An mmproj companion (general.type = "mmproj" with a vision encoder) only adds tensors; its
    // metadata is kept apart and its general.architecture is ignored. At most one may be given.
    static Result<GgufModel> open(std::span<const std::string> paths);
    // Reads a single GGUF file's header and returns its general.architecture (empty string if absent).
    static Result<std::string> peek_arch(const std::string& path);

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
    Result<std::vector<bool>> bools(std::string_view key) const;
    // A key that may hold either one integer for every layer or a per-layer array (llama.cpp's get_key_or_arr).
    Result<std::vector<int64_t>> per_layer_ints(std::string_view key, int n_layers) const;
    std::span<const MetaValue> metadata() const; // in file order

    // The vision projector companion, when one was opened: its metadata (empty values when absent) and its index
    // into files() (-1 when absent). Its tensors are in tensors() under v.* / mm.* and tensor() finds them.
    bool has_mmproj() const;
    GgufMeta mmproj_meta() const;
    int mmproj_file() const;

    const TensorInfo* tensor(std::string_view name) const; // nullptr when absent
    std::span<const TensorInfo> tensors() const;
    // Advises the OS to drop clean page-cache pages for the tensor data section of every opened file.
    void drop_page_cache() const;

private:
    struct Impl;
    explicit GgufModel(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
