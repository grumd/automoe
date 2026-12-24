#pragma once

// Internal helpers shared between gguf.cpp (GGUF v3 parser/mmap) and companion.cpp (split & companion merging).
#include "gguf/gguf.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace am {

namespace gguf_detail {

// An opened GGUF file: maps only the header (trimmed right after parsing so tensor data never sits in a VMA)
// and keeps its read-only fd open for pread bulk loading.
class OpenedFile {
public:
    static Result<OpenedFile> open(const std::string& path);

    OpenedFile(OpenedFile&& o) noexcept
        : bytes_(std::exchange(o.bytes_, {})), file_size_(std::exchange(o.file_size_, 0)),
          data_start_(std::exchange(o.data_start_, 0)), fd_(std::exchange(o.fd_, -1)) {}
    OpenedFile& operator=(OpenedFile&&) = delete;
    ~OpenedFile();

    std::span<const std::byte> bytes() const { return bytes_; }
    uint64_t file_size() const { return file_size_; }
    int fd() const { return fd_; }

    // Unmaps everything past the page covering `data_start` and advises sequential reads on the data section.
    void trim_to_header(uint64_t data_start);
    // Advises the OS to drop clean page-cache pages for `[data_start, file_size)`.
    void drop_data_cache() const;

private:
    OpenedFile(std::span<const std::byte> bytes, uint64_t file_size, int fd)
        : bytes_(bytes), file_size_(file_size), fd_(fd) {}
    std::span<const std::byte> bytes_;
    uint64_t file_size_ = 0;
    uint64_t data_start_ = 0;
    int fd_ = -1;
};

struct ParsedFile {
    std::vector<MetaValue> meta;
    std::vector<TensorInfo> tensors;
    uint64_t data_start = 0;
};

struct StringHash {
    using is_transparent = void;
    size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
};

std::string_view as_chars(std::span<const std::byte> s);
bool is_int(GgufType t);
Error wrong_type(const MetaValue& v, std::string_view expected);
Result<int64_t> int_at(const MetaValue& v, uint64_t i);
const MetaValue* find(std::span<const MetaValue> meta, std::string_view key);
Result<uint64_t> get_u64(std::span<const MetaValue> meta, std::string_view key);
Result<std::string_view> get_str(std::span<const MetaValue> meta, std::string_view key);
Result<ParsedFile> parse_file(std::span<const std::byte> file, int file_index, int read_fd);

} // namespace gguf_detail

struct GgufModel::Impl {
    std::vector<std::string> paths;
    std::vector<gguf_detail::OpenedFile> files;
    std::vector<MetaValue> meta; // of the file that defines general.architecture
    std::string_view arch;
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t, gguf_detail::StringHash, std::equal_to<>> index;
    std::vector<MetaValue> mmproj_meta; // of the vision projector companion, empty when absent
    int mmproj_file = -1;
};

} // namespace am
