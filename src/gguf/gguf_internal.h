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

// A read-only mapping of a whole file.
class MappedFile {
public:
    static Result<MappedFile> open(const std::string& path);

    MappedFile(MappedFile&& o) noexcept : bytes_(std::exchange(o.bytes_, {})) {}
    MappedFile& operator=(MappedFile&&) = delete;
    ~MappedFile();

    std::span<const std::byte> bytes() const { return bytes_; }

private:
    explicit MappedFile(std::span<const std::byte> bytes) : bytes_(bytes) {}
    std::span<const std::byte> bytes_;
};

struct ParsedFile {
    std::vector<MetaValue> meta;
    std::vector<TensorInfo> tensors;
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
Result<ParsedFile> parse_file(std::span<const std::byte> file, int file_index);

} // namespace gguf_detail

struct GgufModel::Impl {
    std::vector<std::string> paths;
    std::vector<gguf_detail::MappedFile> maps;
    std::vector<MetaValue> meta; // of the file that defines general.architecture
    std::string_view arch;
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t, gguf_detail::StringHash, std::equal_to<>> index;
    std::vector<MetaValue> mmproj_meta; // of the vision projector companion, empty when absent
    int mmproj_file = -1;
};

} // namespace am
