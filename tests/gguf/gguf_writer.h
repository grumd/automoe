#pragma once

// A small GGUF v3 writer for building synthetic test files. Test code only.
#include "gguf/gguf.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace am::test {

class GgufWriter {
public:
    struct Tensor {
        std::string name;
        uint32_t type;
        std::vector<int64_t> ne;
        std::optional<uint64_t> offset; // relative to the data section; default: packed and aligned
    };

    uint32_t version = 3;
    std::vector<Tensor> tensors;

    template <class T>
    void scalar(std::string_view key, GgufType type, T value) {
        begin_kv(key, type);
        put(value);
    }
    void u32(std::string_view key, uint32_t v) { scalar(key, GgufType::U32, v); }
    void str(std::string_view key, std::string_view v) {
        begin_kv(key, GgufType::Str);
        put_str(v);
    }

    template <class T>
    void array(std::string_view key, GgufType elem, const std::vector<T>& values) {
        begin_kv(key, GgufType::Array);
        put(uint32_t(elem));
        put(uint64_t(values.size()));
        for (const T& v : values)
            put(v);
    }
    void str_array(std::string_view key, const std::vector<std::string>& values) {
        begin_kv(key, GgufType::Array);
        put(uint32_t(GgufType::Str));
        put(uint64_t(values.size()));
        for (const std::string& v : values)
            put_str(v);
    }
    void array_of_arrays(std::string_view key) {
        begin_kv(key, GgufType::Array);
        put(uint32_t(GgufType::Array));
        put(uint64_t(1));
        put(uint32_t(GgufType::U8));
        put(uint64_t(1));
        put(uint8_t(7));
    }
    void alignment(uint32_t a) {
        u32("general.alignment", a);
        alignment_ = a;
    }

    void tensor(std::string name, QuantType type, std::vector<int64_t> ne) {
        tensors.push_back({std::move(name), uint32_t(type), std::move(ne), std::nullopt});
    }

    // Bytes a tensor occupies (0 for unknown types); a pattern fills them so tests can find them.
    static uint64_t tensor_bytes(const Tensor& t) {
        const QuantInfo* q = quant_info(QuantType(t.type));
        if (q == nullptr || t.ne.empty())
            return 0;
        uint64_t rows = 1;
        for (size_t j = 1; j < t.ne.size(); ++j)
            rows *= uint64_t(t.ne[j]);
        return row_bytes(*q, t.ne[0]) * rows;
    }
    static std::byte pattern(size_t tensor_index, uint64_t i) { return std::byte((tensor_index * 31 + i * 7) & 0xff); }

    std::vector<std::byte> bytes() const {
        std::vector<std::byte> out;
        auto append = [&](const void* p, size_t n) {
            const auto* b = static_cast<const std::byte*>(p);
            out.insert(out.end(), b, b + n);
        };
        append("GGUF", 4);
        append(&version, 4);
        const uint64_t n_tensors = tensors.size();
        append(&n_tensors, 8);
        append(&n_kv_, 8);
        out.insert(out.end(), kv_.begin(), kv_.end());

        std::vector<uint64_t> offsets;
        uint64_t next = 0;
        for (const Tensor& t : tensors) {
            const uint64_t len = t.name.size();
            append(&len, 8);
            append(t.name.data(), t.name.size());
            const uint32_t n_dims = uint32_t(t.ne.size());
            append(&n_dims, 4);
            append(t.ne.data(), t.ne.size() * 8);
            append(&t.type, 4);
            const uint64_t offset = t.offset.value_or(next);
            append(&offset, 8);
            offsets.push_back(offset);
            next = align(offset + tensor_bytes(t));
        }

        // Tensors with an explicit offset get no data, so tests can point them anywhere.
        const size_t data_start = align(out.size());
        out.resize(data_start);
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (tensors[i].offset)
                continue;
            const uint64_t n = tensor_bytes(tensors[i]);
            out.resize(std::max<size_t>(out.size(), data_start + offsets[i] + n));
            for (uint64_t k = 0; k < n; ++k)
                out[data_start + offsets[i] + k] = pattern(i, k);
        }
        return out;
    }

    void write(const std::filesystem::path& path) const { write_bytes(path, bytes()); }

    static void write_bytes(const std::filesystem::path& path, const std::vector<std::byte>& b) {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
    }

private:
    template <class T>
    void put(T v) {
        const auto* b = reinterpret_cast<const std::byte*>(&v);
        kv_.insert(kv_.end(), b, b + sizeof(T));
    }
    void put_str(std::string_view s) {
        put(uint64_t(s.size()));
        const auto* b = reinterpret_cast<const std::byte*>(s.data());
        kv_.insert(kv_.end(), b, b + s.size());
    }
    void begin_kv(std::string_view key, GgufType type) {
        put_str(key);
        put(uint32_t(type));
        ++n_kv_;
    }
    uint64_t align(uint64_t x) const { return (x + alignment_ - 1) / alignment_ * alignment_; }

    std::vector<std::byte> kv_;
    uint64_t n_kv_ = 0;
    uint64_t alignment_ = 32;
};

// A fresh directory under the system temp dir, removed with everything in it.
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        static int counter = 0;
        path = std::filesystem::temp_directory_path() /
               ("automoe_gguf_test_" + std::to_string(getpid()) + "_" + std::to_string(counter++));
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~TempDir() { std::filesystem::remove_all(path); }
    std::string file(std::string_view name) const { return (path / name).string(); }
};

} // namespace am::test
