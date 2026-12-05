#pragma once

// Reader for the activation dump format (tools/fixtures/README.md). Test code only.
// Reused by the parity tests.

#include "base/log.h"
#include "base/result.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace am::test {

enum class DumpType { F32, I32 };

struct DumpTensorInfo {
    std::string name;
    DumpType type = DumpType::F32;
    std::array<int64_t, 4> ne{1, 1, 1, 1};
    uint64_t offset = 0;
    std::string rows;

    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    size_t nbytes() const { return size_t(nelements()) * 4; }
};

class DumpReader {
public:
    static Result<DumpReader> open(const std::filesystem::path& dir) {
        DumpReader r;
        r.bin_path_ = dir / "tensors.bin";
        if (!std::filesystem::exists(r.bin_path_))
            return make_error("dump tensors.bin not found: {}", r.bin_path_.string());

        const std::filesystem::path index_path = dir / "index.txt";
        std::ifstream idx(index_path);
        if (!idx)
            return make_error("failed to open dump index: {}", index_path.string());

        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty())
                continue;
            if (line[0] == '#') {
                std::istringstream iss(line.substr(1));
                std::string key;
                int64_t val = 0;
                if (iss >> key >> val && key == "n_tokens")
                    r.n_tokens_ = val;
                continue;
            }
            std::istringstream iss(line);
            DumpTensorInfo info;
            std::string type_str;
            if (!(iss >> info.name >> type_str >> info.ne[0] >> info.ne[1] >> info.ne[2] >> info.ne[3] >> info.offset >>
                  info.rows))
                return make_error("malformed index line in {}: {}", index_path.string(), line);
            for (int d = 0; d < 4; ++d) {
                if (info.ne[d] <= 0)
                    return make_error("invalid dim ne[{}]={} for {} in {}", d, info.ne[d], info.name,
                                      index_path.string());
            }
            if (type_str == "f32")
                info.type = DumpType::F32;
            else if (type_str == "i32")
                info.type = DumpType::I32;
            else
                return make_error("unknown dump tensor type '{}' for {}", type_str, info.name);
            std::string key = info.name;
            r.tensors_.emplace(std::move(key), std::move(info));
        }
        if (r.n_tokens_ <= 0)
            return make_error("missing or invalid '# n_tokens' header in {}", index_path.string());

        const std::filesystem::path tok_path = dir / "tokens.txt";
        if (std::filesystem::exists(tok_path)) {
            std::ifstream tf(tok_path);
            int32_t tok = 0;
            while (tf >> tok)
                r.tokens_.push_back(tok);
        }

        return r;
    }

    int64_t n_tokens() const { return n_tokens_; }
    const std::vector<int32_t>& tokens() const { return tokens_; }

    bool has(std::string_view name) const { return tensors_.find(std::string(name)) != tensors_.end(); }

    const DumpTensorInfo& info(std::string_view name) const {
        auto it = tensors_.find(std::string(name));
        if (it == tensors_.end())
            fatal("DumpReader: tensor '{}' not found", name);
        return it->second;
    }

    std::vector<float> read_f32(std::string_view name) const {
        const DumpTensorInfo& t = info(name);
        if (t.type != DumpType::F32)
            fatal("DumpReader: tensor '{}' is not f32", name);
        std::vector<float> out(size_t(t.nelements()));
        read_raw(t, out.data());
        return out;
    }

    std::vector<int32_t> read_i32(std::string_view name) const {
        const DumpTensorInfo& t = info(name);
        if (t.type != DumpType::I32)
            fatal("DumpReader: tensor '{}' is not i32", name);
        std::vector<int32_t> out(size_t(t.nelements()));
        read_raw(t, out.data());
        return out;
    }

private:
    void read_raw(const DumpTensorInfo& t, void* dst) const {
        std::ifstream f(bin_path_, std::ios::binary);
        if (!f)
            fatal("DumpReader: failed to open {}", bin_path_.string());
        f.seekg(std::streamoff(t.offset));
        f.read(static_cast<char*>(dst), std::streamsize(t.nbytes()));
        if (!f)
            fatal("DumpReader: short read for '{}' at offset {} ({} bytes)", t.name, t.offset, t.nbytes());
    }

    std::filesystem::path bin_path_;
    int64_t n_tokens_ = 0;
    std::vector<int32_t> tokens_;
    std::unordered_map<std::string, DumpTensorInfo> tensors_;
};

// Resolves $AUTOMOE_TEST_DATA/fixtures/qwen4-35b-a3b-ud-q4_k_xl/dump/<split> (default $AUTOMOE_TEST_DATA).
inline std::filesystem::path fixture_dump_dir(std::string_view split) {
    const char* data = std::getenv("AUTOMOE_TEST_DATA");
    const char* home = std::getenv("HOME");
    const std::filesystem::path root = data != nullptr && *data != '\0' ? std::filesystem::path(data)
                                       : home != nullptr ? std::filesystem::path(home) / ".temp-data"
                                                         : std::filesystem::path(".temp-data");
    return root / "fixtures" / "qwen4-35b-a3b-ud-q4_k_xl" / "dump" / split;
}

} // namespace am::test
