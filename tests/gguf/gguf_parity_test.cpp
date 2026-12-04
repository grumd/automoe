// Compares GgufModel with llama.cpp's gguf-py on real files, through the summaries tools/gguf_dump.py writes to
// $AUTOMOE_TEST_DATA/fixtures/gguf/*.txt. The format is described in that script.
#include "gguf/gguf.h"
#include "sha256.h"

#include <algorithm>
#include <cstdlib>
#include <doctest.h>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <vector>

using am::GgufModel;
using am::GgufType;
using am::MetaValue;

namespace {

std::filesystem::path fixture_dir() {
    const char* data = std::getenv("AUTOMOE_TEST_DATA");
    const char* home = std::getenv("HOME");
    const std::filesystem::path root = data != nullptr && *data != '\0' ? std::filesystem::path(data)
                                       : home != nullptr ? std::filesystem::path(home) / ".temp-data"
                                                         : std::filesystem::path(".temp-data");
    return root / "fixtures" / "gguf";
}

// Printable ASCII stays, backslash and every other byte become escapes.
std::string escape(std::string_view s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '\\')
            out += "\\\\";
        else if (c >= 0x20 && c < 0x7f)
            out += char(c);
        else
            out += std::format("\\x{:02x}", c);
    }
    return out;
}

std::string value(const GgufModel& m, const MetaValue& v) {
    const std::string_view type = am::gguf_type_name(v.type);
    if (v.is_array)
        return std::format("arr[{}] {} {}", type, v.count, am::test::sha256_hex(v.raw));
    switch (v.type) {
    case GgufType::Str:
        return std::format("{} {}", type, escape(m.str(v.key).value()));
    case GgufType::F32:
        return std::format("{} {:.9g}", type, m.f64(v.key).value());
    case GgufType::F64:
        return std::format("{} {:.17g}", type, m.f64(v.key).value());
    case GgufType::Bool:
        return std::format("{} {}", type, m.boolean(v.key).value());
    case GgufType::I8:
    case GgufType::I16:
    case GgufType::I32:
    case GgufType::I64:
        return std::format("{} {}", type, m.i64(v.key).value());
    default:
        return std::format("{} {}", type, m.u64(v.key).value());
    }
}

std::vector<std::string> summary(const GgufModel& m, const std::string& paths_line) {
    std::vector<std::string> lines{paths_line};
    for (size_t i = 0; i < m.files().size(); ++i)
        lines.push_back(std::format("file {} {}", i, m.files()[i]));
    for (const MetaValue& v : m.metadata())
        lines.push_back(std::format("kv {} {}", v.key, value(m, v)));
    for (const am::TensorInfo& t : m.tensors()) {
        std::string ne;
        for (int j = 0; j < t.n_dims; ++j)
            ne += std::format("{}{}", j > 0 ? "," : "", t.ne[size_t(j)]);
        const std::span<const std::byte> head(t.data, std::min<uint64_t>(t.bytes, 4096));
        lines.push_back(std::format("tensor {} {} {} {} {} {} {}", t.name, am::quant_info(t.type)->name, ne,
                                    t.file_index, t.file_offset, t.bytes, am::test::sha256_hex(head)));
    }
    return lines;
}

std::string excerpt(const std::string& line, size_t col) {
    const size_t from = col > 60 ? col - 60 : 0;
    return (from > 0 ? "..." : "") + line.substr(from, 200);
}

} // namespace

TEST_CASE("GgufModel matches gguf-py on the fixture models") {
    const std::filesystem::path dir = fixture_dir();
    std::vector<std::filesystem::path> fixtures;
    if (std::filesystem::is_directory(dir))
        for (const auto& e : std::filesystem::directory_iterator(dir))
            if (e.path().extension() == ".txt")
                fixtures.push_back(e.path());
    std::sort(fixtures.begin(), fixtures.end());
    REQUIRE_MESSAGE(!fixtures.empty(), "no GGUF fixtures in ", dir.string(),
                    ". Generate them with `python3 -I tools/gguf_dump.py <name> <model.gguf> [companion ...]` "
                    "or set AUTOMOE_TEST_DATA.");

    for (const auto& fixture : fixtures) {
        INFO("fixture ", fixture.string());
        std::ifstream in(fixture);
        std::vector<std::string> want;
        for (std::string line; std::getline(in, line);)
            want.push_back(line);
        REQUIRE((!want.empty() && want[0].starts_with("paths ")));

        std::vector<std::string> paths;
        for (size_t at = 6; at <= want[0].size();) {
            const size_t end = std::min(want[0].find(' ', at), want[0].size());
            paths.push_back(want[0].substr(at, end - at));
            at = end + 1;
        }
        auto model = GgufModel::open(paths);
        REQUIRE_MESSAGE(model.ok(), model.error().message);

        const std::vector<std::string> got = summary(model.value(), want[0]);
        for (size_t i = 0; i < std::min(want.size(), got.size()); ++i) {
            if (want[i] == got[i])
                continue;
            const auto diff = std::mismatch(want[i].begin(), want[i].end(), got[i].begin(), got[i].end());
            const size_t col = size_t(diff.first - want[i].begin());
            FAIL_CHECK("first difference at line ", i + 1, ", column ", col + 1, "\n  gguf-py: ", excerpt(want[i], col),
                       "\n  automoe: ", excerpt(got[i], col));
            break;
        }
        CHECK_MESSAGE(want.size() == got.size(), "gguf-py has ", want.size(), " lines, automoe ", got.size());
    }
}
