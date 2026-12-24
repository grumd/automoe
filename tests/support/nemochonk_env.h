#pragma once

// The NemoChonk tests' inputs:
// - $AUTOMOE_TEST_NEMOCHONK_DIR: the unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF snapshot directory. Unset -> the test
//   skips. It must contain UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf (or a single .gguf
//   file path); mmproj-BF16.gguf / mmproj-*.gguf and mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf / mtp-*.gguf are
//   optional companions discovered by exact name or prefix.
// - the llama.cpp fixtures tools/fixtures/nemochonk_{model,text,vision}_fixtures.py writes under the data root
//   (test_env.h).

#include "test_env.h"

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>

namespace am::test {

// The native text GGUF of $AUTOMOE_TEST_NEMOCHONK_DIR; nullopt when the variable is unset.
inline std::optional<std::string> nemochonk_model_path() {
    if (!env_set("AUTOMOE_TEST_NEMOCHONK_DIR"))
        return std::nullopt;
    const fs::path dir(std::getenv("AUTOMOE_TEST_NEMOCHONK_DIR"));
    const fs::path exact = dir / "UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf";
    if (fs::exists(exact))
        return exact.string();
    if (fs::is_regular_file(dir) && dir.extension() == ".gguf")
        return dir.string();
    FAIL("NemoChonk model file not found: ", exact.string(), " (check AUTOMOE_TEST_NEMOCHONK_DIR)");
    return std::nullopt;
}

namespace detail {
inline std::optional<std::string> nemochonk_companion(std::string_view prefix, std::string_view exact_name) {
    if (!env_set("AUTOMOE_TEST_NEMOCHONK_DIR"))
        return std::nullopt;
    const fs::path dir(std::getenv("AUTOMOE_TEST_NEMOCHONK_DIR"));
    if (!fs::is_directory(dir))
        return std::nullopt;
    const fs::path exact = dir / exact_name;
    if (fs::is_regular_file(exact))
        return exact.string();
    std::vector<fs::path> matches;
    for (const auto& e : fs::directory_iterator(dir))
        if (e.is_regular_file() && e.path().filename().string().starts_with(prefix) && e.path().extension() == ".gguf")
            matches.push_back(e.path());
    std::sort(matches.begin(), matches.end());
    return matches.empty() ? std::nullopt : std::optional<std::string>(matches.front().string());
}
} // namespace detail

// The optional Pixtral projector next to the native model; nullopt when unset or absent.
inline std::optional<std::string> nemochonk_mmproj_path() {
    return detail::nemochonk_companion("mmproj", "mmproj-BF16.gguf");
}

// The optional separate MTP draft GGUF next to the native model; nullopt when unset or absent.
inline std::optional<std::string> nemochonk_mtp_path() {
    return detail::nemochonk_companion("mtp", "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf");
}

// <fixture root>/<sub>, e.g. "dump/short" or "greedy"; nullopt (or a failure under an explicit data root) when absent.
inline std::optional<fs::path> nemochonk_fixture(std::string_view sub) {
    const auto root = data_dir("fixtures/nemochonk-nano");
    if (!root)
        return std::nullopt;
    const fs::path p = *root / sub;
    if (!fs::exists(p)) {
        if (env_set("AUTOMOE_TEST_DATA"))
            FAIL("nemochonk fixture not found: ", p.string(), " (run tools/fixtures/nemochonk_model_fixtures.py)");
        return std::nullopt;
    }
    return p;
}

inline std::optional<fs::path> nemochonk_fixture_root() {
    return data_dir("fixtures/nemochonk-nano");
}

} // namespace am::test
