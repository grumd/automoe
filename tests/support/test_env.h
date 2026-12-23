#pragma once

// Where the tests' external inputs live. Nothing here has a machine-specific default:
// - $AUTOMOE_TEST_MODEL_DIR: the Qwen4-35B-A3B-GGUF snapshot directory. Unset -> the test skips.
// - $AUTOMOE_TEST_GEMMA4_DIR: the gemma-4-26B-A4B-it-GGUF snapshot directory. Unset -> the Gemma tests skip.
// - $AUTOMOE_TEST_DATA: generated fixtures and records. Default: <repo>/.temp-data (git-ignored).
// - $AUTOMOE_TEST_VISION_IMAGES: the vision reference images, by file name. Unset -> the test skips.
// A variable that is set but does not point at what it names is an error, not a skip: a typo should fail.

#include <cstdlib>
#include <doctest.h>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#ifndef AUTOMOE_TEST_DATA_DIR
#error "the build must define AUTOMOE_TEST_DATA_DIR (tests/CMakeLists.txt sets it)"
#endif

namespace am::test {

namespace fs = std::filesystem;

inline bool env_set(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && *v != '\0';
}

// The data root: $AUTOMOE_TEST_DATA if set, otherwise the build's <repo>/.temp-data.
inline fs::path data_root() {
    if (env_set("AUTOMOE_TEST_DATA"))
        return fs::path(std::getenv("AUTOMOE_TEST_DATA"));
    return fs::path(AUTOMOE_TEST_DATA_DIR);
}

// Prints the CTest skip marker and returns. Call from a TEST_CASE, then return.
// When AUTOMOE_TEST_REQUIRE_ALL is set (and not "0"), skips become test failures.
inline void skip(std::string_view why) {
    if (const char* req = std::getenv("AUTOMOE_TEST_REQUIRE_ALL"); req != nullptr && *req != '\0' && std::string_view(req) != "0") {
        FAIL("required test skipped (AUTOMOE_TEST_REQUIRE_ALL): ", why);
        return;
    }
    MESSAGE("[SKIP] ", why);
}

// A fixture directory under the data root. Missing in the default .temp-data skips; a missing directory
// under an explicitly set $AUTOMOE_TEST_DATA is an error.
inline std::optional<fs::path> data_dir(const char* relative) {
    const fs::path p = data_root() / relative;
    if (fs::is_directory(p))
        return p;
    if (env_set("AUTOMOE_TEST_DATA"))
        FAIL("fixture directory not found: ", p.string(), " (check AUTOMOE_TEST_DATA)");
    return std::nullopt;
}

inline std::optional<fs::path> fixture_root() {
    return data_dir("fixtures/qwen4-35b-a3b-ud-q4_k_xl");
}

inline std::optional<fs::path> gemma4_fixture_root() {
    return data_dir("fixtures/gemma4-26b-a4b-it-ud-q4_k_xl");
}

inline std::optional<fs::path> fixture_dump_dir(std::string_view split) {
    const auto root = fixture_root();
    if (!root)
        return std::nullopt;
    const fs::path p = *root / "dump" / split;
    if (!fs::is_directory(p)) {
        if (env_set("AUTOMOE_TEST_DATA"))
            FAIL("dump not found: ", p.string(), " (check AUTOMOE_TEST_DATA)");
        return std::nullopt;
    }
    return p;
}

inline std::optional<fs::path> gguf_fixture_dir() {
    return data_dir("fixtures/gguf");
}

// The vision reference images. Unset skips; set to something that is not a directory is an error.
inline std::optional<fs::path> vision_images() {
    if (!env_set("AUTOMOE_TEST_VISION_IMAGES"))
        return std::nullopt;
    const fs::path p(std::getenv("AUTOMOE_TEST_VISION_IMAGES"));
    if (!fs::is_directory(p))
        FAIL("image directory not found: ", p.string(), " (check AUTOMOE_TEST_VISION_IMAGES)");
    return p;
}

} // namespace am::test
