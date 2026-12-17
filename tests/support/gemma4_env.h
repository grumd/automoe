#pragma once

// The Gemma 4 tests' inputs:
// - $AUTOMOE_TEST_GEMMA4_DIR: the unsloth gemma-4-26B-A4B-it-GGUF snapshot directory. Unset -> the test skips.
// - the llama.cpp fixtures tools/fixtures/gemma4_model_fixtures.py writes under the data root (test_env.h).

#include "test_env.h"

#include <optional>
#include <string>
#include <string_view>

namespace am::test {

// The UD-Q4_K_XL file of $AUTOMOE_TEST_GEMMA4_DIR; nullopt when the variable is unset.
inline std::optional<std::string> gemma4_model_path() {
    if (!env_set("AUTOMOE_TEST_GEMMA4_DIR"))
        return std::nullopt;
    const fs::path p = fs::path(std::getenv("AUTOMOE_TEST_GEMMA4_DIR")) / "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf";
    if (!fs::exists(p))
        FAIL("gemma4 model file not found: ", p.string(), " (check AUTOMOE_TEST_GEMMA4_DIR)");
    return p.string();
}

// <fixture root>/<sub>, e.g. "dump/short" or "greedy"; nullopt (or a failure under an explicit data root) when absent.
inline std::optional<fs::path> gemma4_fixture(std::string_view sub) {
    const auto root = gemma4_fixture_root();
    if (!root)
        return std::nullopt;
    const fs::path p = *root / sub;
    if (!fs::exists(p)) {
        if (env_set("AUTOMOE_TEST_DATA"))
            FAIL("gemma4 fixture not found: ", p.string(), " (run tools/fixtures/gemma4_model_fixtures.py)");
        return std::nullopt;
    }
    return p;
}

} // namespace am::test
