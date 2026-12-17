#pragma once

#include "test_env.h"

#include <doctest.h>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace am::test {

// UD-Q4_K_XL and the engram Q8_0 PLE table, from $AUTOMOE_TEST_MODEL_DIR (the Qwen4-35B-A3B-GGUF snapshot
// directory). Returns nullopt when the variable is unset, so callers skip; a set-but-invalid value fails.
inline std::optional<std::vector<std::string>> reference_paths() {
    const char* env = std::getenv("AUTOMOE_TEST_MODEL_DIR");
    if (env == nullptr || *env == '\0')
        return std::nullopt;
    const std::filesystem::path dir(env);
    if (!std::filesystem::is_directory(dir))
        FAIL("AUTOMOE_TEST_MODEL_DIR is not a directory: ", dir.string());
    std::vector<std::string> paths{(dir / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf").string(),
                                   (dir / "engram" / "Qwen4-35B-A3B-engram-Q8_0.gguf_file").string()};
    for (const std::string& p : paths)
        if (!std::filesystem::exists(p))
            FAIL("reference model file not found: ", p, " (check AUTOMOE_TEST_MODEL_DIR)");
    return paths;
}

// The Gemma 4 UD-Q4_K_XL GGUF, from $AUTOMOE_TEST_GEMMA4_DIR (the gemma-4-26B-A4B-it-GGUF snapshot directory).
// Returns nullopt when the variable is unset, so callers skip; a set-but-invalid value fails.
inline std::optional<std::string> gemma4_model_path() {
    const char* env = std::getenv("AUTOMOE_TEST_GEMMA4_DIR");
    if (env == nullptr || *env == '\0')
        return std::nullopt;
    const std::filesystem::path file = std::filesystem::path(env) / "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf";
    if (!std::filesystem::exists(file))
        FAIL("Gemma 4 model file not found: ", file.string(), " (check AUTOMOE_TEST_GEMMA4_DIR)");
    return file.string();
}

} // namespace am::test
