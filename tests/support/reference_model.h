#pragma once

#include <cstdlib>
#include <doctest.h>
#include <filesystem>
#include <string>
#include <vector>

namespace am::test {

// UD-Q4_K_XL and the engram Q8_0 PLE table, from $AUTOMOE_TEST_MODEL_DIR (the Qwen4-35B-A3B-GGUF snapshot directory).
inline std::vector<std::string> reference_paths() {
    const char* env = std::getenv("AUTOMOE_TEST_MODEL_DIR");
    const std::filesystem::path dir =
        env != nullptr && *env != '\0'
            ? std::filesystem::path(env)
            : std::filesystem::path("<hf-hub>/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/"
                                    "85a51187d937d87d799be9a10fa30732ee31432c");
    std::vector<std::string> paths{(dir / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf").string(),
                                   (dir / "engram" / "Qwen4-35B-A3B-engram-Q8_0.gguf_file").string()};
    for (const std::string& p : paths)
        if (!std::filesystem::exists(p))
            FAIL("reference model file not found: ", p, " (set AUTOMOE_TEST_MODEL_DIR to the Qwen4-35B-A3B-GGUF snapshot)");
    return paths;
}

} // namespace am::test
