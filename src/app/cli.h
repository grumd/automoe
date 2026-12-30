#pragma once

#include "base/result.h"
#include "engine/engine.h"

#include <cstdint>
#include <string>
#include <vector>

namespace am {

struct Reserve {
    uint64_t mib = 0;
    bool from_flag = false;
};

struct VramReserve {
    std::vector<uint64_t> mib = {512};
    bool from_flag = false;
};

struct AppConfig {
    std::vector<std::string> models;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::vector<int> gpus = {0};
    VramReserve keep_free_vram;
    Reserve keep_free_ram{.mib = 4096, .from_flag = false};
    EngineOptions engine;
    bool help = false;
};

const char* cli_usage();
Result<AppConfig> parse_cli(int argc, char** argv);

} // namespace am
