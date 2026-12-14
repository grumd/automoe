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

struct AppConfig {
    std::vector<std::string> models;
    std::string draft_model;
    std::string host = "127.0.0.1";
    int port = 8080;
    std::vector<int> gpus = {0};
    Reserve keep_free_vram{.mib = 512, .from_flag = false};
    Reserve keep_free_ram{.mib = 2048, .from_flag = false};
    EngineOptions engine;
    bool help = false;
};

const char* cli_usage();
Result<AppConfig> parse_cli(int argc, char** argv);

} // namespace am
