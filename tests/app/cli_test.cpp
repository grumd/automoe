// CLI parsing for the shared --spec / --draft-model flags (MTP draft GGUF and DFlash2).
#include "app/cli.h"

#include <doctest.h>
#include <string>
#include <vector>

namespace {

am::Result<am::AppConfig> parse(std::vector<std::string> args) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (std::string& s : args)
        argv.push_back(s.data());
    return am::parse_cli(int(argv.size()), argv.data());
}

} // namespace

TEST_CASE("CLI accepts --draft-model with --spec mtp and keeps dflash rules") {
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--spec", "mtp", "--draft-model", "draft.gguf"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        CHECK(cfg.value().draft_model == "draft.gguf");
        REQUIRE(cfg.value().engine.drafts.size() == 1);
        CHECK(cfg.value().engine.drafts[0].kind == "mtp");
        CHECK(cfg.value().engine.drafts[0].n_max == 2);
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--spec", "mtp,ngram", "--draft-model", "draft.gguf"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        REQUIRE(cfg.value().engine.drafts.size() == 2);
        CHECK(cfg.value().engine.drafts[0].kind == "mtp");
        CHECK(cfg.value().engine.drafts[1].kind == "ngram");
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--spec", "mtp", "--spec-mtp-n-max", "3"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        CHECK(cfg.value().draft_model.empty());
        CHECK(cfg.value().engine.drafts[0].n_max == 3);
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--spec", "dflash", "--draft-model", "draft.gguf"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        CHECK(cfg.value().engine.drafts[0].kind == "dflash");
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--spec", "dflash"});
        REQUIRE_FALSE(cfg.ok());
        CHECK(cfg.error().message.find("needs --draft-model") != std::string::npos);
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--spec", "ngram", "--draft-model", "draft.gguf"});
        REQUIRE_FALSE(cfg.ok());
        CHECK(cfg.error().message.find("--spec mtp or --spec dflash") != std::string::npos);
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--spec", "off", "--draft-model", "draft.gguf"});
        REQUIRE_FALSE(cfg.ok());
        CHECK(cfg.error().message.find("--spec mtp or --spec dflash") != std::string::npos);
    }
    CHECK(std::string(am::cli_usage()).find("--draft-model PATH") != std::string::npos);
}
