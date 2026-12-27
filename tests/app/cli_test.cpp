// CLI parsing for --model and --spec flags (MTP, n-gram, DFlash2).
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

TEST_CASE("CLI accepts repeated --model with --spec mtp, ngram, and dflash") {
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--model", "mtp.gguf", "--spec", "mtp"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        REQUIRE(cfg.value().models.size() == 2);
        CHECK(cfg.value().models[1] == "mtp.gguf");
        REQUIRE(cfg.value().engine.drafts.size() == 1);
        CHECK(cfg.value().engine.drafts[0].kind == "mtp");
        CHECK(cfg.value().engine.drafts[0].n_max == 2);
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--model", "mtp.gguf", "--spec", "mtp,ngram"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        REQUIRE(cfg.value().engine.drafts.size() == 2);
        CHECK(cfg.value().engine.drafts[0].kind == "mtp");
        CHECK(cfg.value().engine.drafts[1].kind == "ngram");
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--spec", "mtp", "--spec-mtp-n-max", "3"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        CHECK(cfg.value().engine.drafts[0].n_max == 3);
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--model", "dflash.gguf", "--spec", "dflash"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        REQUIRE(cfg.value().models.size() == 2);
        CHECK(cfg.value().engine.drafts[0].kind == "dflash");
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--spec", "dfly"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        REQUIRE(cfg.value().engine.drafts.size() == 1);
        CHECK(cfg.value().engine.drafts[0].kind == "dfly");
        CHECK(cfg.value().engine.drafts[0].n_max == 7);
        CHECK(cfg.value().engine.drafts[0].p_min == 0.0f);
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--model", "dfly.gguf", "--spec", "dfly,ngram",
                          "--spec-dfly-n-max", "3", "--spec-dfly-p-min", "0.4"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        REQUIRE(cfg.value().models.size() == 2);
        REQUIRE(cfg.value().engine.drafts.size() == 2);
        CHECK(cfg.value().engine.drafts[0].kind == "dfly");
        CHECK(cfg.value().engine.drafts[0].n_max == 3);
        CHECK(cfg.value().engine.drafts[0].p_min == doctest::Approx(0.4f));
        CHECK(cfg.value().engine.drafts[1].kind == "ngram");
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--spec", "dfly,mtp"});
        REQUIRE_FALSE(cfg.ok());
        CHECK(cfg.error().message.find("dfly") != std::string::npos);
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--spec", "dfly,dflash"});
        REQUIRE_FALSE(cfg.ok());
        CHECK(cfg.error().message.find("dflash") != std::string::npos);
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--draft-model", "draft.gguf"});
        REQUIRE_FALSE(cfg.ok());
        CHECK(cfg.error().message.find("unknown option") != std::string::npos);
    }
    CHECK(std::string(am::cli_usage()).find("--draft-model") == std::string::npos);
    CHECK(std::string(am::cli_usage()).find("--max-seqs") != std::string::npos);
}

TEST_CASE("CLI parses --max-seqs with default 4 and rejects out-of-range values") {
    {
        auto cfg = parse({"automoe", "--model", "m.gguf"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        CHECK(cfg.value().engine.max_seqs == 4);
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--max-seqs", "8"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        CHECK(cfg.value().engine.max_seqs == 8);
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--max-seqs", "0"});
        REQUIRE_FALSE(cfg.ok());
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--max-seqs", "65"});
        REQUIRE_FALSE(cfg.ok());
    }
}

TEST_CASE("CLI parses --enable-native-fp4 as opt-in (default off)") {
    {
        auto cfg = parse({"automoe", "--model", "m.gguf"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        CHECK_FALSE(cfg.value().engine.enable_native_fp4);
    }
    {
        auto cfg = parse({"automoe", "--model", "m.gguf", "--enable-native-fp4"});
        REQUIRE_MESSAGE(cfg.ok(), cfg.error().message);
        CHECK(cfg.value().engine.enable_native_fp4);
    }
    CHECK(std::string(am::cli_usage()).find("--enable-native-fp4") != std::string::npos);
}
