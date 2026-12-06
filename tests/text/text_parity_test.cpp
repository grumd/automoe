// Tokenizer, chat template and output parser parity with llama.cpp on the reference GGUF, through the goldens in
// $AUTOMOE_TEST_DATA/fixtures/qwen4-35b-a3b-ud-q4_k_xl (tools/fixtures/README.md). The model comes from $AUTOMOE_TEST_MODEL_DIR.
#include "../gpu/gpu_test.h"
#include "base/time.h"
#include "text/chat_template.h"
#include "text/qwen_output.h"
#include "text/tokenizer.h"

#include <cstdlib>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using am::test::must;
namespace fs = std::filesystem;

namespace {

fs::path model_path() {
    const char* env = std::getenv("AUTOMOE_TEST_MODEL_DIR");
    const fs::path dir = env != nullptr && *env != '\0'
                             ? fs::path(env)
                             : fs::path("<hf-hub>/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/"
                                        "85a51187d937d87d799be9a10fa30732ee31432c");
    const fs::path p = dir / "UD-Q4_K_XL" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    if (!fs::exists(p))
        FAIL("reference model file not found: ", p.string(), " (set AUTOMOE_TEST_MODEL_DIR to the Qwen4-35B-A3B-GGUF snapshot)");
    return p;
}

fs::path fixture_dir() {
    const char* data = std::getenv("AUTOMOE_TEST_DATA");
    const char* home = std::getenv("HOME");
    const fs::path root = data != nullptr && *data != '\0' ? fs::path(data)
                          : home != nullptr                ? fs::path(home) / ".temp-data"
                                                           : fs::path(".temp-data");
    const fs::path dir = root / "fixtures" / "qwen4-35b-a3b-ud-q4_k_xl";
    if (!fs::exists(dir))
        FAIL("fixtures not found: ", dir.string(), " (set AUTOMOE_TEST_DATA, see tools/fixtures/README.md)");
    return dir;
}

const fs::path repo_fixtures = fs::path(AUTOMOE_SOURCE_DIR) / "tools" / "fixtures";

std::string slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f)
        FAIL("cannot read ", p.string());
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

std::vector<int32_t> parse_ids(std::string_view s) {
    std::vector<int32_t> ids;
    std::istringstream in{std::string(s)};
    for (int32_t id; in >> id;)
        ids.push_back(id);
    return ids;
}

// Lines split on '\n' only, without a final empty line after the last '\n'.
std::vector<std::string> lines(const std::string& text) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start < text.size()) {
        const size_t end = text.find('\n', start);
        out.push_back(text.substr(start, end == text.npos ? text.npos : end - start));
        if (end == text.npos)
            break;
        start = end + 1;
    }
    return out;
}

// "index<TAB>ids" per corpus line.
std::vector<std::vector<int32_t>> golden_tokens(const fs::path& p) {
    std::vector<std::vector<int32_t>> out;
    for (const std::string& line : lines(slurp(p))) {
        const size_t tab = line.find('\t');
        REQUIRE(tab != line.npos);
        REQUIRE(std::stoul(line.substr(0, tab)) == out.size());
        out.push_back(parse_ids(std::string_view(line).substr(tab + 1)));
    }
    return out;
}

struct Reference {
    am::GgufModel model;
    am::Tokenizer tokenizer;
};

const Reference& reference() {
    static const Reference ref = [] {
        am::GgufModel model = must(am::GgufModel::open(std::vector<std::string>{model_path().string()}));
        const am::Stopwatch timer;
        am::Tokenizer tokenizer = must(am::Tokenizer::from_gguf(model));
        MESSAGE("Tokenizer::from_gguf: ", timer.elapsed_ms(), " ms");
        return Reference{std::move(model), std::move(tokenizer)};
    }();
    return ref;
}

} // namespace

TEST_CASE("the corpus tokenizes as llama-tokenize does, and round-trips") {
    const am::Tokenizer& t = reference().tokenizer;
    CHECK(t.vocab_size() == 248320);
    CHECK(t.eos() == 248046);
    CHECK(t.id_of("<|im_end|>") == 248046);

    const std::vector<std::string> corpus = lines(slurp(repo_fixtures / "tokenizer_corpus.txt"));
    const auto special = golden_tokens(fixture_dir() / "tokenizer" / "tokens_special.txt");
    const auto plain = golden_tokens(fixture_dir() / "tokenizer" / "tokens_plain.txt");
    REQUIRE(corpus.size() == 291);
    REQUIRE(special.size() == corpus.size());
    REQUIRE(plain.size() == corpus.size());
    for (size_t i = 0; i < corpus.size(); ++i) {
        CAPTURE(i);
        CAPTURE(corpus[i]);
        CHECK(t.encode(corpus[i], true) == special[i]);
        const std::vector<int32_t> ids = t.encode(corpus[i], false);
        CHECK(ids == plain[i]);
        std::string text;
        for (int32_t id : ids)
            text += t.token_to_piece(id);
        CHECK(text == corpus[i]);
    }
}

TEST_CASE("the chat goldens render and tokenize as llama-server does") {
    const Reference& ref = reference();
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(ref.model, ref.tokenizer));
    for (const char* name : {"system_user", "multi_turn", "tool_call", "reasoning_on", "reasoning_off", "reasoning_low",
                             "empty_system", "content_parts"}) {
        CAPTURE(name);
        const auto body = nlohmann::ordered_json::parse(slurp(repo_fixtures / "chats" / (std::string(name) + ".json")));
        const std::string prompt = must(tmpl.apply(body, true));
        CHECK(prompt == slurp(fixture_dir() / "chat" / (std::string(name) + ".prompt.txt")));
        CHECK(ref.tokenizer.encode(prompt, true) ==
              parse_ids(slurp(fixture_dir() / "chat" / (std::string(name) + ".tokens.txt"))));
    }
}

TEST_CASE("the dump prompts tokenize to the dumped tokens") {
    const am::Tokenizer& t = reference().tokenizer;
    const fs::path dumps = fixture_dir() / "dump";
    CHECK(t.encode(slurp(fixture_dir() / "chat" / "system_user.prompt.txt"), true) ==
          parse_ids(slurp(dumps / "short" / "tokens.txt")));
    CHECK(t.encode(slurp(repo_fixtures / "prompts" / "code.txt"), true) ==
          parse_ids(slurp(dumps / "code" / "tokens.txt")));

    const std::string long_text = slurp(repo_fixtures / "prompts" / "long.txt");
    const std::vector<int32_t> long_ids = t.encode(long_text, true);
    CHECK(long_ids == parse_ids(slurp(dumps / "long" / "tokens.txt")));

    // Warm encode speed on the 16k-token prompt, best of 10.
    double best = 1e9;
    for (int i = 0; i < 10; ++i) {
        const am::Stopwatch timer;
        const std::vector<int32_t> ids = t.encode(long_text, true);
        best = std::min(best, timer.elapsed_ms());
        CHECK(ids.size() == long_ids.size());
    }
    MESSAGE("encode long.txt: ", long_ids.size(), " tokens in ", best, " ms (", best * 1000.0 / double(long_ids.size()),
            " ms per 1k tokens)");
}

TEST_CASE("the recorded replies parse to llama-server's messages") {
    using Json = nlohmann::ordered_json;
    const Reference& ref = reference();
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(ref.model, ref.tokenizer));
    CHECK(ref.tokenizer.end_of_generation() == std::vector<int32_t>{248044, 248046, 248063, 248064, 248065});
    for (const char* name : {"reasoning_on", "reasoning_off", "reasoning_low", "tool_single", "tool_parallel",
                             "tool_after_reasoning", "tool_typed", "tool_multiline"}) {
        CAPTURE(name);
        const Json golden = Json::parse(slurp(fixture_dir() / "parser" / (std::string(name) + ".json")));
        const Json& request = golden.at("request");
        const Json tools = request.value("tools", Json());
        Json kwargs = request.value("chat_template_kwargs", Json::object());
        if (request.contains("reasoning_effort"))
            kwargs["reasoning_effort"] = request["reasoning_effort"];
        Json body = {{"messages", request.at("messages")}, {"chat_template_kwargs", kwargs}};
        if (!tools.is_null())
            body["tools"] = tools;
        // The server's rule: the prompt ends inside <think> when thinking is on.
        const bool open = must(tmpl.apply(body, true)).ends_with("<think>");
        CHECK(open == kwargs.value("enable_thinking", true));

        const am::ParsedMessage m = am::parse_qwen_output(golden.at("raw").get<std::string>(), open, tools, true);
        const Json& want = golden.at("message");
        CHECK(m.reasoning == want.value("reasoning_content", std::string()));
        CHECK(m.content == (want["content"].is_null() ? std::string() : want["content"].get<std::string>()));
        const Json calls = want.value("tool_calls", Json::array());
        REQUIRE(m.tool_calls.size() == calls.size());
        for (size_t i = 0; i < calls.size(); ++i) {
            CHECK(m.tool_calls[i].name == calls[i]["function"]["name"].get<std::string>());
            CHECK(Json::parse(m.tool_calls[i].arguments_json) ==
                  Json::parse(calls[i]["function"]["arguments"].get<std::string>()));
        }
    }
}
