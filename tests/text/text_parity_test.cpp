// Tokenizer, chat template and output parser parity with llama.cpp on the reference GGUF, through the goldens in
// $AUTOMOE_TEST_DATA/fixtures/qwen4-35b-a3b-ud-q4_k_xl (tools/fixtures/README.md). The model comes from
// $AUTOMOE_TEST_MODEL_DIR.
#include "../gpu/gpu_test.h"
#include "../support/nemochonk_env.h"
#include "../support/reference_model.h"
#include "../support/test_env.h"
#include "base/time.h"
#include "text/chat_template.h"
#include "text/families/gemma/gemma_output.h"
#include "text/families/hy_v4/hy_v4_output.h"
#include "text/families/nemochonk/nemochonk_output.h"
#include "text/families/qwen/qwen_output.h"
#include "text/families/registry.h"
#include "text/tokenizer.h"

#include <cstdlib>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

using am::test::must;
namespace fs = std::filesystem;

namespace {

fs::path model_path() {
    const std::optional<std::vector<std::string>> paths = am::test::reference_paths();
    if (!paths)
        FAIL("reference model path requested after the test passed its input check");
    return fs::path(paths->front());
}

fs::path fixture_dir() {
    const std::optional<fs::path> dir = am::test::fixture_root();
    if (!dir)
        FAIL("fixture path requested after the test passed its input check");
    return *dir;
}

// Skips the test when the model or the goldens are not configured.
bool missing_inputs() {
    if (!am::test::reference_paths()) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return true;
    }
    if (!am::test::fixture_root()) {
        am::test::skip("AUTOMOE_TEST_DATA (or .temp-data) has no reference fixtures");
        return true;
    }
    return false;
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
    if (missing_inputs())
        return;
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
    if (missing_inputs())
        return;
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
    if (missing_inputs())
        return;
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
    if (missing_inputs())
        return;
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

// Gemma 4: the same checks against the goldens in $AUTOMOE_TEST_DATA/fixtures/gemma4-26b-a4b-it-ud-q4_k_xl
// (tools/fixtures/gemma4_text_fixtures.py). The model comes from $AUTOMOE_TEST_GEMMA4_DIR.
namespace {

struct Gemma4Inputs {
    fs::path model;
    fs::path fixtures;
};

// Skips the test when the model is not configured.
std::optional<Gemma4Inputs> gemma4_inputs() {
    const std::optional<std::string> model = am::test::gemma4_model_path();
    if (!model) {
        am::test::skip("AUTOMOE_TEST_GEMMA4_DIR is not set");
        return std::nullopt;
    }
    const std::optional<fs::path> fixtures = am::test::gemma4_fixture_root();
    if (!fixtures) {
        am::test::skip("AUTOMOE_TEST_DATA (or .temp-data) has no Gemma 4 fixtures");
        return std::nullopt;
    }
    return Gemma4Inputs{*model, *fixtures};
}

const Reference& gemma4_reference() {
    static const Reference ref = [] {
        am::GgufModel model = must(am::GgufModel::open(std::vector<std::string>{*am::test::gemma4_model_path()}));
        am::Tokenizer tokenizer = must(am::Tokenizer::from_gguf(model));
        return Reference{std::move(model), std::move(tokenizer)};
    }();
    return ref;
}

} // namespace

TEST_CASE("Gemma 4: the corpus tokenizes as llama-tokenize does, BOS included") {
    const auto in = gemma4_inputs();
    if (!in)
        return;
    const am::Tokenizer& t = gemma4_reference().tokenizer;
    CHECK(t.eos() == 106);
    CHECK(t.bos() == 2);
    CHECK(t.end_of_generation() == std::vector<int32_t>{1, 50, 106});

    const std::vector<std::string> corpus = lines(slurp(repo_fixtures / "tokenizer_corpus.txt"));
    const auto special = golden_tokens(in->fixtures / "tokenizer" / "tokens_special.txt");
    const auto plain = golden_tokens(in->fixtures / "tokenizer" / "tokens_plain.txt");
    REQUIRE(special.size() == corpus.size());
    REQUIRE(plain.size() == corpus.size());
    for (size_t i = 0; i < corpus.size(); ++i) {
        CAPTURE(i);
        CAPTURE(corpus[i]);
        CHECK(t.encode(corpus[i], true) == special[i]);
        // llama-tokenize --no-bos: ours adds the BOS the family forces
        std::vector<int32_t> ids = t.encode(corpus[i], false);
        REQUIRE_FALSE(ids.empty());
        CHECK(ids.front() == 2);
        ids.erase(ids.begin());
        CHECK(ids == plain[i]);
        std::string text;
        for (int32_t id : ids)
            text += t.token_to_piece(id);
        CHECK(text == corpus[i]);
    }

    // Runs of newlines, which a corpus line cannot hold.
    using Json = nlohmann::ordered_json;
    const Json cases = Json::parse(slurp(in->fixtures / "tokenizer" / "newlines.json"));
    REQUIRE(cases.size() > 10);
    for (const Json& c : cases) {
        const std::string text = c.at("text").get<std::string>();
        CAPTURE(text);
        CHECK(t.encode(text, true) == c.at("special").get<std::vector<int32_t>>());
        std::vector<int32_t> ids = t.encode(text, false);
        ids.erase(ids.begin());
        CHECK(ids == c.at("plain").get<std::vector<int32_t>>());
    }
}

TEST_CASE("Gemma 4: the chat goldens render and tokenize as llama-server does") {
    const auto in = gemma4_inputs();
    if (!in)
        return;
    const Reference& ref = gemma4_reference();
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(ref.model, ref.tokenizer));
    size_t n = 0;
    for (const char* dir : {"chats", "chats_gemma4"}) {
        for (const fs::directory_entry& e : fs::directory_iterator(repo_fixtures / dir)) {
            const std::string name = e.path().stem().string();
            CAPTURE(name);
            const auto body = nlohmann::ordered_json::parse(slurp(e.path()));
            const std::string prompt = must(tmpl.apply(body, true));
            CHECK(prompt == slurp(in->fixtures / "chat" / (name + ".prompt.txt")));
            CHECK(ref.tokenizer.encode(prompt, true) ==
                  parse_ids(slurp(in->fixtures / "chat" / (name + ".tokens.txt"))));
            ++n;
        }
    }
    CHECK(n == 19);
}

namespace {

// llama.cpp's reply as comparable fields: calls as (name, arguments string).
struct GemmaReply {
    std::string reasoning;
    std::string content;
    std::vector<std::pair<std::string, std::string>> calls;
};

GemmaReply reply_of(const nlohmann::ordered_json& msg) {
    using Json = nlohmann::ordered_json;
    GemmaReply r;
    r.reasoning = msg.value("reasoning_content", std::string());
    r.content = msg.contains("content") && msg["content"].is_string() ? msg["content"].get<std::string>() : "";
    for (const Json& c : msg.value("tool_calls", Json::array())) {
        const Json& fn = c.contains("function") ? c["function"] : c;
        r.calls.emplace_back(fn.at("name").get<std::string>(), fn.at("arguments").get<std::string>());
    }
    return r;
}

} // namespace

TEST_CASE("Gemma 4: the recorded replies parse to llama-server's messages") {
    const auto in = gemma4_inputs();
    if (!in)
        return;
    using Json = nlohmann::ordered_json;
    size_t n = 0;
    for (const fs::directory_entry& e : fs::directory_iterator(in->fixtures / "parser")) {
        if (e.path().extension() != ".json")
            continue;
        CAPTURE(e.path().stem().string());
        const Json golden = Json::parse(slurp(e.path()));
        const Json tools = golden.at("request").value("tools", Json());
        const bool open = golden.at("prompt").get<std::string>().ends_with("<|channel>thought\n");
        const am::ParsedMessage m = am::parse_gemma_output(golden.at("raw").get<std::string>(), open, tools, true);
        const GemmaReply want = reply_of(golden.at("message"));
        CHECK(m.reasoning == want.reasoning);
        CHECK(m.content == want.content);
        REQUIRE(m.tool_calls.size() == want.calls.size());
        for (size_t i = 0; i < want.calls.size(); ++i) {
            CHECK(m.tool_calls[i].name == want.calls[i].first);
            CHECK(m.tool_calls[i].arguments_json == want.calls[i].second);
        }
        ++n;
    }
    CHECK(n == 8);
}

TEST_CASE("Gemma 4: every prefix of the parser cases parses as llama.cpp's parser does") {
    const auto in = gemma4_inputs();
    if (!in)
        return;
    using Json = nlohmann::ordered_json;
    std::istringstream file(slurp(in->fixtures / "cases" / "prefixes.jsonl"));
    size_t n = 0;
    for (std::string line; std::getline(file, line);) {
        const Json c = Json::parse(line);
        const std::string text = c.at("text").get<std::string>();
        const Json tools = c.value("tools", Json());
        CAPTURE(c.at("name").get<std::string>());
        CAPTURE(text);
        CAPTURE(c.at("enable_thinking").get<bool>());
        const am::ParsedMessage m = am::parse_gemma_output(text, false, tools, !c.at("partial").get<bool>());
        const GemmaReply want = reply_of(c.at("message"));
        CHECK(m.reasoning == want.reasoning);
        CHECK(m.content == want.content);
        REQUIRE(m.tool_calls.size() == want.calls.size());
        for (size_t i = 0; i < want.calls.size(); ++i) {
            CHECK(m.tool_calls[i].name == want.calls[i].first);
            CHECK(m.tool_calls[i].arguments_json == want.calls[i].second);
        }
        ++n;
    }
    CHECK(n > 5000);
}

// NemoChonk: the Tekken v15 tokenizer/chat goldens and Mistral parser cases in
// $AUTOMOE_TEST_DATA/fixtures/nemochonk-nano (tools/fixtures/nemochonk_text_fixtures.py). The model comes from
// $AUTOMOE_TEST_NEMOCHONK_DIR.
namespace {

struct NemochonkInputs {
    fs::path model;
    fs::path fixtures;
};

std::optional<NemochonkInputs> nemochonk_inputs() {
    const std::optional<std::string> model = am::test::nemochonk_model_path();
    if (!model) {
        am::test::skip("AUTOMOE_TEST_NEMOCHONK_DIR is not set");
        return std::nullopt;
    }
    const std::optional<fs::path> fixtures = am::test::nemochonk_fixture_root();
    if (!fixtures) {
        am::test::skip("AUTOMOE_TEST_DATA (or .temp-data) has no NemoChonk fixtures");
        return std::nullopt;
    }
    return NemochonkInputs{*model, *fixtures};
}

const Reference& nemochonk_reference() {
    static const Reference ref = [] {
        am::GgufModel model = must(am::GgufModel::open(std::vector<std::string>{*am::test::nemochonk_model_path()}));
        am::Tokenizer tokenizer = must(am::Tokenizer::from_gguf(model));
        return Reference{std::move(model), std::move(tokenizer)};
    }();
    return ref;
}

} // namespace

TEST_CASE("NemoChonk: the corpus tokenizes as llama-tokenize does, with forced BOS") {
    const auto in = nemochonk_inputs();
    if (!in)
        return;
    const am::Tokenizer& t = nemochonk_reference().tokenizer;
    CHECK(t.vocab_size() == 262144);
    CHECK(t.eos() == 2);
    CHECK(t.bos() == 1);
    CHECK(t.end_of_generation() == std::vector<int32_t>{2});

    const std::vector<std::string> corpus = lines(slurp(repo_fixtures / "tokenizer_corpus.txt"));
    const auto special = golden_tokens(in->fixtures / "tokenizer" / "tokens_special.txt");
    const auto plain = golden_tokens(in->fixtures / "tokenizer" / "tokens_plain.txt");
    REQUIRE(corpus.size() == 291);
    REQUIRE(special.size() == corpus.size());
    REQUIRE(plain.size() == corpus.size());
    for (size_t i = 0; i < corpus.size(); ++i) {
        CAPTURE(i);
        CAPTURE(corpus[i]);
        CHECK(t.encode(corpus[i], true) == special[i]);
        const std::vector<int32_t> ids = t.encode(corpus[i], false, /*add_special=*/false);
        CHECK(ids == plain[i]);
        std::string text;
        for (int32_t id : ids)
            text += t.token_to_piece(id);
        CHECK(text == corpus[i]);
    }

    // Runs of newlines, which a corpus line cannot hold.
    using Json = nlohmann::ordered_json;
    const Json cases = Json::parse(slurp(in->fixtures / "tokenizer" / "newlines.json"));
    REQUIRE(cases.size() > 10);
    for (const Json& c : cases) {
        const std::string text = c.at("text").get<std::string>();
        CAPTURE(text);
        CHECK(t.encode(text, true) == c.at("special").get<std::vector<int32_t>>());
        CHECK(t.encode(text, false, false) == c.at("plain").get<std::vector<int32_t>>());
    }
}

TEST_CASE("NemoChonk: the chat goldens render and tokenize as llama-server does") {
    const auto in = nemochonk_inputs();
    if (!in)
        return;
    const Reference& ref = nemochonk_reference();
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(ref.model, ref.tokenizer));
    size_t n = 0;
    for (const fs::directory_entry& e : fs::directory_iterator(repo_fixtures / "chats_nemochonk")) {
        const std::string name = e.path().stem().string();
        CAPTURE(name);
        const auto body = nlohmann::ordered_json::parse(slurp(e.path()));
        const std::string prompt = must(tmpl.apply(body, true));
        CHECK(prompt == slurp(in->fixtures / "chat" / (name + ".prompt.txt")));
        CHECK(ref.tokenizer.encode(prompt, true) == parse_ids(slurp(in->fixtures / "chat" / (name + ".tokens.txt"))));
        ++n;
    }
    CHECK(n == 11);
}

namespace {

struct NemochonkReply {
    std::string reasoning;
    std::string content;
    std::vector<std::pair<std::string, std::string>> calls;
};

NemochonkReply nemochonk_reply_of(const nlohmann::ordered_json& msg) {
    using Json = nlohmann::ordered_json;
    NemochonkReply r;
    r.reasoning = msg.value("reasoning_content", std::string());
    while (!r.reasoning.empty() && (r.reasoning.back() == ' ' || r.reasoning.back() == '\n' ||
                                    r.reasoning.back() == '\r' || r.reasoning.back() == '\t'))
        r.reasoning.pop_back();
    r.content = msg.contains("content") && msg["content"].is_string() ? msg["content"].get<std::string>() : "";
    for (const Json& c : msg.value("tool_calls", Json::array())) {
        const Json& fn = c.contains("function") ? c["function"] : c;
        r.calls.emplace_back(fn.at("name").get<std::string>(), fn.at("arguments").get<std::string>());
    }
    if (!r.calls.empty()) {
        // The Mistral reference trims content when tool calls are parsed; llama.cpp's parser may leave whitespace.
        const size_t b = r.content.find_first_not_of(" \t\r\n");
        const size_t e = r.content.find_last_not_of(" \t\r\n");
        r.content = b == std::string::npos ? std::string() : r.content.substr(b, e - b + 1);
    }
    return r;
}

void check_reply(const am::ParsedMessage& m, const NemochonkReply& want) {
    CHECK(m.reasoning == want.reasoning);
    CHECK(m.content == want.content);
    REQUIRE(m.tool_calls.size() == want.calls.size());
    for (size_t i = 0; i < want.calls.size(); ++i) {
        CHECK(m.tool_calls[i].name == want.calls[i].first);
        CHECK(m.tool_calls[i].arguments_json == want.calls[i].second);
    }
}

} // namespace

TEST_CASE("NemoChonk: the recorded replies parse to the golden messages") {
    const auto in = nemochonk_inputs();
    if (!in)
        return;
    using Json = nlohmann::ordered_json;
    const fs::path dir = in->fixtures / "parser";
    if (!fs::is_directory(dir)) {
        am::test::skip("the NemoChonk parser goldens are not present");
        return;
    }
    const auto parser = am::make_output_parser("nemochonk");
    size_t n = 0;
    for (const fs::directory_entry& e : fs::directory_iterator(dir)) {
        if (e.path().extension() != ".json")
            continue;
        CAPTURE(e.path().stem().string());
        const Json golden = Json::parse(slurp(e.path()));
        const Json tools = golden.at("request").value("tools", Json());
        const bool open = parser->reasoning_open_from_prompt(golden.at("prompt").get<std::string>());
        const am::ParsedMessage m = am::parse_nemochonk_output(golden.at("raw").get<std::string>(), open, tools, true);
        check_reply(m, nemochonk_reply_of(golden.at("message")));
        ++n;
    }
    CHECK(n == 8);
}

TEST_CASE("NemoChonk: every prefix of the parser cases parses as the golden parser does") {
    const auto in = nemochonk_inputs();
    if (!in)
        return;
    using Json = nlohmann::ordered_json;
    const fs::path path = in->fixtures / "cases" / "prefixes.jsonl";
    if (!fs::exists(path)) {
        am::test::skip("the NemoChonk parser case goldens are not present");
        return;
    }
    std::istringstream file(slurp(path));
    size_t n = 0;
    for (std::string line; std::getline(file, line);) {
        const Json c = Json::parse(line);
        const std::string text = c.at("text").get<std::string>();
        const Json tools = c.value("tools", Json());
        CAPTURE(c.at("name").get<std::string>());
        CAPTURE(text);
        const am::ParsedMessage m = am::parse_nemochonk_output(text, false, tools, !c.at("partial").get<bool>());
        check_reply(m, nemochonk_reply_of(c.at("message")));
        ++n;
    }
    CHECK(n > 500);
}

// Hy4.1-flash: self-contained parser golden checks plus fixture-gated tokenizer parity when AUTOMOE_TEST_HY_V4_MODEL
// is set.
TEST_CASE("Hy4.1-flash: self-contained parser goldens match end-to-end") {
    using Json = nlohmann::ordered_json;
    const auto parser = am::make_output_parser("hy_v4_flash");
    REQUIRE(parser != nullptr);
    CHECK(parser->has_reasoning());

    struct Case {
        std::string_view prompt;
        std::string_view raw;
        std::string_view reasoning;
        std::string_view content;
        std::vector<std::pair<std::string, std::string>> calls;
    };
    const std::vector<Case> cases = {
        {"<|hy_user|>\nhi\n<think:opensource>\n",
         "thinking...</think:opensource>hello world",
         "thinking...",
         "hello world",
         {}},
        {"<|hy_user|>\ncall\n",
         "<think:opensource>need tool</think:opensource>"
         "<tool_calls:opensource><tool_call:opensource>add"
         "<arg_key:opensource>a</arg_key:opensource><arg_value:opensource>2</arg_value:opensource>"
         "<arg_key:opensource>b</arg_key:opensource><arg_value:opensource>3</arg_value:opensource>"
         "</tool_call:opensource></tool_calls:opensource>",
         "need tool",
         "",
         {{"add", R"({"a":2,"b":3})"}}},
    };
    for (const Case& c : cases) {
        const bool open = parser->reasoning_open_from_prompt(c.prompt);
        const am::ParsedMessage m = parser->parse(c.raw, open, Json(), true);
        CHECK(m.reasoning == c.reasoning);
        CHECK(m.content == c.content);
        REQUIRE(m.tool_calls.size() == c.calls.size());
        for (size_t i = 0; i < c.calls.size(); ++i) {
            CHECK(m.tool_calls[i].name == c.calls[i].first);
            CHECK(m.tool_calls[i].arguments_json == c.calls[i].second);
        }
    }
}

TEST_CASE("Hy4.1-flash: tokenizer loads from GGUF when AUTOMOE_TEST_HY_V4_MODEL is set") {
    const char* env = std::getenv("AUTOMOE_TEST_HY_V4_MODEL");
    if (!env || env[0] == '\0' || !fs::exists(env)) {
        am::test::skip("AUTOMOE_TEST_HY_V4_MODEL is not set or missing");
        return;
    }
    const am::GgufModel model = must(am::GgufModel::open(std::vector<std::string>{env}));
    const am::Tokenizer tokenizer = must(am::Tokenizer::from_gguf(model));
    CHECK(tokenizer.family().pre.name == "hy_v4");
    CHECK_FALSE(tokenizer.adds_bos());
}
