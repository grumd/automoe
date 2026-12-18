// Tokenizer, Detokenizer and ChatTemplate on small synthetic vocabularies and templates, and the Qwen output parser.
#include "../gpu/gpu_test.h"
#include "../support/gguf_writer.h"
#include "text/chat_template.h"
#include "text/families/gemma/gemma_output.h"
#include "text/families/qwen/qwen_output.h"
#include "text/families/registry.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <algorithm>
#include <doctest.h>
#include <format>
#include <span>
#include <string>
#include <utility>
#include <vector>

using am::test::must;

namespace {

// Ids 0-255 are the bytes in the GPT-2 alphabet, then the tokens below.
enum : int32_t { HE = 256, LL, HELL, HELLO, SPACE_WORLD, IM_START, IM_END, USER, PAD, BOS, N_TOKENS };

std::string bpe(std::string_view bytes) {
    std::string s;
    for (char c : bytes)
        s += am::unicode::byte_to_char(uint8_t(c));
    return s;
}

int32_t byte_id(char c) {
    return int32_t(uint8_t(c));
}

struct VocabOptions {
    std::string model = "gpt2";
    std::string pre = "qwen4";
    bool add_bos = false;
    std::string chat_template;
};

VocabOptions with_model(std::string model) {
    VocabOptions o;
    o.model = std::move(model);
    return o;
}
VocabOptions with_pre(std::string pre) {
    VocabOptions o;
    o.pre = std::move(pre);
    return o;
}
VocabOptions with_bos() {
    VocabOptions o;
    o.add_bos = true;
    return o;
}
VocabOptions with_template(std::string source) {
    VocabOptions o;
    o.chat_template = std::move(source);
    return o;
}

am::GgufModel vocab_model(const am::test::TempDir& dir, const VocabOptions& o = {}) {
    std::vector<std::string> tokens;
    for (int b = 0; b < 256; ++b)
        tokens.push_back(bpe(std::string(1, char(b))));
    tokens.insert(tokens.end(),
                  {"he", "ll", "hell", "hello", bpe(" world"), "<|im_start|>", "<|im_end|>", "<u>", "[PAD]", "<s>"});
    std::vector<int32_t> types(N_TOKENS, 1);
    types[IM_START] = 3;
    types[IM_END] = 3;
    types[USER] = 4;
    types[PAD] = 5;
    types[BOS] = 3;

    am::test::GgufWriter w;
    w.str("general.architecture", "test");
    w.str("tokenizer.ggml.model", o.model);
    w.str("tokenizer.ggml.pre", o.pre);
    w.str_array("tokenizer.ggml.tokens", tokens);
    w.array("tokenizer.ggml.token_type", am::GgufType::I32, types);
    // " world" has a vocab entry but no merges lead to it: only ignore_merges finds it.
    w.str_array("tokenizer.ggml.merges", {"h e", "l l", "he ll", "hell o"});
    w.u32("tokenizer.ggml.eos_token_id", IM_END);
    w.u32("tokenizer.ggml.bos_token_id", BOS);
    w.scalar("tokenizer.ggml.add_bos_token", am::GgufType::Bool, uint8_t(o.add_bos));
    if (!o.chat_template.empty())
        w.str("tokenizer.chat_template", o.chat_template);
    const std::string path = dir.file("vocab.gguf");
    w.write(path);
    return must(am::GgufModel::open(std::vector<std::string>{path}));
}

std::string pieces(const am::Tokenizer& t, const std::vector<int32_t>& ids) {
    std::string s;
    for (int32_t id : ids)
        s += t.token_to_piece(id);
    return s;
}

} // namespace

TEST_CASE("merges apply by rank, and a pre-token in the vocab skips them") {
    am::test::TempDir dir;
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(vocab_model(dir)));
    CHECK(t.vocab_size() == N_TOKENS);
    CHECK(t.eos() == IM_END);
    CHECK(t.bos() == BOS);

    // "hellohe" is one pre-token and not a vocab entry: h e l l o h e -> he ll o he -> hell o he -> hello he.
    CHECK(t.encode("hellohe", false) == std::vector<int32_t>{HELLO, HE});
    // " world" is a vocab entry, though no merge builds it.
    CHECK(t.encode("hello world", false) == std::vector<int32_t>{HELLO, SPACE_WORLD});
    // " worlds" isn't: its bytes stay apart.
    CHECK(t.encode(" worlds", false) == std::vector<int32_t>{byte_id(' '), byte_id('w'), byte_id('o'), byte_id('r'),
                                                             byte_id('l'), byte_id('d'), byte_id('s')});
    // Pre-tokenizer: contractions, single digits, punctuation runs, newlines.
    CHECK(t.encode("I'm 42!\n", false) == std::vector<int32_t>{byte_id('I'), byte_id('\''), byte_id('m'), byte_id(' '),
                                                               byte_id('4'), byte_id('2'), byte_id('!'),
                                                               byte_id('\n')});
    CHECK(t.encode("", true).empty());
}

TEST_CASE("special tokens split out with parse_special; user-defined ones always") {
    am::test::TempDir dir;
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(vocab_model(dir)));
    const std::string text = "<|im_start|>hello<u><|im_end|>";

    CHECK(t.encode(text, true) == std::vector<int32_t>{IM_START, HELLO, USER, IM_END});
    const std::vector<int32_t> plain = t.encode(text, false);
    CHECK(std::count(plain.begin(), plain.end(), IM_START) == 0);
    CHECK(std::count(plain.begin(), plain.end(), USER) == 1);
    CHECK(pieces(t, plain) == text);

    CHECK(t.is_special(IM_START));
    CHECK(t.is_special(USER));
    CHECK_FALSE(t.is_special(PAD));
    CHECK_FALSE(t.is_special(HELLO));
    CHECK(t.id_of("<|im_end|>") == IM_END);
    CHECK_FALSE(t.id_of("hello").has_value());
    CHECK_FALSE(t.id_of("<|nope|>").has_value());
}

TEST_CASE("pieces are raw bytes; special tokens give their text, unused ones nothing") {
    am::test::TempDir dir;
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(vocab_model(dir)));
    CHECK(t.token_to_piece(byte_id(' ')) == " ");
    CHECK(t.token_to_piece(0xc3) == "\xc3");
    CHECK(t.token_to_piece(SPACE_WORLD) == " world");
    CHECK(t.token_to_piece(IM_START) == "<|im_start|>");
    CHECK(t.token_to_piece(PAD).empty());
    CHECK(t.token_to_piece(-1).empty());
    CHECK(t.token_to_piece(N_TOKENS).empty());

    const std::string text = "caf\xc3\xa9 \xf0\x9f\x9a\x80\tx";
    CHECK(pieces(t, t.encode(text, false)) == text);
    // Invalid UTF-8 reads as U+FFFD, one per bad byte.
    CHECK(pieces(t, t.encode("a\xff"
                             "b",
                             false)) == "a\xef\xbf\xbd"
                                        "b");
}

TEST_CASE("BOS is added when the vocab asks for it") {
    am::test::TempDir dir;
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(vocab_model(dir, with_bos())));
    CHECK(t.encode("hello", false) == std::vector<int32_t>{BOS, HELLO});
    CHECK(t.encode("", true) == std::vector<int32_t>{BOS});
    // Interior segments of a multi-part prompt can omit the tokenizer's BOS/EOS.
    CHECK(t.encode("hello", false, false) == std::vector<int32_t>{HELLO});
    CHECK(t.encode("", true, false).empty());
}

TEST_CASE("an unsupported tokenizer model or pre-tokenizer fails, naming it") {
    am::test::TempDir dir;
    const auto model = am::Tokenizer::from_gguf(vocab_model(dir, with_model("llama")));
    REQUIRE_FALSE(model.ok());
    CHECK(model.error().message.find("'llama'") != std::string::npos);

    am::test::TempDir dir2;
    const auto pre = am::Tokenizer::from_gguf(vocab_model(dir2, with_pre("qwen35")));
    REQUIRE_FALSE(pre.ok());
    CHECK(pre.error().message.find("'qwen35'") != std::string::npos);
}

// SPM-style BPE (gemma4's vocab type): raw UTF-8 tokens, U+2581 for spaces, <0xXX> byte tokens. No family in the
// registry uses it yet, so the tests pass their own.
namespace {

enum : int32_t {
    S_BOS,
    S_EOS,
    S_TURN,
    S_BYTE0,
    S_SPACE = S_BYTE0 + 256,
    S_NL,
    S_NL2,
    S_A,
    S_B,
    S_H,
    S_E,
    S_L,
    S_O,
    S_HE,
    S_LL,
    S_HELL,
    S_HELLO,
    S_SP_HELLO,
    S_N_TOKENS
};

void split_newlines(std::span<const uint32_t> cpts, std::vector<size_t>& lengths) {
    for (size_t i = 0; i < cpts.size();) {
        const bool nl = cpts[i] == '\n';
        size_t j = i;
        while (j < cpts.size() && (cpts[j] == '\n') == nl)
            ++j;
        lengths.push_back(j - i);
        i = j;
    }
}

const am::TextFamily spm_family = {.pre = {"", split_newlines, false},
                                   .tokenizer_model = "spmtest",
                                   .bpe_kind = am::BpeKind::Spm,
                                   .newline_run_lookup = true,
                                   .force_bos = false,
                                   .closed_turn = {},
                                   .model_turn = {},
                                   .eog_texts = {},
                                   .matches_arch = nullptr,
                                   .make_parser = nullptr};

am::GgufModel spm_model(const am::test::TempDir& dir, bool add_bos = false) {
    std::vector<std::string> tokens = {"<s>", "<eos>", "<turn>"};
    std::vector<int32_t> types = {3, 3, 3};
    for (int b = 0; b < 256; ++b) {
        tokens.push_back(std::format("<0x{:02X}>", b));
        types.push_back(6);
    }
    for (const char* t : {"\xe2\x96\x81", "\n", "\n\n", "a", "b", "h", "e", "l", "o", "he", "ll", "hell", "hello",
                          "\xe2\x96\x81hello"}) {
        tokens.push_back(t);
        types.push_back(1);
    }
    am::test::GgufWriter w;
    w.str("general.architecture", "test");
    w.str("tokenizer.ggml.model", "spmtest");
    w.str_array("tokenizer.ggml.tokens", tokens);
    w.array("tokenizer.ggml.token_type", am::GgufType::I32, types);
    w.str_array("tokenizer.ggml.merges", {"h e", "l l", "he ll", "hell o", "\xe2\x96\x81 hello"});
    w.u32("tokenizer.ggml.eos_token_id", S_EOS);
    w.u32("tokenizer.ggml.bos_token_id", S_BOS);
    w.scalar("tokenizer.ggml.add_bos_token", am::GgufType::Bool, uint8_t(add_bos));
    const std::string path = dir.file("spm.gguf");
    w.write(path);
    return must(am::GgufModel::open(std::vector<std::string>{path}));
}

} // namespace

TEST_CASE("SPM-style BPE: spaces are U+2581, merges run over raw UTF-8") {
    am::test::TempDir dir;
    const am::GgufModel model = spm_model(dir);
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(model, spm_family));
    CHECK(t.vocab_size() == S_N_TOKENS);

    CHECK(t.encode("hello", false) == std::vector<int32_t>{S_HELLO});
    // No space prefix is added; a leading space merges into the word.
    CHECK(t.encode(" hello", false) == std::vector<int32_t>{S_SP_HELLO});
    CHECK(t.encode("hello hello", false) == std::vector<int32_t>{S_HELLO, S_SP_HELLO});
    // Whitespace runs: no merge joins escaped spaces.
    CHECK(t.encode("a  b", false) == std::vector<int32_t>{S_A, S_SPACE, S_SPACE, S_B});
    CHECK(t.encode("  ", false) == std::vector<int32_t>{S_SPACE, S_SPACE});
    CHECK(t.encode("", true).empty());
}

TEST_CASE("SPM-style BPE: unknown bytes fall back to <0xXX> tokens") {
    am::test::TempDir dir;
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(spm_model(dir), spm_family));
    CHECK(t.encode("\xc3\xa9", false) == std::vector<int32_t>{S_BYTE0 + 0xc3, S_BYTE0 + 0xa9});
    CHECK(t.encode("a\xf0\x9f\x9a\x80", false) ==
          std::vector<int32_t>{S_A, S_BYTE0 + 0xf0, S_BYTE0 + 0x9f, S_BYTE0 + 0x9a, S_BYTE0 + 0x80});
    CHECK(t.encode("\t", false) == std::vector<int32_t>{S_BYTE0 + 9});
    // Invalid UTF-8 reads as U+FFFD, then falls back to its bytes.
    CHECK(t.encode("\xff", false) == std::vector<int32_t>{S_BYTE0 + 0xef, S_BYTE0 + 0xbf, S_BYTE0 + 0xbd});
}

TEST_CASE("SPM-style BPE: a newline-only run that is a vocab entry is one token") {
    am::test::TempDir dir;
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(spm_model(dir), spm_family));
    CHECK(t.encode("\n", false) == std::vector<int32_t>{S_NL});
    // "\n\n" has an entry but no merge builds it: only the direct lookup finds it.
    CHECK(t.encode("\n\n", false) == std::vector<int32_t>{S_NL2});
    CHECK(t.encode("\n\n\n", false) == std::vector<int32_t>{S_NL, S_NL, S_NL});
    CHECK(t.encode("a\n\nb\nhello", false) == std::vector<int32_t>{S_A, S_NL2, S_B, S_NL, S_HELLO});
}

TEST_CASE("SPM-style BPE: newline-run lookup is per family") {
    am::test::TempDir dir;
    am::TextFamily plain = spm_family;
    plain.newline_run_lookup = false;
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(spm_model(dir), plain));
    // No merge builds "\n\n", so without the direct lookup it stays two tokens.
    CHECK(t.encode("\n\n", false) == std::vector<int32_t>{S_NL, S_NL});
}

TEST_CASE("SPM-style BPE: specials, BOS and pieces") {
    am::test::TempDir dir;
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(spm_model(dir, true), spm_family));
    CHECK(t.encode("a<turn> b", true) == std::vector<int32_t>{S_BOS, S_A, S_TURN, S_SPACE, S_B});
    CHECK(t.encode("a<turn> b", true, false) == std::vector<int32_t>{S_A, S_TURN, S_SPACE, S_B});
    CHECK(t.encode("<turn>", true) == std::vector<int32_t>{S_BOS, S_TURN});
    CHECK(t.encode("<turn>", false) != std::vector<int32_t>{S_BOS, S_TURN}); // plain text without parse_special
    CHECK(t.is_special(S_TURN));
    CHECK_FALSE(t.is_special(S_BYTE0 + 65));
    CHECK_FALSE(t.is_special(S_SPACE));

    CHECK(t.token_to_piece(S_SPACE) == " ");
    CHECK(t.token_to_piece(S_SP_HELLO) == " hello");
    CHECK(t.token_to_piece(S_BYTE0 + 0xc3) == "\xc3");
    CHECK(t.token_to_piece(S_BYTE0 + 0x0a) == "\n");
    CHECK(t.token_to_piece(S_TURN) == "<turn>");
    CHECK(t.token_to_piece(S_N_TOKENS).empty());
}

TEST_CASE("SPM-style BPE: encode then detokenize round-trips") {
    am::test::TempDir dir;
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(spm_model(dir), spm_family));
    for (const std::string text : {"hello hello", " hello  world \n\n\n x\t", "caf\xc3\xa9 \xf0\x9f\x9a\x80!",
                                   "\xe2\x96\x81 raw U+2581", "  \n  \n"}) {
        am::Detokenizer d(t);
        std::string out;
        for (int32_t id : t.encode(text, false))
            out += d.push(id);
        out += d.flush();
        // A literal U+2581 in the text comes back as a space: the vocab can't tell them apart.
        std::string expected = text;
        for (size_t pos; (pos = expected.find("\xe2\x96\x81")) != std::string::npos;)
            expected.replace(pos, 3, " ");
        CHECK(out == expected);
    }
}

TEST_CASE("the family is chosen by tokenizer.ggml.pre, else by tokenizer.ggml.model") {
    CHECK(am::find_text_family("qwen4", "gpt2") != nullptr);
    CHECK(am::find_text_family("qwen4", "anything") == am::find_text_family("qwen4", "gpt2"));
    CHECK(am::find_text_family("", "gpt2") == nullptr); // gpt2 families name a pre-tokenizer
    CHECK(am::find_text_family("nope", "gpt2") == nullptr);
    CHECK(am::find_text_family("", "") == nullptr);

    am::test::TempDir dir;
    const auto mismatch = am::Tokenizer::from_gguf(spm_model(dir), *am::find_text_family("qwen4", "gpt2"));
    REQUIRE_FALSE(mismatch.ok());
    CHECK(mismatch.error().message.find("'spmtest'") != std::string::npos);
}

TEST_CASE("the detokenizer emits only complete UTF-8") {
    am::test::TempDir dir;
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(vocab_model(dir)));

    SUBCASE("a character split across tokens") {
        am::Detokenizer d(t);
        CHECK(d.push(byte_id('a')) == "a");
        CHECK(d.push(0xf0).empty());
        CHECK(d.push(0x9f).empty());
        CHECK(d.push(0x9a).empty());
        CHECK(d.push(0x80) == "\xf0\x9f\x9a\x80");
        CHECK(d.push(IM_END) == "<|im_end|>");
        CHECK(d.flush().empty());
    }
    SUBCASE("invalid bytes become U+FFFD") {
        am::Detokenizer d(t);
        CHECK(d.push(0xff) == "\xef\xbf\xbd");
        CHECK(d.push(0x80) == "\xef\xbf\xbd"); // a stray continuation byte
        CHECK(d.push(0xc3).empty());
        CHECK(d.push(byte_id('a')) == "\xef\xbf\xbd"
                                      "a");    // a lead byte cut short
        CHECK(d.push(0xc0) == "\xef\xbf\xbd"); // never valid (overlong)
        CHECK(d.push(0xed).empty());
        CHECK(d.push(0xa0) == "\xef\xbf\xbd\xef\xbf\xbd"); // a surrogate
        CHECK(d.push(0x80) == "\xef\xbf\xbd");
    }
    SUBCASE("an incomplete character at the end of the stream") {
        am::Detokenizer d(t);
        CHECK(d.push(0xe2).empty());
        CHECK(d.push(0x82).empty());
        CHECK(d.flush() == "\xef\xbf\xbd");
        CHECK(d.flush().empty());
    }
}

TEST_CASE("the chat template renders a normalized request") {
    am::test::TempDir dir;
    // The macro also checks that minja's macros don't leak their scope (ASan in the debug preset).
    const std::string source = "{% macro tag(x) %}<{{ x }}>{% endmacro %}{{ bos_token }}{{ tag(0) }}"
                               "{% for m in messages %}[{{ m.role }}:{{ m.content }}"
                               "{% if m.tool_calls %}{% for k, v in m.tool_calls[0].function.arguments | items %}"
                               "({{ k }}={{ v }}){% endfor %}{% endif %}]{% endfor %}"
                               "{% if tools %}{{ tools | tojson }}{% endif %}"
                               "{{ [3, 1, 2] | sort | join(',') }};{{ messages | sort(attribute='role') | "
                               "map(attribute='role') | join(',') }};"
                               "{{ enable_thinking }}{% if add_generation_prompt %}{{ eos_token }}{% endif %}";
    const am::GgufModel model = vocab_model(dir, with_template(source));
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(model));
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(model, t));

    const auto body = nlohmann::ordered_json::parse(R"({
        "messages": [
            {"role": "developer", "content": "be brief", "extra": 1},
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "assistant", "content": null, "tool_calls": [{"type": "function", "id": "c1",
                "function": {"name": "f", "arguments": "{\"x\": 1, \"a\": \"y\"}"}}]}
        ],
        "tools": [{"function": {"name": "f"}, "type": "function"}],
        "chat_template_kwargs": {"enable_thinking": false, "bos_token": "ignored"}
    })");
    CHECK(must(tmpl.apply(body, true)) ==
          "<s><0>[system:be brief][user:[{'type': 'text', 'text': 'a'}, {'type': 'text', 'text': 'b'}]]"
          "[assistant:(x=1)(a=y)]"
          R"([{"type": "function", "function": {"name": "f", "description": "", "parameters": {}}}])"
          "1,2,3;assistant,system,user;False<|im_end|>");
    CHECK(must(tmpl.apply(nlohmann::ordered_json::parse(R"({"messages": []})"), false)) == "<s><0>1,2,3;;True");
}

TEST_CASE("messages with image parts flatten to llama.cpp's media marker") {
    am::test::TempDir dir;
    const am::GgufModel model = vocab_model(dir, with_template("{{ messages[0].content }}"));
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(model));
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(model, t));
    const auto render = [&](const char* content) {
        const nlohmann::ordered_json body = nlohmann::ordered_json::parse(
            std::string(R"({"messages": [{"role": "user", "content": )") + content + "}]}");
        return must(tmpl.apply(body, false));
    };
    CHECK(render(R"([{"type": "text", "text": "a"},
                     {"type": "image_url", "image_url": {"url": "/tmp/x.png"}},
                     {"type": "text", "text": "b"}])") == "a<__media__>b");
    CHECK(render(R"([{"type": "image_url", "image_url": {"url": "/tmp/x.png"}},
                     {"type": "text", "text": "b"}])") == "<__media__>b");
    CHECK(render(R"([{"type": "text", "text": "a"},
                     {"type": "image_url", "image_url": {"url": "/tmp/x.png"}}])") == "a<__media__>");
    CHECK(render(R"([{"type": "image_url", "image_url": {"url": "/tmp/x.png"}}])") == "<__media__>");
}

TEST_CASE("chat template errors come back as errors") {
    am::test::TempDir dir;
    const am::GgufModel model = vocab_model(dir, with_template("{{ raise_exception('no ' ~ messages[0].role) }}"));
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(model));
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(model, t));

    const auto raised =
        tmpl.apply(nlohmann::ordered_json::parse(R"({"messages": [{"role": "user", "content": ""}]})"), true);
    REQUIRE_FALSE(raised.ok());
    CHECK(raised.error().message.find("no user") != std::string::npos);
    // Schema-valid body whose stringified tool-call arguments are not valid JSON still returns an Error.
    CHECK_FALSE(tmpl.apply(nlohmann::ordered_json::parse(
                               R"({"messages": [{"role": "assistant", "tool_calls": [{"type": "function",
                                    "function": {"name": "f", "arguments": "{oops"}}]}]})"),
                           true)
                    .ok());

    am::test::TempDir dir2;
    const am::GgufModel broken = vocab_model(dir2, with_template("{% if %}"));
    CHECK_FALSE(am::ChatTemplate::from_gguf(broken, t).ok());
    am::test::TempDir dir3;
    CHECK_FALSE(am::ChatTemplate::from_gguf(vocab_model(dir3), t).ok()); // no tokenizer.chat_template
}

TEST_CASE("the tokenizer's end-of-generation set has EOS") {
    am::test::TempDir dir;
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(vocab_model(dir)));
    CHECK(t.end_of_generation() == std::vector<int32_t>{IM_END});
}

// The Qwen output parser. Expected values were checked against llama.cpp's parser (tools/fixtures/parse_oracle).
namespace {

using Json = nlohmann::ordered_json;

const Json parser_tools = Json::parse(R"([
    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "set_alarm", "parameters": {"type": "object",
        "properties": {"hour": {"type": "integer"}, "enabled": {"type": "boolean"}, "options": {"type": "object"}},
        "required": ["hour", "enabled", "options"]}}},
    {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}
])");

std::string call(std::string_view name, const std::vector<std::pair<std::string, std::string>>& params) {
    std::string s = std::format("<tool_call>\n<function={}>\n", name);
    for (const auto& [k, v] : params)
        s += std::format("<parameter={}>\n{}\n</parameter>\n", k, v);
    return s + "</function>\n</tool_call>";
}

const std::string paris = call("get_weather", {{"city", "Paris"}});

// Both modes give the same result on finished text.
am::ParsedMessage parse(std::string_view text, bool open, const Json& tools = Json()) {
    am::ParsedMessage m = am::parse_qwen_output(text, open, tools, true);
    const am::ParsedMessage partial = am::parse_qwen_output(text, open, tools, false);
    CHECK(partial.reasoning == m.reasoning);
    CHECK(partial.content == m.content);
    CHECK(partial.tool_calls.size() == m.tool_calls.size());
    return m;
}

void check_calls(const am::ParsedMessage& m, const std::vector<std::pair<std::string, std::string>>& calls) {
    REQUIRE(m.tool_calls.size() == calls.size());
    for (size_t i = 0; i < calls.size(); ++i) {
        CHECK(m.tool_calls[i].name == calls[i].first);
        CHECK(m.tool_calls[i].arguments_json == calls[i].second);
    }
}

} // namespace

TEST_CASE("the parser splits reasoning from content") {
    SUBCASE("plain content") {
        const am::ParsedMessage m = parse("Hello world.", false);
        CHECK(m.reasoning.empty());
        CHECK(m.content == "Hello world.");
    }
    SUBCASE("reasoning open, then closed") {
        const am::ParsedMessage m = parse("Let me think.\n</think>\n\nParis.", true);
        CHECK(m.reasoning == "Let me think.");
        CHECK(m.content == "Paris.");
    }
    SUBCASE("reasoning that never closes") {
        const am::ParsedMessage m = parse("Still thinking", true);
        CHECK(m.reasoning == "Still thinking");
        CHECK(m.content.empty());
    }
    SUBCASE("empty reasoning") {
        for (const char* text : {"\n</think>\n\nHi", "</think>Hi"}) {
            CAPTURE(text);
            const am::ParsedMessage m = parse(text, true);
            CHECK(m.reasoning.empty());
            CHECK(m.content == "Hi");
        }
    }
    SUBCASE("with reasoning off, think tags are content") {
        CHECK(parse("<think>x</think>y", false).content == "<think>x</think>y");
    }
}

TEST_CASE("the parser reads tool calls, typed by their schema") {
    SUBCASE("a single call") {
        const am::ParsedMessage m = parse(paris, false, parser_tools);
        CHECK(m.content.empty());
        check_calls(m, {{"get_weather", R"({"city":"Paris"})"}});
    }
    SUBCASE("parallel calls") {
        const am::ParsedMessage m = parse(paris + "\n" + call("get_weather", {{"city", "Tokyo"}}), false, parser_tools);
        check_calls(m, {{"get_weather", R"({"city":"Paris"})"}, {"get_weather", R"({"city":"Tokyo"})"}});
    }
    SUBCASE("content, then a call") {
        const am::ParsedMessage m = parse("Sure.\n\n" + paris, false, parser_tools);
        CHECK(m.content == "Sure.");
        check_calls(m, {{"get_weather", R"({"city":"Paris"})"}});
    }
    SUBCASE("a call after reasoning") {
        const am::ParsedMessage m = parse("Check.\n</think>\n\n" + paris, true, parser_tools);
        CHECK(m.reasoning == "Check.");
        CHECK(m.content.empty());
        check_calls(m, {{"get_weather", R"({"city":"Paris"})"}});
    }
    SUBCASE("reasoning ended by <tool_call>") {
        const am::ParsedMessage m = parse("I need weather" + paris, true, parser_tools);
        CHECK(m.reasoning == "I need weather");
        check_calls(m, {{"get_weather", R"({"city":"Paris"})"}});
    }
    SUBCASE("typed parameters") {
        const am::ParsedMessage m = parse(
            call("set_alarm", {{"hour", "7"}, {"enabled", "true"}, {"options", R"({"snooze": 5, "label": "work"})"}}),
            false, parser_tools);
        check_calls(m, {{"set_alarm", R"({"hour":7,"enabled":true,"options":{"snooze": 5, "label": "work"}})"}});
    }
    SUBCASE("a multi-line string value") {
        const am::ParsedMessage m = parse(
            call("write_file", {{"path", "a.txt"}, {"content", "line 1\n  line 2\n\nline 4"}}), false, parser_tools);
        check_calls(m, {{"write_file", R"({"path":"a.txt","content":"line 1\n  line 2\n\nline 4"})"}});
    }
    SUBCASE("without tools, a call is content") {
        const am::ParsedMessage m = parse(paris, false);
        CHECK(m.content == paris);
        CHECK(m.tool_calls.empty());
    }
}

TEST_CASE("malformed tool calls are handled as llama.cpp does") {
    SUBCASE("text after the calls is dropped") {
        const am::ParsedMessage m = parse(paris + "\nDone.", false, parser_tools);
        CHECK(m.content.empty());
        check_calls(m, {{"get_weather", R"({"city":"Paris"})"}});
    }
    SUBCASE("an unclosed call keeps what it has") {
        check_calls(
            parse("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n", false, parser_tools),
            {{"get_weather", R"({"city":"Paris")"}});
        check_calls(parse("<tool_call>\n<function=get_weather>\n<parameter=city>\nPar", false, parser_tools),
                    {{"get_weather", R"({"city":"Par)"}});
    }
    SUBCASE("an unknown function or a mistyped value drops the calls from there on") {
        const am::ParsedMessage unknown = parse(call("nope", {{"city", "Paris"}}), false, parser_tools);
        CHECK(unknown.content.empty());
        CHECK(unknown.tool_calls.empty());
        check_calls(parse(paris + "\n" + call("nope", {{"city", "x"}}), false, parser_tools),
                    {{"get_weather", R"({"city":"Paris"})"}});
        const am::ParsedMessage typed =
            parse(call("set_alarm", {{"hour", "seven"}, {"enabled", "true"}, {"options", "{}"}}), false, parser_tools);
        CHECK(typed.content.empty());
        CHECK(typed.tool_calls.empty());
    }
}

TEST_CASE("every prefix parses to a prefix of the final message") {
    const std::string full =
        "Let me check both.\n</think>\n\nI'll look it up.\n\n" + paris + "\n" +
        call("set_alarm", {{"hour", "12"}, {"enabled", "false"}, {"options", R"({"label": "a\nb", "n": [1, 2.5]})"}}) +
        "\n" + call("write_file", {{"path", "x"}, {"content", "a\n</parameter\nb"}});
    const am::ParsedMessage final_msg = am::parse_qwen_output(full, true, parser_tools, true);
    REQUIRE(final_msg.tool_calls.size() == 3);
    CHECK(final_msg.reasoning == "Let me check both.");
    CHECK(final_msg.content == "I'll look it up.");
    CHECK(final_msg.tool_calls[2].arguments_json == R"({"path":"x","content":"a\n</parameter\nb"})");

    am::ParsedMessage prev;
    for (size_t n = 0; n <= full.size(); ++n) {
        CAPTURE(n);
        const am::ParsedMessage m =
            am::parse_qwen_output(std::string_view(full).substr(0, n), true, parser_tools, false);
        // No partial tag is ever shown: what a prefix shows is in the final message, and nothing shown is taken back.
        CHECK(final_msg.reasoning.starts_with(m.reasoning));
        CHECK(final_msg.content.starts_with(m.content));
        CHECK(m.reasoning.starts_with(prev.reasoning));
        CHECK(m.content.starts_with(prev.content));
        REQUIRE(m.tool_calls.size() <= final_msg.tool_calls.size());
        REQUIRE(m.tool_calls.size() >= prev.tool_calls.size());
        for (size_t i = 0; i < m.tool_calls.size(); ++i) {
            CHECK(m.tool_calls[i].name == final_msg.tool_calls[i].name);
            CHECK(final_msg.tool_calls[i].arguments_json.starts_with(m.tool_calls[i].arguments_json));
            if (i < prev.tool_calls.size())
                CHECK(m.tool_calls[i].arguments_json.starts_with(prev.tool_calls[i].arguments_json));
        }
        prev = m;
    }
}

TEST_CASE("only the parser's tags are output tags") {
    for (const char* tag : {"<think>", "</think>", "<tool_call>", "</tool_call>"})
        CHECK(am::is_qwen_output_tag(tag));
    for (const char* other : {"<|im_end|>", "<|endoftext|>", "<tool_response>", "think"})
        CHECK_FALSE(am::is_qwen_output_tag(other));
}

// The Gemma 4 output parser. Expected values were checked against llama.cpp's parser (tools/fixtures/parse_oracle);
// the prefix and mutation sweeps against it are in text_parity.
namespace {

const std::string kQ = "<|\"|>";

const Json gemma_tools = Json::parse(R"([
    {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}, "unit": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"]}}},
    {"type": "function", "function": {"name": "create_event", "parameters": {"type": "object",
        "properties": {"title": {"type": "string"}, "attendees": {"type": "array", "items": {"type": "string"}},
                       "location": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
                       "flags": {"type": "object", "additionalProperties": true}},
        "required": ["title"]}}},
    {"type": "function", "function": {"name": "ping"}},
    {"type": "function", "function": {"name": "any_args", "parameters": {"type": "object"}}}
])");

std::string gcall(std::string_view name, std::string_view args) {
    return std::format("<|tool_call>call:{}{{{}}}<tool_call|>", name, args);
}

am::ParsedMessage gparse(std::string_view text, bool open = false, const Json& tools = Json()) {
    return am::parse_gemma_output(text, open, tools, true);
}

} // namespace

TEST_CASE("the Gemma parser splits reasoning from content") {
    SUBCASE("plain content") {
        const am::ParsedMessage m = gparse("Hello.");
        CHECK(m.reasoning.empty());
        CHECK(m.content == "Hello.");
    }
    SUBCASE("thought channel, then content") {
        const am::ParsedMessage m = gparse("<|channel>thought\nStep 1\nStep 2<channel|>The answer.");
        CHECK(m.reasoning == "Step 1\nStep 2");
        CHECK(m.content == "The answer.");
    }
    SUBCASE("the prompt ended inside the thought channel") {
        const am::ParsedMessage m = gparse("Step 1<channel|>Done.", true);
        CHECK(m.reasoning == "Step 1");
        CHECK(m.content == "Done.");
    }
    SUBCASE("an empty thought channel, as thinking off leaves in the prompt") {
        const am::ParsedMessage m = gparse("<|channel>thought\n<channel|>Answer");
        CHECK(m.reasoning.empty());
        CHECK(m.content == "Answer");
    }
    SUBCASE("several thought channels add up") {
        const am::ParsedMessage m = gparse("<|channel>thought\na<channel|>mid <|channel>thought\nb<channel|>end");
        CHECK(m.reasoning == "ab");
        CHECK(m.content == "mid end");
    }
    SUBCASE("the text stops at a <channel|> no thought channel opened") {
        CHECK(gparse("abc<channel|>def").content == "abc");
    }
    SUBCASE("a thought still open") {
        const am::ParsedMessage m = gparse("<|channel>thought\n  hmm");
        CHECK(m.reasoning == "hmm");
        CHECK(m.content.empty());
    }
    SUBCASE("a channel that is no thought channel fits no message") {
        CHECK(am::parse_gemma_output("<|channel>foo", false, Json(), false).content.empty());
        CHECK(gparse("<|channel>foo").content == "<|channel>foo");
    }
    SUBCASE("tool calls are content without tools") {
        const std::string text = "x" + gcall("ping", "");
        CHECK(gparse(text).content == text);
    }
}

TEST_CASE("the Gemma parser reads tool calls by their schema") {
    SUBCASE("a string argument") {
        const am::ParsedMessage m = gparse(gcall("get_weather", "city:" + kQ + "Paris" + kQ), false, gemma_tools);
        check_calls(m, {{"get_weather", R"({"city":"Paris"})"}});
        CHECK(m.content.empty());
    }
    SUBCASE("typed, nested and escaped values") {
        const std::string args = "attendees:[" + kQ + "a" + kQ + "," + kQ + "b" + kQ + "],flags:{n:null,w:true,x:-1.5e3}," +
                                 "location:{name:" + kQ + "HQ" + kQ + "},title:" + kQ + "P \"q\"\nx" + kQ;
        const am::ParsedMessage m = gparse(gcall("create_event", args), false, gemma_tools);
        check_calls(m, {{"create_event", R"({"attendees":["a","b"],"flags":{"n":null,"w":true,"x":-1.5e3},)"
                                         R"("location":{"name":"HQ"},"title":"P \"q\"\nx"})"}});
    }
    SUBCASE("reasoning, content and parallel calls") {
        const std::string text = "<|channel>thought\nuse it<channel|>Sure.\n" +
                                 gcall("get_weather", "city:" + kQ + "A" + kQ) +
                                 gcall("get_weather", "city:" + kQ + "B" + kQ + ",days:2");
        const am::ParsedMessage m = gparse(text, false, gemma_tools);
        CHECK(m.reasoning == "use it");
        CHECK(m.content == "Sure.\n");
        check_calls(m, {{"get_weather", R"({"city":"A"})"}, {"get_weather", R"({"city":"B","days":2})"}});
    }
    SUBCASE("a call may end the thought channel") {
        const am::ParsedMessage m =
            gparse("<|channel>thought\nhmm" + gcall("ping", ""), false, gemma_tools);
        CHECK(m.reasoning == "hmm");
        check_calls(m, {{"ping", "{}"}});
    }
    SUBCASE("a tool without parameters, and one that takes any object") {
        check_calls(gparse(gcall("any_args", "a:1,b:[1,{}],\"c d\":null,<|\"|>e<|\"|>:" + kQ + "x" + kQ), false,
                           gemma_tools),
                    {{"any_args", R"({"a":1,"b":[1,{}],"c d":null,"e":"x"})"}});
    }
    SUBCASE("arguments that break the schema drop the call") {
        // Properties come in name order, required ones must be there, and no others are allowed.
        CHECK(gparse(gcall("get_weather", "days:3,city:" + kQ + "P" + kQ), false, gemma_tools).tool_calls.empty());
        CHECK(gparse(gcall("get_weather", "days:3"), false, gemma_tools).tool_calls.empty());
        CHECK(gparse(gcall("get_weather", "city:" + kQ + "P" + kQ + ",zzz:1"), false, gemma_tools).tool_calls.empty());
        CHECK(gparse(gcall("nope", "a:1"), false, gemma_tools).tool_calls.empty());
    }
    SUBCASE("a reply that ends inside a call keeps the call so far") {
        const am::ParsedMessage m = gparse("<|tool_call>call:get_weather{city:" + kQ + "Pa", false, gemma_tools);
        check_calls(m, {{"get_weather", R"({"city":"Pa)"}});
    }
    SUBCASE("a tool schema llama.cpp cannot read gets any object") {
        const Json tools = Json::parse(R"([{"type": "function", "function": {"name": "t", "parameters": {"type": "object",
            "properties": {"a": {"type": "integer", "minimum": "x"}}, "required": ["a"]}}}])");
        check_calls(gparse(gcall("t", "z:1"), false, tools), {{"t", R"({"z":1})"}});
    }
}

TEST_CASE("the Gemma parser streams: reasoning and content only grow, calls show once named") {
    // As in llama.cpp, a streaming parse of a call may show less than the one before (a call being closed and the
    // next one opening drops the first until its end is seen); ReplyStream sends only growth.
    const std::string text = "<|channel>thought\nplan it<channel|>Okay.\n" +
                             gcall("create_event", "attendees:[" + kQ + "a" + kQ + "],flags:{n:null,w:true,x:12.5}," +
                                                       "title:" + kQ + "Hi \"x\" \xc3\xa9" + kQ) +
                             gcall("get_weather", "city:" + kQ + "B" + kQ + ",days:2");
    const am::ParsedMessage full = gparse(text, false, gemma_tools);
    REQUIRE(full.tool_calls.size() == 2);
    for (size_t n = 0; n <= text.size(); ++n) {
        if (n < text.size() && (static_cast<unsigned char>(text[n]) & 0xC0) == 0x80)
            continue; // not inside a UTF-8 character
        // Tokens arrive whole: a cut inside a special token's text would be plain text for llama.cpp too.
        const size_t open = text.rfind('<', n == 0 ? 0 : n - 1);
        if (open != std::string::npos && open < n && text.find('>', open) >= n && text.find('>', open) - open < 16)
            continue;
        CAPTURE(n);
        const am::ParsedMessage m = am::parse_gemma_output(text.substr(0, n), false, gemma_tools, false);
        CHECK(full.reasoning.starts_with(m.reasoning));
        CHECK(full.content.starts_with(m.content));
        REQUIRE(m.tool_calls.size() <= full.tool_calls.size());
        for (size_t i = 0; i < m.tool_calls.size(); ++i) {
            CHECK(m.tool_calls[i].name == full.tool_calls[i].name);
            CHECK(m.tool_calls[i].arguments_json.starts_with("{"));
        }
    }
}

TEST_CASE("only the Gemma parser's tags are output tags") {
    for (const char* tag : {"<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|turn>", "<|\"|>"})
        CHECK(am::is_gemma_output_tag(tag));
    CHECK_FALSE(am::is_gemma_output_tag("<turn|>"));
    CHECK_FALSE(am::is_gemma_output_tag("<think>"));
    const auto parser = am::make_gemma_output_parser();
    CHECK(parser->reasoning_open_from_prompt("<|turn>model\n<|channel>thought\n"));
    CHECK_FALSE(parser->reasoning_open_from_prompt("<|turn>model\n"));
    CHECK_FALSE(parser->reasoning_open_from_prompt("<|turn>model\n<|channel>thought\n<channel|>"));
}

TEST_CASE("the Gemma 4 family is found by arch and by tokenizer model") {
    const am::TextFamily* f = am::find_text_family("", "gemma4");
    REQUIRE(f != nullptr);
    CHECK(f == am::find_text_family_by_arch("gemma4"));
    CHECK(f->bpe_kind == am::BpeKind::Spm);
    CHECK(f->force_bos);
    CHECK(f->newline_run_lookup);
    CHECK(f != am::find_text_family_by_arch("qwen4"));
    CHECK(am::supported_tokenizer_names().find("gemma4") != std::string::npos);
}

TEST_CASE("a family can force BOS over the GGUF's add_bos_token") {
    am::test::TempDir dir;
    am::TextFamily forced = spm_family;
    forced.force_bos = true;
    const am::GgufModel model = spm_model(dir, false);
    CHECK(must(am::Tokenizer::from_gguf(model, spm_family)).encode("a", false) == std::vector<int32_t>{S_A});
    CHECK(must(am::Tokenizer::from_gguf(model, forced)).encode("a", false) == std::vector<int32_t>{S_BOS, S_A});
}
