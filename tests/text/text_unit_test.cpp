// Tokenizer, Detokenizer and ChatTemplate on small synthetic vocabularies and templates.
#include "../gpu/gpu_test.h"
#include "../support/gguf_writer.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <algorithm>
#include <doctest.h>
#include <string>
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

TEST_CASE("chat template errors come back as errors") {
    am::test::TempDir dir;
    const am::GgufModel model = vocab_model(dir, with_template("{{ raise_exception('no ' ~ messages[0].role) }}"));
    const am::Tokenizer t = must(am::Tokenizer::from_gguf(model));
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(model, t));

    const auto raised =
        tmpl.apply(nlohmann::ordered_json::parse(R"({"messages": [{"role": "user", "content": ""}]})"), true);
    REQUIRE_FALSE(raised.ok());
    CHECK(raised.error().message.find("no user") != std::string::npos);
    for (const char* bad :
         {R"({})", R"({"messages": {}})", R"({"messages": [{"content": "x"}]})", R"({"messages": [{"role": "user"}]})",
          R"({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]})",
          R"({"messages": [{"role": "assistant", "tool_calls": [{"type": "function",
                                "function": {"name": "f", "arguments": "{oops"}}]}]})",
          R"({"messages": [], "tools": [{"type": "web"}]})", R"({"messages": [], "chat_template_kwargs": []})"}) {
        CAPTURE(bad);
        CHECK_FALSE(tmpl.apply(nlohmann::ordered_json::parse(bad), true).ok());
    }

    am::test::TempDir dir2;
    const am::GgufModel broken = vocab_model(dir2, with_template("{% if %}"));
    CHECK_FALSE(am::ChatTemplate::from_gguf(broken, t).ok());
    am::test::TempDir dir3;
    CHECK_FALSE(am::ChatTemplate::from_gguf(vocab_model(dir3), t).ok()); // no tokenizer.chat_template
}
