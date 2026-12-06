// The chat API as pure functions: request validation and mapping, the reply stream (stop strings, deltas) and the
// response formats.
#include "../gpu/gpu_test.h"
#include "../support/gguf_writer.h"
#include "server/api.h"

#include <doctest.h>
#include <string>
#include <vector>

using am::test::must;
using Json = nlohmann::ordered_json;

namespace {

const am::kernels::SamplingParams defaults{
    .temperature = 1.0f, .top_k = 20, .top_p = 0.95f, .min_p = 0.05f, .seed = 0, .step = 0};

am::ChatRequest parse(std::string_view body) {
    return must(am::parse_chat_request(Json::parse(body), defaults, 42));
}

std::pair<std::string, std::string> error_of(std::string_view body) {
    std::string param;
    const am::Result<am::ChatRequest> r = am::parse_chat_request(Json::parse(body), defaults, 42, &param);
    REQUIRE_FALSE(r.ok());
    return {param, r.error().message};
}

am::GgufModel sampling_model(const am::test::TempDir& dir, bool with_keys) {
    am::test::GgufWriter w;
    w.str("general.architecture", "test");
    if (with_keys) {
        w.scalar("general.sampling.temp", am::GgufType::F32, 0.6f);
        w.scalar("general.sampling.top_k", am::GgufType::I32, int32_t(10));
        w.scalar("general.sampling.top_p", am::GgufType::F32, 0.5f);
    }
    const std::string path = dir.file("model.gguf");
    w.write(path);
    return must(am::GgufModel::open(std::vector<std::string>{path}));
}

const std::string tools = R"([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
    "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])";

} // namespace

TEST_CASE("sampling defaults come from the GGUF, else llama.cpp's") {
    am::test::TempDir dir;
    const am::kernels::SamplingParams plain = am::sampling_defaults(sampling_model(dir, false));
    CHECK(plain.temperature == 0.8f);
    CHECK(plain.top_k == 40);
    CHECK(plain.top_p == 0.95f);
    CHECK(plain.min_p == 0.05f);
    am::test::TempDir dir2;
    const am::kernels::SamplingParams keyed = am::sampling_defaults(sampling_model(dir2, true));
    CHECK(keyed.temperature == 0.6f);
    CHECK(keyed.top_k == 10);
    CHECK(keyed.top_p == 0.5f);
    CHECK(keyed.min_p == 0.05f);
}

TEST_CASE("a minimal request takes the defaults") {
    const am::ChatRequest r = parse(R"({"messages": [{"role": "user", "content": "hi"}]})");
    CHECK(r.template_body == Json::parse(R"({"messages": [{"role": "user", "content": "hi"}]})"));
    CHECK(r.tools.is_null());
    CHECK(r.model.empty());
    CHECK_FALSE(r.stream);
    CHECK_FALSE(r.include_usage);
    CHECK_FALSE(r.max_tokens.has_value());
    CHECK(r.stop.empty());
    CHECK_FALSE(r.ignore_eos);
    CHECK(r.sampling.temperature == 1.0f);
    CHECK(r.sampling.top_k == 20);
    CHECK(r.sampling.top_p == 0.95f);
    CHECK(r.sampling.min_p == 0.05f);
    CHECK(r.sampling.seed == 42); // the random seed the server drew
}

TEST_CASE("request fields map to the template, the sampler and the reply") {
    const am::ChatRequest r = parse(R"({"messages": [{"role": "user", "content": "hi"}], "model": "m",
        "stream": true, "stream_options": {"include_usage": true}, "max_completion_tokens": 7, "max_tokens": 9,
        "temperature": 0, "top_k": 5, "top_p": 0.5, "min_p": 0.1, "seed": 3, "stop": ["a", "", "bc"],
        "ignore_eos": true, "n": 1, "logprobs": false, "frequency_penalty": 0, "response_format": {"type": "text"},
        "chat_template_kwargs": {"enable_thinking": false}, "unknown_field": 1})");
    CHECK(r.template_body == Json::parse(R"({"messages": [{"role": "user", "content": "hi"}],
                          "chat_template_kwargs": {"enable_thinking": false}})"));
    CHECK(r.model == "m");
    CHECK(r.stream);
    CHECK(r.include_usage);
    CHECK(r.max_tokens == 7); // max_completion_tokens wins
    CHECK(r.sampling.temperature == 0.0f);
    CHECK(r.sampling.top_k == 5);
    CHECK(r.sampling.top_p == 0.5f);
    CHECK(r.sampling.min_p == 0.1f);
    CHECK(r.sampling.seed == 3);
    CHECK(r.stop == std::vector<std::string>{"a", "bc"});
    CHECK(r.ignore_eos);

    CHECK(parse(R"({"messages": [], "max_tokens": 9})").max_tokens == 9);
    CHECK(parse(R"({"messages": [], "stop": "x"})").stop == std::vector<std::string>{"x"});
    CHECK(parse(R"({"messages": [], "seed": -1})").sampling.seed == 42); // llama.cpp's "random"
    CHECK(parse(R"({"messages": [], "temperature": null})").sampling.temperature == 1.0f);
    // Open WebUI and bench clients send explicit nulls, float defaults and extra fields.
    for (const char* valid : {R"({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
              "frequency_penalty": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0,
              "stream_options": null, "tools": null, "tool_choice": null, "response_format": null,
              "max_tokens": null, "seed": null, "stop": null, "metadata": {"chat_id": "abc"}})",
                              R"({"messages": [{"role": "developer", "content": "be concise"},
                           {"role": "assistant", "content": null, "tool_calls": [
                             {"id": "call_1", "type": "function",
                              "function": {"name": "f", "arguments": "{\"x\":1}"}}]},
                           {"role": "tool", "tool_call_id": "call_1", "name": "f", "content": "ok"},
                           {"role": "user", "content": "thanks"}]})",
                              R"({"messages": [{"role": "assistant", "tool_calls": [
                             {"type": "function", "function": {"name": "f", "arguments": {"x": 1}}}]},
                           {"role": "user", "content": "next"}]})"}) {
        CAPTURE(valid);
        CHECK(am::parse_chat_request(Json::parse(valid), defaults, 42).ok());
    }
}

TEST_CASE("tools and reasoning effort map as llama-server maps them") {
    const am::ChatRequest with_tools = parse(R"({"messages": [], "tools": )" + tools + "}");
    CHECK(with_tools.tools == Json::parse(tools));
    CHECK(with_tools.template_body["tools"] == Json::parse(tools));
    // tool_choice "none" offers the model no tools, and the reply is not parsed for calls.
    const am::ChatRequest none = parse(R"({"messages": [], "tool_choice": "none", "tools": )" + tools + "}");
    CHECK(none.tools.is_null());
    CHECK_FALSE(none.template_body.contains("tools"));

    for (const char* effort : {"none", "off"}) {
        CAPTURE(effort);
        const am::ChatRequest r =
            parse(std::string(R"({"messages": [], "chat_template_kwargs": {"reasoning_effort": "high"},
                                  "reasoning_effort": ")") +
                  effort + R"("})");
        CHECK(r.template_body["chat_template_kwargs"] == Json::parse(R"({"enable_thinking": false})"));
    }
    CHECK(parse(R"({"messages": [], "reasoning_effort": "low"})").template_body["chat_template_kwargs"] ==
          Json::parse(R"({"reasoning_effort": "low"})"));
}

TEST_CASE("invalid and unsupported requests are rejected with a JSON pointer") {
    struct Case {
        const char* body;
        const char* expected_pointer;
    };
    const std::vector<Case> cases = {
        {"[]", ""},
        {"{}", ""},
        {R"({"messages": null})", "/messages"},
        {R"({"messages": {}})", "/messages"},
        {R"({"messages": [5]})", "/messages/0"},
        {R"({"messages": [{"content": "x"}]})", "/messages/0"},
        {R"({"messages": [{"role": "user"}]})", "/messages/0"},
        {R"({"messages": [{"role": 5, "content": "x"}]})", "/messages/0/role"},
        {R"({"messages": [{"role": null, "content": "x"}]})", "/messages/0/role"},
        {R"({"messages": [{"role": "admin", "content": "x"}]})", "/messages/0/role"},
        {R"({"messages": [{"role": "assistant", "content": "x"}]})", "/messages/0/role"},
        {R"({"messages": [{"role": "user", "content": 5}]})", "/messages/0/content"},
        {R"({"messages": [{"role": "user", "content": [{"type": "image_url"}]}]})", "/messages/0/content"},
        {R"({"messages": [{"role": "user", "content": [{"type": "text", "text": 1}]}]})", "/messages/0/content"},
        {R"({"messages": [{"role": "user", "content": "x", "reasoning_content": 1}]})",
         "/messages/0/reasoning_content"},
        {R"({"messages": [{"role": "user", "content": "x", "name": 1}]})", "/messages/0/name"},
        {R"({"messages": [{"role": "tool", "content": "x", "tool_call_id": 1}]})", "/messages/0/tool_call_id"},
        {R"({"messages": [{"role": "user", "content": "x", "tool_calls": {}}]})", "/messages/0/tool_calls"},
        {R"({"messages": [{"role": "assistant", "tool_calls": [{"type": "code", "function": {"name": "f", "arguments": "{}"}}]}, {"role": "user", "content": "x"}]})",
         "/messages/0/tool_calls"},
        {R"({"messages": [{"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "f"}}]}, {"role": "user", "content": "x"}]})",
         "/messages/0/tool_calls"},
        {R"({"messages": [{"role": "assistant", "tool_calls": [{"id": 1, "type": "function", "function": {"name": "f", "arguments": "{}"}}]}, {"role": "user", "content": "x"}]})",
         "/messages/0/tool_calls"},
        {R"({"messages": [], "tools": {}})", "/tools"},
        {R"({"messages": [], "tools": [{"type": "web", "function": {"name": "f"}}]})", "/tools"},
        {R"({"messages": [], "tools": [{"type": "function", "function": {}}]})", "/tools"},
        {R"({"messages": [], "tools": [{"type": "function", "function": {"name": "f", "description": 1}}]})", "/tools"},
        {R"({"messages": [], "tools": [{"type": "function", "function": {"name": "f", "parameters": []}}]})", "/tools"},
        {R"({"messages": [], "tool_choice": "required"})", "/tool_choice"},
        {R"({"messages": [], "chat_template_kwargs": []})", "/chat_template_kwargs"},
        {R"({"messages": [], "reasoning_effort": 1})", "/reasoning_effort"},
        {R"({"messages": [], "model": 1})", "/model"},
        {R"({"messages": [], "stream": "yes"})", "/stream"},
        {R"({"messages": [], "ignore_eos": 1})", "/ignore_eos"},
        {R"({"messages": [], "stream_options": true})", "/stream_options"},
        {R"({"messages": [], "stream_options": {"include_usage": "yes"}})", "/stream_options"},
        {R"({"messages": [], "max_tokens": 0})", "/max_tokens"},
        {R"({"messages": [], "max_tokens": -1})", "/max_tokens"},
        {R"({"messages": [], "max_tokens": "5"})", "/max_tokens"},
        {R"({"messages": [], "max_tokens": 2147483648})", "/max_tokens"},
        {R"({"messages": [], "max_completion_tokens": 1.5})", "/max_completion_tokens"},
        {R"({"messages": [], "temperature": -1})", "/temperature"},
        {R"({"messages": [], "temperature": "hot"})", "/temperature"},
        {R"({"messages": [], "top_p": 2})", "/top_p"},
        {R"({"messages": [], "min_p": -0.1})", "/min_p"},
        {R"({"messages": [], "top_k": 1.5})", "/top_k"},
        {R"({"messages": [], "seed": 1.5})", "/seed"},
        {R"({"messages": [], "stop": 5})", "/stop"},
        {R"({"messages": [], "stop": ["a", 1]})", "/stop"},
        {R"({"messages": [], "n": 2})", "/n"},
        {R"({"messages": [], "logprobs": true})", "/logprobs"},
        {R"({"messages": [], "frequency_penalty": 0.5})", "/frequency_penalty"},
        {R"({"messages": [], "presence_penalty": 1})", "/presence_penalty"},
        {R"({"messages": [], "repeat_penalty": 1.1})", "/repeat_penalty"},
        {R"({"messages": [], "response_format": {"type": "json_object"}})", "/response_format"},
        {R"({"messages": [], "response_format": {"type": 1}})", "/response_format"},
        {R"({"messages": [], "response_format": {"type": null}})", "/response_format"},
    };
    for (const Case& c : cases) {
        CAPTURE(c.body);
        const auto [param, msg] = error_of(c.body);
        CAPTURE(param);
        CAPTURE(msg);
        CHECK(param.starts_with(c.expected_pointer));
        CHECK_FALSE(msg.empty());
    }
}

TEST_CASE("stop strings match across pieces and hold back only what may still match") {
    SUBCASE("a stop string split over three pieces") {
        am::ReplyStream s({"END"}, false, Json(), 1);
        CHECK(s.push("Hello E").content == "Hello ");
        CHECK(s.push("N").empty());
        CHECK_FALSE(s.stopped());
        CHECK(s.push("D and more").empty());
        CHECK(s.stopped());
        CHECK(s.push("ignored").empty());
        CHECK(s.finish().empty());
        CHECK(s.message().content == "Hello ");
    }
    SUBCASE("a held-back prefix that doesn't match is released") {
        am::ReplyStream s({"END", "xyz"}, false, Json(), 1);
        CHECK(s.push("ab E").content == "ab ");
        CHECK(s.push("Nx").content == "EN"); // "ENx" can no longer be "END"; "x" may start "xyz"
        CHECK(s.push("q").content == "xq");
        CHECK_FALSE(s.stopped());
    }
    SUBCASE("the stop string that starts first wins") {
        am::ReplyStream s({"b", "abc"}, false, Json(), 1);
        CHECK(s.push("xxabcx").content == "xx");
        CHECK(s.stopped());
    }
    SUBCASE("at the end, the held-back text is sent") {
        am::ReplyStream s({"END"}, false, Json(), 1);
        CHECK(s.push("ab EN").content == "ab ");
        CHECK(s.finish().content == "EN");
        CHECK(s.message().content == "ab EN");
    }
    SUBCASE("without stop strings nothing is held back") {
        am::ReplyStream s({}, false, Json(), 1);
        CHECK(s.push("E").content == "E");
        CHECK(s.push("ND").content == "ND");
    }
}

TEST_CASE("the reply stream sends reasoning, content and tool calls as they grow") {
    SUBCASE("reasoning, then content") {
        am::ReplyStream s({}, true, Json(), 1);
        CHECK(s.push("Think").reasoning == "Think");
        const am::MessageDelta d = s.push("ing\n</think>\n\nHi");
        CHECK(d.reasoning == "ing");
        CHECK(d.content == "Hi");
        CHECK(s.finish().empty());
        CHECK(s.message().reasoning == "Thinking");
        CHECK(s.message().content == "Hi");
    }
    SUBCASE("a forming tag is held back") {
        am::ReplyStream s({}, true, Json(), 1);
        CHECK(s.push("a\n</th").reasoning == "a");
        CHECK(s.push("ink>b").content == "b");
    }
    SUBCASE("a tool call: id and name once, then argument pieces") {
        am::ReplyStream s({}, false, Json::parse(tools), 1);
        CHECK(s.push("<tool_call>\n<function=get_weather>\n<parameter=city>\nPa").calls.size() == 1);
        CHECK(s.message().tool_calls.size() == 1);
        const std::string id = s.message().tool_calls[0].id;
        CHECK(id.starts_with("call_"));
        CHECK(id.size() == 29);
        const am::MessageDelta d = s.push("ris\n</parameter>\n</function>\n</tool_call>");
        REQUIRE(d.calls.size() == 1);
        CHECK(d.calls[0].index == 0);
        CHECK(d.calls[0].id.empty());
        CHECK(d.calls[0].name.empty());
        CHECK(d.calls[0].arguments == R"(ris"})");
        s.finish();
        REQUIRE(s.message().tool_calls.size() == 1);
        CHECK(s.message().tool_calls[0].id == id);
        CHECK(s.message().tool_calls[0].arguments_json == R"({"city":"Paris"})");
    }
}

TEST_CASE("responses, chunks and SSE events have the OpenAI shapes") {
    am::ParsedMessage m{.reasoning = "r",
                        .content = "c",
                        .tool_calls = {{.id = "call_1", .name = "f", .arguments_json = R"({"a":1})"}}};
    CHECK(am::chat_completion("chatcmpl-1", 5, "m", m, "tool_calls",
                              {.prompt_tokens = 3, .completion_tokens = 4, .cached_tokens = 2}) ==
          Json::parse(R"({"id": "chatcmpl-1", "object": "chat.completion", "created": 5, "model": "m",
              "choices": [{"index": 0, "message": {"role": "assistant", "content": "c", "reasoning_content": "r",
                  "tool_calls": [{"id": "call_1", "type": "function",
                                  "function": {"name": "f", "arguments": "{\"a\":1}"}}]},
                  "finish_reason": "tool_calls"}],
              "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7,
                        "prompt_tokens_details": {"cached_tokens": 2}}})"));

    am::MessageDelta d;
    d.content = "x";
    d.calls = {{.index = 0, .id = "call_1", .name = "f", .arguments = "{"},
               {.index = 1, .id = {}, .name = {}, .arguments = "}"}};
    CHECK(am::delta_json(d) == Json::parse(R"({"content": "x", "tool_calls": [
        {"index": 0, "id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{"}},
        {"index": 1, "function": {"arguments": "}"}}]})"));
    CHECK(am::delta_json({}) == Json::object());

    CHECK(am::chat_chunk("chatcmpl-1", 5, "m", Json::object(), "stop") ==
          Json::parse(R"({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 5, "model": "m",
              "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})"));
    CHECK(am::chat_chunk("i", 0, "m", Json::object(), nullptr)["choices"][0]["finish_reason"].is_null());

    CHECK(am::sse_event(Json{{"a", 1}}) == "data: {\"a\":1}\n\n");
    // A token can end inside a UTF-8 character; the event still is valid JSON.
    CHECK(am::sse_event(Json{{"a", "\xe2\x82"}}) == "data: {\"a\":\"\xef\xbf\xbd\"}\n\n");
    CHECK(am::error_json("bad", "invalid_request_error") ==
          Json::parse(R"({"error": {"message": "bad", "type": "invalid_request_error"}})"));
    CHECK(am::error_json("/n: bad", "invalid_request_error", "/n") ==
          Json::parse(R"({"error": {"message": "/n: bad", "type": "invalid_request_error", "param": "/n"}})"));
}

TEST_CASE("random ids are letters and digits") {
    std::mt19937_64 rng(7);
    const std::string id = am::random_id(rng, 24);
    CHECK(id.size() == 24);
    CHECK(id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") == std::string::npos);
    CHECK(am::random_id(rng, 24) != id);
}
