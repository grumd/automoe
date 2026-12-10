// The server in-process on UD-Q4_K_XL + engram, on a free port, through cpp-httplib's client.
#include "../gpu/gpu_test.h"
#include "../support/reference_model.h"
#include "engine/engine.h"
#include "gpu/device.h"
#include "server/api.h"
#include "server/server.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <httplib.h>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using am::test::must;
using Json = nlohmann::ordered_json;
using namespace std::chrono_literals;

namespace {

constexpr int kCap = 3; // the sequence cap, lowered so the admission test can fill it

Json chat_file(const char* name) {
    const std::filesystem::path p = std::filesystem::path(AUTOMOE_SOURCE_DIR) / "tools" / "fixtures" / "parser_chats" /
                                    (std::string(name) + ".json");
    std::ifstream f(p);
    if (!f)
        FAIL("cannot read ", p.string());
    std::stringstream s;
    s << f.rdbuf();
    return Json::parse(s.str());
}

Json ask(const char* question, bool thinking = false) {
    return {{"messages", {{{"role", "user"}, {"content", question}}}},
            {"chat_template_kwargs", {{"enable_thinking", thinking}}},
            {"temperature", 0}};
}

struct Reply {
    int status = 0;
    Json body;
};

Reply post(httplib::Client& cli, const Json& body) {
    const httplib::Result r = cli.Post("/v1/chat/completions", body.dump(), "application/json");
    REQUIRE(r);
    return {r->status, Json::parse(r->body)};
}

// A streamed reply: the JSON of each data event, and whether [DONE] came last. `stop_after` events, the client
// hangs up.
struct Streamed {
    int status = 0;
    std::vector<Json> events;
    bool done = false;
    std::string content;
    std::string reasoning;
};

Streamed stream(httplib::Client& cli, Json body, size_t stop_after = SIZE_MAX) {
    body["stream"] = true;
    Streamed out;
    std::string buffer;
    const httplib::Result r = cli.Post(
        "/v1/chat/completions", httplib::Headers{}, body.dump(), "application/json", [&](const char* data, size_t n) {
            buffer.append(data, n);
            for (size_t end; (end = buffer.find("\n\n")) != std::string::npos; buffer.erase(0, end + 2)) {
                const std::string event = buffer.substr(0, end);
                CHECK(event.starts_with("data: "));
                CHECK_FALSE(out.done);
                if (event == "data: [DONE]") {
                    out.done = true;
                    continue;
                }
                out.events.push_back(Json::parse(event.substr(6)));
            }
            return out.events.size() < stop_after;
        });
    if (stop_after != SIZE_MAX)
        return out; // the client hung up: r holds the cancellation error
    // Also runs on client threads, where REQUIRE can't throw.
    if (!r) {
        FAIL_CHECK("the streaming request failed: ", httplib::to_string(r.error()));
        return out;
    }
    out.status = r->status;
    CHECK(buffer.empty());
    for (const Json& e : out.events) {
        if (e["choices"].empty())
            continue;
        const Json& delta = e["choices"][0]["delta"];
        const auto text = [&](const char* key) {
            const auto it = delta.find(key);
            return it != delta.end() && it->is_string() ? it->get<std::string>() : std::string();
        };
        out.content += text("content");
        out.reasoning += text("reasoning_content");
    }
    return out;
}

Json finish_of(const Streamed& s) {
    for (const Json& e : s.events)
        if (!e["choices"].empty() && !e["choices"][0]["finish_reason"].is_null())
            return e["choices"][0]["finish_reason"];
    return nullptr;
}

} // namespace

TEST_CASE("the server on UD-Q4_K_XL answers the chat API") {
    const std::optional<std::vector<std::string>> paths = am::test::reference_paths();
    if (!paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const am::GgufModel model = must(am::GgufModel::open(*paths));
    const am::Tokenizer tok = must(am::Tokenizer::from_gguf(model));
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(model, tok));
    // Disable online auto-tuning so non-streaming and streaming greedy runs execute on the same backend.
    am::Engine engine = must(
        am::Engine::create(model, {.keep_free_ram_bytes = uint64_t(2048) << 20, .max_seqs = kCap, .autotune = false}));
    REQUIRE(engine.memory_plan().max_seqs == kCap);
    std::unique_ptr<am::Server> server = must(am::Server::bind(
        engine, tok, tmpl,
        {.host = "127.0.0.1", .port = 0, .model_id = "ref", .sampling = am::sampling_defaults(model)}));
    CHECK(server->http_threads() == kCap + 4);
    std::thread runner([&] { server->run(); });
    httplib::Client cli("127.0.0.1", server->port());
    cli.set_read_timeout(120s);
    const size_t vram_before = am::gpu::vram_free(0);

    {
        const httplib::Result health = cli.Get("/health");
        REQUIRE(health);
        CHECK(health->status == 200);
        CHECK(Json::parse(health->body) == Json{{"status", "ok"}});
        const httplib::Result models = cli.Get("/v1/models");
        REQUIRE(models);
        const Json listed = Json::parse(models->body)["data"][0];
        CHECK(listed["id"] == "ref");
        CHECK(listed["max_model_len"] == engine.memory_plan().max_context);
    }

    // Streaming and not give the same text at temperature 0, and the same usage.
    const Json france = ask("What is the capital of France? Answer in one short sentence.");
    const Reply plain = post(cli, france);
    REQUIRE(plain.status == 200);
    const Json& choice = plain.body["choices"][0];
    const std::string answer = choice["message"]["content"];
    std::printf("[server_e2e] non-streaming: \"%s\"\n", answer.c_str());
    CHECK(answer.find("Paris") != std::string::npos);
    CHECK(choice["finish_reason"] == "stop");
    CHECK(plain.body["model"] == "ref");
    const Json& usage = plain.body["usage"];
    const size_t prompt_tokens = tok.encode(must(tmpl.apply(france, true)), true).size();
    CHECK(usage["prompt_tokens"] == prompt_tokens);
    CHECK(usage["completion_tokens"].get<int>() > 0);
    CHECK(usage["total_tokens"] == usage["prompt_tokens"].get<int>() + usage["completion_tokens"].get<int>());
    CHECK(usage["prompt_tokens_details"]["cached_tokens"] == 0); // shorter than a KV page: nothing to reuse

    Json with_usage = france;
    with_usage["stream_options"] = {{"include_usage", true}};
    const Streamed streamed = stream(cli, with_usage);
    CHECK(streamed.status == 200);
    CHECK(streamed.done);
    REQUIRE(streamed.events.size() >= 3);
    CHECK(streamed.events.front()["choices"][0]["delta"] == Json{{"role", "assistant"}, {"content", nullptr}});
    CHECK(streamed.content == answer);
    CHECK(finish_of(streamed) == "stop");
    CHECK(streamed.events.back()["choices"].empty());
    CHECK(streamed.events.back()["usage"] == usage);
    CHECK(streamed.events.front()["id"] == streamed.events.back()["id"]);

    // The prefix cache: a prompt asked twice resumes from the first one's tip, its turn edge.
    {
        std::string text;
        for (int i = 0; i < 40; ++i)
            text += "Line " + std::to_string(i) + " of a long note about the prefix cache. ";
        const Json note = ask((text + "How many lines were there? Answer with a number.").c_str());
        const size_t n = tok.encode(must(tmpl.apply(note, true)), true).size();
        const Reply first = post(cli, note);
        const Reply second = post(cli, note);
        REQUIRE(first.status == 200);
        REQUIRE(second.status == 200);
        CHECK(first.body["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);
        // The first request's tip: its turn edge.
        CHECK(second.body["usage"]["prompt_tokens_details"]["cached_tokens"] == (n - 16) / 64 * 64);
        // Not the same content: the hit runs another step schedule, which can flip a near-tie.
        CHECK(second.body["usage"]["prompt_tokens"] == n);
        CHECK(second.body["usage"]["completion_tokens"].get<int>() > 0);
        CHECK(second.body["choices"][0]["message"]["role"] == "assistant");
        CHECK(second.body["choices"][0]["finish_reason"].is_string());
    }

    // A stop string ends the reply before it; max_tokens ends it with "length"; ignore_eos runs to max_tokens.
    Json stop = france;
    stop["stop"] = "Paris";
    const Reply stopped = post(cli, stop);
    CHECK(stopped.body["choices"][0]["message"]["content"] == answer.substr(0, answer.find("Paris")));
    CHECK(stopped.body["choices"][0]["finish_reason"] == "stop");
    Json stop_stream = stop;
    CHECK(stream(cli, stop_stream).content == answer.substr(0, answer.find("Paris")));

    Json short_reply = france;
    short_reply["max_tokens"] = 3;
    const Reply cut = post(cli, short_reply);
    CHECK(cut.body["choices"][0]["finish_reason"] == "length");
    CHECK(cut.body["usage"]["completion_tokens"] == 3);
    CHECK(answer.starts_with(cut.body["choices"][0]["message"]["content"].get<std::string>()));

    Json long_reply = france;
    long_reply["max_tokens"] = usage["completion_tokens"].get<int>() + 8;
    long_reply["ignore_eos"] = true;
    const Reply past_eos = post(cli, long_reply);
    CHECK(past_eos.body["choices"][0]["finish_reason"] == "length");
    CHECK(past_eos.body["usage"]["completion_tokens"] == long_reply["max_tokens"]);

    // A tool call through the template; reasoning in reasoning_content.
    Json weather = chat_file("tool_single");
    weather["temperature"] = 0;
    const Reply tool = post(cli, weather);
    const Json& tool_choice = tool.body["choices"][0];
    std::printf("[server_e2e] tool call: %s\n", tool_choice["message"].dump().c_str());
    CHECK(tool_choice["finish_reason"] == "tool_calls");
    REQUIRE(tool_choice["message"]["tool_calls"].size() == 1);
    const Json& call = tool_choice["message"]["tool_calls"][0];
    CHECK(call["type"] == "function");
    CHECK(call["id"].get<std::string>().starts_with("call_"));
    CHECK(call["function"]["name"] == "get_weather");
    CHECK(Json::parse(call["function"]["arguments"].get<std::string>())["city"] == "Paris");
    const Streamed tool_stream = stream(cli, weather);
    CHECK(finish_of(tool_stream) == "tool_calls");

    Json math = chat_file("reasoning_on");
    math["temperature"] = 0;
    const Reply reasoned = post(cli, math);
    const Json& message = reasoned.body["choices"][0]["message"];
    std::printf("[server_e2e] reasoning: %s\n", message.dump().c_str());
    CHECK_FALSE(message["reasoning_content"].get<std::string>().empty());
    CHECK(message["content"].get<std::string>().find("156") != std::string::npos);
    const Streamed reasoned_stream = stream(cli, math);
    CHECK(reasoned_stream.reasoning == message["reasoning_content"].get<std::string>());
    CHECK(reasoned_stream.content == message["content"].get<std::string>());

    // Three streams at once all finish.
    {
        const char* questions[kCap] = {"Name a primary color.", "What is 2 + 2?", "Name a planet."};
        Streamed results[kCap];
        std::vector<std::thread> clients;
        for (int i = 0; i < kCap; ++i)
            clients.emplace_back([&, i] {
                httplib::Client c("127.0.0.1", server->port());
                Json q = ask(questions[i]);
                q["max_tokens"] = 32;
                results[i] = stream(c, q);
            });
        for (std::thread& t : clients)
            t.join();
        for (const Streamed& r : results) {
            CHECK(r.done);
            CHECK_FALSE(finish_of(r).is_null());
            CHECK_FALSE(r.content.empty());
        }
    }

    // Clients that hang up mid-stream free their sequences: with the cap full of replies that would run for minutes,
    // a fourth request still gets a sequence.
    {
        std::vector<std::thread> clients;
        for (int i = 0; i < kCap; ++i)
            clients.emplace_back([&] {
                httplib::Client c("127.0.0.1", server->port());
                Json q = ask("Count from 1 to 100000, one number per line.");
                q["ignore_eos"] = true;
                q["max_tokens"] = 30000;
                stream(c, q, 4);
            });
        for (std::thread& t : clients)
            t.join();
        const auto start = std::chrono::steady_clock::now();
        Json q = france;
        q["max_tokens"] = 8;
        const Reply next = post(cli, q);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::printf("[server_e2e] request after %d hang-ups answered in %.2f s\n", kCap, s);
        CHECK(next.status == 200);
        CHECK(s < 30.0);
    }

    // 400s: bad JSON, a rejected field, a prompt longer than the context.
    {
        const httplib::Result bad = cli.Post("/v1/chat/completions", "{\"messages\": [", "application/json");
        REQUIRE(bad);
        CHECK(bad->status == 400);
        CHECK(Json::parse(bad->body)["error"]["type"] == "invalid_request_error");
        Json n2 = france;
        n2["n"] = 2;
        const Reply rejected = post(cli, n2);
        CHECK(rejected.status == 400);
        CHECK(rejected.body["error"]["param"] == "/n");
        CHECK(rejected.body["error"]["message"].get<std::string>().find("/n") != std::string::npos);
        std::string huge;
        for (int i = 0; i < engine.memory_plan().max_context + 100; ++i)
            huge += " hello";
        const Reply too_long = post(cli, ask(huge.c_str()));
        CHECK(too_long.status == 400);
        CHECK(too_long.body["error"]["message"].get<std::string>().find("context") != std::string::npos);

        // An image part without a projector is a 400 before the URL is read.
        Json no_vision = ask("What is in this image?");
        no_vision["messages"] = Json::array({{{"role", "user"},
                                              {"content", Json::array({{{"type", "text"}, {"text", "What is this?"}},
                                                                       {{"type", "image_url"},
                                                                        {"image_url", {{"url", "data:image/png;base64,AAAA"}}}}})}}});
        const Reply without_mmproj = post(cli, no_vision);
        CHECK(without_mmproj.status == 400);
        CHECK(without_mmproj.body["error"]["message"].get<std::string>().find("does not support image input") !=
              std::string::npos);

        // Malformed bodies that once threw past the validator: each is a 400 with an OpenAI error body.
        for (const char* body :
             {R"({"messages": [{"role": 5, "content": "x"}]})", R"({"messages": [{"role": null, "content": "x"}]})",
              R"({"messages": [{"role": "user", "content": "x"}], "response_format": {"type": 1}})",
              "{\"messages\": \"\xff\xfe"}) {
            CAPTURE(body);
            const httplib::Result r = cli.Post("/v1/chat/completions", body, "application/json");
            REQUIRE(r);
            CHECK(r->status == 400);
            CHECK(Json::parse(r->body)["error"]["type"] == "invalid_request_error");
        }
    }

    // A sampled request (the GGUF's defaults, top_k 20), then: serving allocated no VRAM.
    // Lazy HostTier cudaHostAlloc blocks during prefix-cache spills can cross one 2 MiB GPU MMU page-table slab.
    const size_t vram_before_sampled = am::gpu::vram_free(0);
    Json sampled = ask("Write one sentence about the sea.");
    sampled.erase("temperature");
    sampled["max_tokens"] = 24;
    CHECK(post(cli, sampled).status == 200);
    CHECK(am::gpu::vram_free(0) == vram_before_sampled);
    CHECK(am::gpu::vram_free(0) + (2ull << 20) >= vram_before);

    server->stop();
    runner.join();
}
