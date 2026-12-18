// The NemoChonk server in-process: text chat with reasoning/tools/effort validation and streaming, plus the vision
// path when an mmproj projector and the vision fixtures are configured.

#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/nemochonk_env.h"
#include "engine/engine.h"
#include "gpu/device.h"
#include "model/nemochonk/nemochonk_loader.h"
#include "model/vision_image.h"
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
namespace test = am::test;
using Json = nlohmann::ordered_json;
using namespace std::chrono_literals;

namespace {

Json chat_file(const char* dir, const char* name) {
    const std::filesystem::path p =
        std::filesystem::path(AUTOMOE_SOURCE_DIR) / "tools" / "fixtures" / dir / (std::string(name) + ".json");
    std::ifstream f(p);
    if (!f)
        FAIL("cannot read ", p.string());
    std::stringstream s;
    s << f.rdbuf();
    return Json::parse(s.str());
}

Json ask(const char* question, const char* effort = "low") {
    return {{"messages", {{{"role", "user"}, {"content", question}}}},
            {"reasoning_effort", effort},
            {"max_tokens", 64},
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

struct Streamed {
    int status = 0;
    std::vector<Json> events;
    bool done = false;
    std::string content;
    std::string reasoning;
};

Streamed stream(httplib::Client& cli, Json body) {
    body["stream"] = true;
    body["stream_options"] = {{"include_usage", true}};
    Streamed out;
    std::string buffer;
    const httplib::Result r = cli.Post(
        "/v1/chat/completions", httplib::Headers{}, body.dump(), "application/json", [&](const char* data, size_t n) {
            buffer.append(data, n);
            for (size_t end; (end = buffer.find("\n\n")) != std::string::npos; buffer.erase(0, end + 2)) {
                const std::string event = buffer.substr(0, end);
                if (event == "data: [DONE]") {
                    out.done = true;
                    continue;
                }
                out.events.push_back(Json::parse(event.substr(6)));
            }
            return true;
        });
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

struct ServerJoiner {
    am::Server* server = nullptr;
    std::thread* thread = nullptr;
    ~ServerJoiner() {
        if (server != nullptr)
            server->stop();
        if (thread != nullptr && thread->joinable())
            thread->join();
    }
};

} // namespace

TEST_CASE("the NemoChonk server answers chat, reasoning, tools and rejects unsupported effort") {
    const std::optional<std::string> path = test::nemochonk_model_path();
    if (!path) {
        test::skip("AUTOMOE_TEST_NEMOCHONK_DIR is not set");
        return;
    }
    const am::GgufModel model = must(am::GgufModel::open(std::vector<std::string>{*path}));
    const am::Tokenizer tok = must(am::Tokenizer::from_gguf(model));
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(model, tok));
    am::Engine engine = must(am::Engine::create(model, am::nemochonk_loader(),
                                                {.keep_free_vram_bytes = uint64_t(512) << 20,
                                                 .keep_free_ram_bytes = uint64_t(2048) << 20,
                                                 .max_seqs = 2,
                                                 .max_context = 2048,
                                                 .max_chunk = 512,
                                                 .autotune = false,
                                                 .probe_min_h2d_s = 0.0}));
    std::unique_ptr<am::Server> server =
        must(am::Server::bind(engine, tok, tmpl,
                              {.host = "127.0.0.1",
                               .port = 0,
                               .model_id = "nemo",
                               .sampling = am::sampling_defaults(engine.sampling_defaults())}));
    std::thread runner([&] { server->run(); });
    const ServerJoiner joiner{server.get(), &runner};
    httplib::Client cli("127.0.0.1", server->port());
    cli.set_read_timeout(600s);

    {
        const httplib::Result models = cli.Get("/v1/models");
        REQUIRE(models);
        const Json listed = Json::parse(models->body)["data"][0];
        CHECK(listed["id"] == "nemo");
        CHECK(listed["max_model_len"] == engine.memory_plan().max_context);
    }

    const Json france = ask("What is the capital of France? Answer in one short sentence.");
    const Reply plain = post(cli, france);
    REQUIRE(plain.status == 200);
    const Json& msg = plain.body["choices"][0]["message"];
    const std::string answer = msg.value("content", std::string());
    const std::string reasoning = msg.value("reasoning_content", std::string());
    std::printf("[nemochonk_server] non-streaming: content=\"%s\" reasoning=\"%s\"\n", answer.c_str(),
                reasoning.c_str());
    CHECK_FALSE(answer.empty());
    CHECK(plain.body["choices"][0]["finish_reason"].is_string());
    CHECK(plain.body["usage"]["completion_tokens"].get<int>() > 0);

    const Streamed streamed = stream(cli, france);
    CHECK(streamed.status == 200);
    CHECK(streamed.done);
    CHECK(streamed.content == answer);
    CHECK(streamed.reasoning == reasoning);
    CHECK_FALSE(streamed.events.empty());
    CHECK(streamed.events.back()["usage"] == plain.body["usage"]);

    // Unsupported reasoning_effort values are rejected before generation.
    for (const char* effort : {"none", "off", "medium"}) {
        Json bad = france;
        bad["reasoning_effort"] = effort;
        const Reply r = post(cli, bad);
        CHECK(r.status == 400);
        CHECK(r.body["error"]["message"].get<std::string>().find("reasoning_effort") != std::string::npos);
    }

    // Tool call round trip: the template advertises the tool and the Mistral parser returns the call.
    Json weather = chat_file("parser_chats", "tool_single");
    weather["temperature"] = 0;
    weather["max_tokens"] = 256;
    weather["reasoning_effort"] = "low";
    const Reply tool = post(cli, weather);
    REQUIRE(tool.status == 200);
    const Json& tool_msg = tool.body["choices"][0]["message"];
    std::printf("[nemochonk_server] tool reply: %s\n", tool_msg.dump().c_str());
    REQUIRE(tool_msg.contains("tool_calls"));
    REQUIRE(tool_msg["tool_calls"].size() == 1);
    CHECK(tool_msg["tool_calls"][0]["function"]["name"] == "get_weather");
    CHECK(Json::parse(tool_msg["tool_calls"][0]["function"]["arguments"].get<std::string>())["city"] == "Paris");

    // Two concurrent streams both finish.
    {
        const char* questions[2] = {"Name a primary color.", "What is 2 + 2?"};
        Streamed results[2];
        std::vector<std::thread> clients;
        for (int i = 0; i < 2; ++i)
            clients.emplace_back([&, i] {
                httplib::Client c("127.0.0.1", server->port());
                Json q = ask(questions[i], "low");
                q["max_tokens"] = 32;
                results[i] = stream(c, q);
            });
        for (std::thread& t : clients)
            t.join();
        for (const Streamed& r : results) {
            CHECK(r.status == 200);
            CHECK(r.done);
            const bool got_text = !r.content.empty() || !r.reasoning.empty();
            CHECK(got_text);
        }
    }
}

TEST_CASE("the NemoChonk server renders the vision prompt and answers an image request") {
    const std::optional<std::string> path = test::nemochonk_model_path();
    const std::optional<std::string> mmproj = test::nemochonk_mmproj_path();
    if (!path || !mmproj) {
        test::skip("AUTOMOE_TEST_NEMOCHONK_DIR with an mmproj-*.gguf is required");
        return;
    }
    const std::filesystem::path mmproj_path(*mmproj);
    const auto root = test::nemochonk_fixture("vision/" + mmproj_path.stem().string());
    if (!root) {
        test::skip("the NemoChonk vision fixtures are not present");
        return;
    }
    const std::filesystem::path dir = *root / "kinsey_mess_hall";
    std::ifstream mf(dir / "manifest.txt");
    if (!mf) {
        test::skip("the kinsey_mess_hall vision fixture is not present");
        return;
    }
    std::string line, image_path;
    while (std::getline(mf, line)) {
        if (line.starts_with("image "))
            image_path = line.substr(6);
    }
    REQUIRE_MESSAGE(std::filesystem::exists(image_path), "source image not found: ", image_path);

    const am::GgufModel model = must(am::GgufModel::open(std::vector<std::string>{*path, *mmproj}));
    const am::Tokenizer tok = must(am::Tokenizer::from_gguf(model));
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(model, tok));
    am::Engine engine = must(am::Engine::create(model, am::nemochonk_loader(),
                                                {.keep_free_vram_bytes = uint64_t(512) << 20,
                                                 .keep_free_ram_bytes = uint64_t(2048) << 20,
                                                 .max_seqs = 1,
                                                 .max_context = 4096,
                                                 .max_chunk = 512,
                                                 .autotune = false,
                                                 .probe_min_h2d_s = 0.0}));
    REQUIRE(engine.has_vision());
    std::unique_ptr<am::Server> server =
        must(am::Server::bind(engine, tok, tmpl,
                              {.host = "127.0.0.1",
                               .port = 0,
                               .model_id = "nemo-vision",
                               .sampling = am::sampling_defaults(engine.sampling_defaults())}));
    std::thread runner([&] { server->run(); });
    const ServerJoiner joiner{server.get(), &runner};
    httplib::Client cli("127.0.0.1", server->port());
    cli.set_read_timeout(900s);

    Json body = {
        {"messages",
         Json::array({{{"role", "user"},
                       {"content", Json::array({{{"type", "text"}, {"text", "Describe this image."}},
                                                {{"type", "image_url"}, {"image_url", {{"url", image_path}}}}})}}})},
        {"reasoning_effort", "low"},
        {"max_tokens", 32},
        {"temperature", 0}};
    const Reply r = post(cli, body);
    REQUIRE(r.status == 200);
    const Json& msg = r.body["choices"][0]["message"];
    CHECK_FALSE((msg.value("content", std::string()).empty() && msg.value("reasoning_content", std::string()).empty()));

    // The server tokenizes the row-break image expansion with only the nx*ny image cells spliced; the usage prompt
    // length matches build_image_prompt's expansion and no prefix cache is used for an image request.
    const am::ChatRequest req =
        must(am::parse_chat_request(body, am::sampling_defaults(engine.sampling_defaults()), 1));
    const std::vector<std::byte> bytes = [&] {
        std::ifstream f(image_path, std::ios::binary);
        REQUIRE(f);
        std::vector<std::byte> out;
        char buf[4096];
        while (f.read(buf, sizeof buf) || f.gcount() > 0)
            out.insert(out.end(), reinterpret_cast<std::byte*>(buf), reinterpret_cast<std::byte*>(buf) + f.gcount());
        return out;
    }();
    const auto decoded = must(am::vision::load(bytes));
    const auto pre = must(am::vision::preprocess(decoded, must(engine.vision_preprocess_config())));
    const am::vision::PromptSpec spec = must(engine.vision_prompt_spec());
    const am::ImagePrompt prompt =
        must(am::build_image_prompt(req, tmpl, tok, spec, std::vector<am::vision::Preprocessed>{pre}));
    CHECK(r.body["usage"]["prompt_tokens"] == int(prompt.tokens.size()));
    CHECK(r.body["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);

    // The NemoChonk expansion is [IMG] nx*ny times with [IMG_BREAK] after every row but the last and [IMG_END] at the
    // end; only the [IMG] cells carry tower embeddings, so the image cells are non-contiguous.
    const auto img_id = tok.id_of("[IMG]");
    const auto break_id = tok.id_of("[IMG_BREAK]");
    const auto end_id = tok.id_of("[IMG_END]");
    REQUIRE(img_id);
    REQUIRE(break_id);
    REQUIRE(end_id);
    REQUIRE(prompt.image_spans.size() == 1);
    const auto& span = prompt.image_spans[0];
    CHECK(span.cells.size() == size_t(pre.image_tokens()));
    CHECK(span.cells.size() == size_t(pre.grid.nx) * size_t(pre.grid.ny));
    for (int row = 0; row < pre.grid.ny; ++row) {
        for (int col = 0; col < pre.grid.nx; ++col) {
            const int32_t cell = span.cells[size_t(row * pre.grid.nx + col)];
            CHECK(prompt.tokens[size_t(cell)] == *img_id);
            const size_t after = size_t(cell) + size_t(pre.grid.nx - col);
            CHECK(prompt.tokens[after] == (row + 1 == pre.grid.ny ? *end_id : *break_id));
        }
    }
    for (size_t i = 1; i < span.cells.size(); ++i)
        CHECK(span.cells[i] > span.cells[i - 1]);
    if (pre.grid.ny > 1)
        CHECK(span.cells[size_t(pre.grid.nx)] == span.cells[0] + pre.grid.nx + 1);

    // Two images in one message: the second image's cells follow its own [IMG]/[IMG_BREAK]/[IMG_END] expansion, and
    // the engine splices both images' rows into the non-contiguous cells.
    const std::filesystem::path dir2 = *root / "tornado_count_2019";
    std::string image_path2;
    {
        std::ifstream mf2(dir2 / "manifest.txt");
        REQUIRE(mf2);
        for (std::string l; std::getline(mf2, l);)
            if (l.starts_with("image "))
                image_path2 = l.substr(6);
    }
    REQUIRE_MESSAGE(std::filesystem::exists(image_path2), "source image not found: ", image_path2);
    const std::vector<std::byte> bytes2 = [&] {
        std::ifstream f(image_path2, std::ios::binary);
        REQUIRE(f);
        std::vector<std::byte> out;
        char buf[4096];
        while (f.read(buf, sizeof buf) || f.gcount() > 0)
            out.insert(out.end(), reinterpret_cast<std::byte*>(buf), reinterpret_cast<std::byte*>(buf) + f.gcount());
        return out;
    }();
    const auto pre2 =
        must(am::vision::preprocess(must(am::vision::load(bytes2)), must(engine.vision_preprocess_config())));
    Json body2 = {
        {"messages",
         Json::array({{{"role", "user"},
                       {"content", Json::array({{{"type", "image_url"}, {"image_url", {{"url", image_path}}}},
                                                {{"type", "image_url"}, {"image_url", {{"url", image_path2}}}},
                                                {{"type", "text"}, {"text", "Compare these two images."}}})}}})},
        {"reasoning_effort", "low"},
        {"max_tokens", 16},
        {"temperature", 0}};
    const am::ChatRequest req2 =
        must(am::parse_chat_request(body2, am::sampling_defaults(engine.sampling_defaults()), 1));
    const am::ImagePrompt prompt2 =
        must(am::build_image_prompt(req2, tmpl, tok, spec, std::vector<am::vision::Preprocessed>{pre, pre2}));
    REQUIRE(prompt2.image_spans.size() == 2);
    CHECK(prompt2.image_spans[0].cells.size() == size_t(pre.image_tokens()));
    CHECK(prompt2.image_spans[1].cells.size() == size_t(pre2.image_tokens()));
    CHECK(prompt2.image_spans[1].cells.front() > prompt2.image_spans[0].cells.back());
    for (const am::ImagePromptSpan& s : prompt2.image_spans)
        for (int32_t cell : s.cells)
            CHECK(prompt2.tokens[size_t(cell)] == *img_id);
    const Reply two = post(cli, body2);
    CAPTURE(two.body.dump());
    REQUIRE(two.status == 200);
    CHECK(two.body["usage"]["prompt_tokens"] == int(prompt2.tokens.size()));
    CHECK(two.body["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);
    const Json& msg2 = two.body["choices"][0]["message"];
    CHECK_FALSE((msg2.value("content", std::string()).empty() &&
                 msg2.value("reasoning_content", std::string()).empty()));
}

TEST_CASE("the NemoChonk vision request runs on TP=2") {
    const auto devices = am::gpu::list_devices();
    if (!devices || devices.value().size() < 2) {
        test::skip("two GPUs are not available");
        return;
    }
    const std::optional<std::string> path = test::nemochonk_model_path();
    const std::optional<std::string> mmproj = test::nemochonk_mmproj_path();
    if (!path || !mmproj) {
        test::skip("AUTOMOE_TEST_NEMOCHONK_DIR with an mmproj-*.gguf is required");
        return;
    }
    const std::filesystem::path mmproj_path(*mmproj);
    const auto root = test::nemochonk_fixture("vision/" + mmproj_path.stem().string());
    if (!root) {
        test::skip("the NemoChonk vision fixtures are not present");
        return;
    }
    const std::filesystem::path dir = *root / "kinsey_mess_hall";
    std::string image_path;
    {
        std::ifstream mf(dir / "manifest.txt");
        if (!mf) {
            test::skip("the kinsey_mess_hall vision fixture is not present");
            return;
        }
        for (std::string line; std::getline(mf, line);)
            if (line.starts_with("image "))
                image_path = line.substr(6);
    }
    REQUIRE_MESSAGE(std::filesystem::exists(image_path), "source image not found: ", image_path);

    const am::GgufModel model = must(am::GgufModel::open(std::vector<std::string>{*path, *mmproj}));
    const am::Tokenizer tok = must(am::Tokenizer::from_gguf(model));
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(model, tok));
    am::Engine engine = must(am::Engine::create(model, am::nemochonk_loader(),
                                                {.devices = {0, 1},
                                                 .keep_free_vram_bytes = uint64_t(512) << 20,
                                                 .keep_free_ram_bytes = uint64_t(2048) << 20,
                                                 .max_seqs = 1,
                                                 .max_context = 4096,
                                                 .max_chunk = 512,
                                                 .autotune = false,
                                                 .probe_min_h2d_s = 0.0}));
    REQUIRE(engine.has_vision());
    std::unique_ptr<am::Server> server =
        must(am::Server::bind(engine, tok, tmpl,
                              {.host = "127.0.0.1",
                               .port = 0,
                               .model_id = "nemo-vision-tp2",
                               .sampling = am::sampling_defaults(engine.sampling_defaults())}));
    std::thread runner([&] { server->run(); });
    const ServerJoiner joiner{server.get(), &runner};
    httplib::Client cli("127.0.0.1", server->port());
    cli.set_read_timeout(900s);

    Json body = {
        {"messages",
         Json::array({{{"role", "user"},
                       {"content", Json::array({{{"type", "text"}, {"text", "Describe this image."}},
                                                {{"type", "image_url"}, {"image_url", {{"url", image_path}}}}})}}})},
        {"reasoning_effort", "low"},
        {"max_tokens", 32},
        {"temperature", 0}};
    const Reply r = post(cli, body);
    CAPTURE(r.body.dump());
    REQUIRE(r.status == 200);
    const Json& msg = r.body["choices"][0]["message"];
    CHECK_FALSE((msg.value("content", std::string()).empty() &&
                 msg.value("reasoning_content", std::string()).empty()));
    CHECK(r.body["usage"]["completion_tokens"].get<int>() > 0);

    const am::ChatRequest req =
        must(am::parse_chat_request(body, am::sampling_defaults(engine.sampling_defaults()), 1));
    const std::vector<std::byte> bytes = [&] {
        std::ifstream f(image_path, std::ios::binary);
        REQUIRE(f);
        std::vector<std::byte> out;
        char buf[4096];
        while (f.read(buf, sizeof buf) || f.gcount() > 0)
            out.insert(out.end(), reinterpret_cast<std::byte*>(buf), reinterpret_cast<std::byte*>(buf) + f.gcount());
        return out;
    }();
    const auto pre =
        must(am::vision::preprocess(must(am::vision::load(bytes)), must(engine.vision_preprocess_config())));
    const am::ImagePrompt prompt = must(am::build_image_prompt(req, tmpl, tok, must(engine.vision_prompt_spec()),
                                                               std::vector<am::vision::Preprocessed>{pre}));
    CHECK(r.body["usage"]["prompt_tokens"] == int(prompt.tokens.size()));
    CHECK(r.body["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);
}
