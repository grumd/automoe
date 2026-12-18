// The vision path end to end: an OpenAI chat request with an image goes through the template, the
// preprocessor, the tower and the engine's embedding splice. On the reference model + BF16 mmproj it checks the
// rendered prompt/tokens/positions against the llama.cpp fixtures for all three images, records the first-step
// logits against result_output as a diagnostic (image quality is the vision KLD's job), and checks the API error matrix, usage
// and coherent 64-token greedy answers.
#include "../gpu/gpu_test.h"
#include "../support/dump_reader.h"
#include "../support/reference_model.h"
#include "../support/test_env.h"
#include "engine/engine.h"
#include "gpu/device.h"
#include "model/qwen4/qwen4_loader.h"
#include "model/vision_image.h"
#include "server/api.h"
#include "server/server.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <doctest.h>
#include <filesystem>
#include <fstream>
#include <httplib.h>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using am::test::must;
using Json = nlohmann::ordered_json;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

namespace {

constexpr const char* kQuestion = "Describe this image in one sentence.";
std::string g_one_gpu_small_reply; // the 1-GPU kinsey_mess_hall answer, compared by the TP=2 smoke
// The clamped landscape photo, the chart and the small photo; the cases below index this order.
constexpr const char* kImages[] = {"san_juan_valley", "tornado_count_2019", "kinsey_mess_hall"};

std::string slurp(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE_MESSAGE(f, "cannot read ", path.string());
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

std::vector<std::byte> read_bytes(const fs::path& path) {
    const std::string s = slurp(path);
    std::vector<std::byte> out(s.size());
    std::memcpy(out.data(), s.data(), s.size());
    return out;
}

std::map<std::string, std::string> manifest_of(const fs::path& dir) {
    std::map<std::string, std::string> out;
    for (const std::string& line : [&] {
             std::vector<std::string> lines;
             std::istringstream in(slurp(dir / "manifest.txt"));
             for (std::string l; std::getline(in, l);)
                 lines.push_back(l);
             return lines;
         }()) {
        const size_t space = line.find(' ');
        if (space != std::string::npos)
            out[line.substr(0, space)] = line.substr(space + 1);
    }
    return out;
}

std::array<int, 2> parse_size(const std::string& text) {
    const size_t x = text.find('x');
    REQUIRE(x != std::string::npos);
    return {std::atoi(text.substr(0, x).c_str()), std::atoi(text.substr(x + 1).c_str())};
}

std::string base64_encode(const std::vector<std::byte>& bytes) {
    static constexpr char kChars[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((bytes.size() + 2) / 3 * 4);
    for (size_t i = 0; i < bytes.size(); i += 3) {
        const uint32_t a = std::to_integer<uint8_t>(bytes[i]);
        const uint32_t b = i + 1 < bytes.size() ? std::to_integer<uint8_t>(bytes[i + 1]) : 0;
        const uint32_t c = i + 2 < bytes.size() ? std::to_integer<uint8_t>(bytes[i + 2]) : 0;
        const uint32_t v = (a << 16) | (b << 8) | c;
        out += kChars[(v >> 18) & 63];
        out += kChars[(v >> 12) & 63];
        out += i + 1 < bytes.size() ? kChars[(v >> 6) & 63] : '=';
        out += i + 2 < bytes.size() ? kChars[v & 63] : '=';
    }
    return out;
}

// Qwen4 with thinking on puts most of a short answer in reasoning_content; either field counts as the reply text.
std::string answer_text(const Json& message) {
    std::string out;
    if (message.contains("reasoning_content") && message["reasoning_content"].is_string())
        out += message["reasoning_content"].get<std::string>();
    if (message.contains("content") && message["content"].is_string())
        out += message["content"].get<std::string>();
    return out;
}

Json image_body(const std::string& url, const std::string& text) {
    return {{"messages", Json::array({{{"role", "user"},
                                       {"content", Json::array({{{"type", "image_url"}, {"image_url", {{"url", url}}}},
                                                                {{"type", "text"}, {"text", text}}})}}})},
            {"chat_template_kwargs", {{"enable_thinking", true}}},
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
    std::string content;
    std::string reasoning;
    bool done = false;
    double first_token_ms = 0.0;
    Json usage;
};

Streamed stream(httplib::Client& cli, Json body) {
    body["stream"] = true;
    body["stream_options"] = {{"include_usage", true}};
    Streamed out;
    const auto start = std::chrono::steady_clock::now();
    std::string buffer;
    bool first = true;
    const httplib::Result r = cli.Post(
        "/v1/chat/completions", httplib::Headers{}, body.dump(), "application/json", [&](const char* data, size_t n) {
            buffer.append(data, n);
            for (size_t end; (end = buffer.find("\n\n")) != std::string::npos; buffer.erase(0, end + 2)) {
                const std::string event = buffer.substr(0, end);
                if (event == "data: [DONE]") {
                    out.done = true;
                    continue;
                }
                const Json e = Json::parse(event.substr(6));
                if (!e["choices"].empty()) {
                    const Json& delta = e["choices"][0]["delta"];
                    const auto text = [&](const char* key) {
                        const auto it = delta.find(key);
                        return it != delta.end() && it->is_string() ? it->get<std::string>() : std::string();
                    };
                    const std::string content = text("content");
                    const std::string reasoning = text("reasoning_content");
                    if (first && (!content.empty() || !reasoning.empty())) {
                        out.first_token_ms =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                        first = false;
                    }
                    out.content += content;
                    out.reasoning += reasoning;
                } else if (e.contains("usage")) {
                    out.usage = e["usage"];
                }
            }
            return true;
        });
    if (!r) {
        FAIL_CHECK("the streaming request failed: ", httplib::to_string(r.error()));
        return out;
    }
    out.status = r->status;
    CHECK(out.content.find("\xef\xbf\xbd") == std::string::npos);
    return out;
}

// Stops the server and joins its engine thread even when a REQUIRE aborts the test case.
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

struct Metrics {
    double rel_rms = 0.0;
    double max_abs = 0.0;
    int argmax = -1;
    int want_argmax = -1;
    int top5_overlap = 0;
};

std::array<int, 5> top5(const std::vector<float>& v) {
    std::array<int, 5> out{};
    for (int k = 0; k < 5; ++k) {
        int best = -1;
        for (int i = 0; i < int(v.size()); ++i) {
            bool seen = false;
            for (int j = 0; j < k; ++j)
                seen = seen || out[size_t(j)] == i;
            if (!seen && (best < 0 || v[size_t(i)] > v[size_t(best)]))
                best = i;
        }
        out[size_t(k)] = best;
    }
    return out;
}

Metrics compare(const std::vector<float>& got, const std::vector<float>& want) {
    REQUIRE(got.size() == want.size());
    double sum_d2 = 0.0;
    double sum_r2 = 0.0;
    double max_abs = 0.0;
    int argmax = 0;
    int want_argmax = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = double(got[i]) - double(want[i]);
        sum_d2 += d * d;
        sum_r2 += double(want[i]) * double(want[i]);
        max_abs = std::max(max_abs, std::abs(d));
        if (got[i] > got[size_t(argmax)])
            argmax = int(i);
        if (want[i] > want[size_t(want_argmax)])
            want_argmax = int(i);
    }
    const auto got5 = top5(got);
    const auto want5 = top5(want);
    int overlap = 0;
    for (const int id : got5)
        for (const int want_id : want5)
            overlap += id == want_id;
    return {sum_r2 > 0.0 ? std::sqrt(sum_d2 / sum_r2) : std::sqrt(sum_d2), max_abs, argmax, want_argmax, overlap};
}

std::vector<float> read_logits(const fs::path& path, size_t n_vocab) {
    std::ifstream f(path, std::ios::binary);
    REQUIRE_MESSAGE(f, "no logit dump at ", path.string());
    std::vector<float> out(n_vocab);
    f.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size() * sizeof(float)));
    REQUIRE_MESSAGE(f, "short logit dump at ", path.string());
    return out;
}

} // namespace

TEST_CASE("the vision API renders the oracle prompt and matches llama.cpp's first-step logits") {
    const std::optional<std::vector<std::string>> base_paths = am::test::reference_paths();
    if (!base_paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const auto root = am::test::data_dir("vision/mmproj-BF16");
    if (!root) {
        am::test::skip("the vision fixtures are not present");
        return;
    }
    const fs::path model_dir(std::getenv("AUTOMOE_TEST_MODEL_DIR"));
    const std::string mmproj = (model_dir / "mmproj-BF16.gguf").string();
    REQUIRE_MESSAGE(fs::exists(mmproj), "BF16 mmproj not found: ", mmproj);
    std::vector<std::string> paths = *base_paths;
    paths.push_back(mmproj);
    const am::GgufModel model = must(am::GgufModel::open(paths));
    const am::Tokenizer tok = must(am::Tokenizer::from_gguf(model));
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(model, tok));
    const fs::path logit_path = fs::temp_directory_path() / "automoe_vision_0069_logits.bin";
    am::Engine engine = must(am::Engine::create(model, am::qwen4_loader(), {.keep_free_ram_bytes = uint64_t(2048) << 20,
                                                        .max_seqs = 2,
                                                        .logit_dump = logit_path.string(),
                                                        .autotune = false}));
    REQUIRE(engine.has_vision());
    std::unique_ptr<am::Server> server = must(am::Server::bind(
        engine, tok, tmpl,
        {.host = "127.0.0.1", .port = 0, .model_id = "ref-vision", .sampling = am::sampling_defaults(engine.sampling_defaults())}));
    std::thread runner([&] { server->run(); });
    const ServerJoiner joiner{server.get(), &runner};
    httplib::Client cli("127.0.0.1", server->port());
    cli.set_read_timeout(600s);
    const int context = engine.memory_plan().max_context;

    {
        const httplib::Result models = cli.Get("/v1/models");
        REQUIRE(models);
        const Json listed = Json::parse(models->body)["data"][0];
        CHECK(listed["id"] == "ref-vision");
        CHECK(listed["max_model_len"] == context);
    }

    // The declared image-token counts from the fixture manifests.
    struct Case {
        const char* stem;
        int tokens;
        am::vision::Preprocessed image;
        Json body;
        fs::path url_path;
    };
    std::vector<Case> cases;
    for (const char* stem : kImages) {
        const fs::path dir = *root / stem;
        REQUIRE_MESSAGE(fs::is_directory(dir), "fixture not found: ", dir.string());
        const auto manifest = manifest_of(dir);
        const fs::path source = manifest.at("image");
        REQUIRE_MESSAGE(fs::exists(source), "source image not found: ", source.string());
        am::vision::Image decoded = must(am::vision::load(read_bytes(source)));
        am::vision::Preprocessed prepared =
            must(am::vision::preprocess(decoded, must(engine.vision_preprocess_config())));
        const auto grid = parse_size(manifest.at("grid"));
        const auto target = parse_size(manifest.at("target_size"));
        CHECK(prepared.grid.nx == grid[0]);
        CHECK(prepared.grid.ny == grid[1]);
        CHECK(prepared.width == target[0]);
        CHECK(prepared.height == target[1]);
        REQUIRE(prepared.image_tokens() == std::stoi(manifest.at("image_tokens")));

        // The oracle prompt, tokens and positions, built through the same API path the server uses.
        Json oracle_body = image_body("/tmp/not-read.png", kQuestion);
        const am::ChatRequest request = must(am::parse_chat_request(oracle_body, am::sampling_defaults(engine.sampling_defaults()), 1));
        const am::ImagePrompt prompt = must(am::build_image_prompt(
            request, tmpl, tok, must(engine.vision_prompt_spec()), std::vector<am::vision::Preprocessed>{prepared}));
        CHECK(prompt.text == slurp(dir / "prompt.txt"));
        std::vector<int32_t> text_tokens;
        for (int32_t id : prompt.tokens)
            if (id != *tok.id_of("<|image_pad|>"))
                text_tokens.push_back(id);
        std::vector<int32_t> want_tokens;
        {
            std::istringstream in(slurp(dir / "tokens.txt"));
            for (int32_t id; in >> id;)
                want_tokens.push_back(id);
        }
        CHECK(text_tokens == want_tokens);
        struct WantRow {
            bool image = false;
            int32_t token = 0;
            int32_t t = 0;
            int32_t x = 0;
            int32_t y = 0;
            int32_t z = 0;
        };
        std::vector<WantRow> want_positions;
        {
            std::istringstream in(slurp(dir / "positions.txt"));
            std::string line;
            while (std::getline(in, line)) {
                if (line.empty() || line[0] == '#')
                    continue;
                std::istringstream row(line);
                std::string kind;
                WantRow r;
                row >> kind >> r.token >> r.t >> r.x >> r.y >> r.z;
                r.image = kind == "image";
                want_positions.push_back(r);
            }
        }
        REQUIRE(prompt.positions.size() == want_positions.size());
        size_t image_rows = 0;
        size_t text_at = 0;
        for (size_t i = 0; i < prompt.positions.size(); ++i) {
            const auto& got = prompt.positions[i];
            const WantRow& want = want_positions[i];
            if (want.image) {
                ++image_rows;
                CHECK(got[0] == want.t);
                CHECK(got[1] == want.y); // the engine tuple is (t, y, x, z); the fixture prints (t, x, y, z)
                CHECK(got[2] == want.x);
                CHECK(got[3] == want.z);
            } else {
                REQUIRE(text_at < text_tokens.size());
                CHECK(want.token == text_tokens[text_at++]);
                // Text: t is the sequence position; llama.cpp expands a token to [p, p, p, 0] and this model's z
                // section has zero width, so x and y equal t and z is 0.
                CHECK(got[0] == want.t);
                CHECK(got[1] == want.t);
                CHECK(got[2] == want.t);
                CHECK(got[3] == 0);
            }
        }
        CHECK(text_at == text_tokens.size());
        CHECK(image_rows == size_t(prepared.image_tokens()));
        CHECK(prompt.next_pos == want_positions.back().t + 1);

        const std::vector<std::byte> bytes = read_bytes(source);
        const std::string mime = source.extension() == ".png" ? "image/png" : "image/jpeg";
        cases.push_back({.stem = stem,
                         .tokens = prepared.image_tokens(),
                         .image = std::move(prepared),
                         .body = image_body("data:" + mime + ";base64," + base64_encode(bytes), kQuestion),
                         .url_path = source});
    }

    // First-step logits for all three images against the fixture result_output rows. This is a recorded diagnostic,
    // not a parity gate: the absolute number is dominated by the text engine's own divergence from llama.cpp
    // (bypassing the tower with the fixture image_embd still gives ~3.0e-1; a text-only current-snapshot prompt gives
    // ~1.5e-1). Image quality is gated by the vision KLD. Argmax equality stays a structural check.
    double worst_rel = 0.0;
    std::string worst_stem;
    for (const Case& c : cases) {
        CAPTURE(c.stem);
        fs::remove(logit_path);
        Json body = c.body;
        body["max_tokens"] = 1;
        const Reply reply = post(cli, body);
        INFO("reply: ", reply.body.dump());
        REQUIRE(reply.status == 200);
        const am::test::DumpReader dump = must(am::test::DumpReader::open(*root / c.stem));
        const std::vector<float> want = dump.read_f32("result_output");
        const std::vector<float> got = read_logits(logit_path, want.size());
        const Metrics m = compare(got, want);
        std::printf(
            "[vision_e2e] %s: %d image tokens, rel-rms %.3e, max-abs %.3e, argmax %d (llama.cpp %d), top-5 %d/5\n",
            c.stem, c.tokens, m.rel_rms, m.max_abs, m.argmax, m.want_argmax, m.top5_overlap);
        if (m.rel_rms > worst_rel) {
            worst_rel = m.rel_rms;
            worst_stem = c.stem;
        }
        CHECK(m.argmax == m.want_argmax);
        // Measured 4/5, 3/5 (tornado_count_2019), 4/5. The reference's top token has p > 0.999 on every image; its
        // ranks 4-8 on the chart lie within 0.75 logits, below the ~4-logit first-step divergence above, so the tail
        // order is noise. The vision KLD is the quality gate.
        CHECK(m.top5_overlap >= 3);
    }
    std::printf("[vision_e2e] worst first-step logits: %s rel-rms %.3e (diagnostic; the vision KLD is the quality gate)\n",
                worst_stem.c_str(), worst_rel);

    // A local absolute path, file://, two images in one message, and a data-URL PNG.
    {
        const Json local = image_body(cases[2].url_path.string(), "What is in this image? Answer in one sentence.");
        const Reply r = post(cli, local);
        REQUIRE(r.status == 200);
        g_one_gpu_small_reply = answer_text(r.body["choices"][0]["message"]);
        CHECK_FALSE(g_one_gpu_small_reply.empty());

        const Json file_url =
            image_body("file://" + cases[1].url_path.string(), "What is in this image? Answer in one sentence.");
        CHECK(post(cli, file_url).status == 200);

        Json two = image_body(cases[1].url_path.string(), "Are these two images different? Answer yes or no.");
        two["messages"][0]["content"].insert(
            two["messages"][0]["content"].begin() + 1,
            Json{{"type", "image_url"}, {"image_url", {{"url", cases[2].url_path.string()}}}});
        two["max_tokens"] = 16;
        const Reply both = post(cli, two);
        REQUIRE(both.status == 200);
        CHECK_FALSE(answer_text(both.body["choices"][0]["message"]).empty());

        // An image in a later user turn (after an assistant reply).
        Json later = {
            {"messages", Json::array({{{"role", "user"}, {"content", "Hello"}},
                                      {{"role", "assistant"}, {"content", "Hello! How can I help?"}},
                                      {{"role", "user"},
                                       {"content", Json::array({{{"type", "image_url"},
                                                                 {"image_url", {{"url", cases[2].url_path.string()}}}},
                                                                {{"type", "text"}, {"text", "What do you see?"}}})}}})},
            {"max_tokens", 32},
            {"temperature", 0}};
        const Reply turn = post(cli, later);
        REQUIRE(turn.status == 200);
        CHECK_FALSE(answer_text(turn.body["choices"][0]["message"]).empty());
    }

    // Streaming and non-streaming agree at temperature 0; 64 tokens decode past many pool blocks after an image.
    {
        Json q = image_body(cases[2].url_path.string(), "Name the main color in this image. Answer in one word.");
        q["max_tokens"] = 24;
        const Reply plain = post(cli, q);
        REQUIRE(plain.status == 200);
        const std::string answer = answer_text(plain.body["choices"][0]["message"]);
        const Streamed s = stream(cli, q);
        CHECK(s.status == 200);
        CHECK(s.done);
        CHECK(s.reasoning + s.content == answer);
        CHECK(s.first_token_ms > 0.0);
        std::printf("[vision_e2e] streaming first token %.0f ms, %zu chars\n", s.first_token_ms, answer.size());

        Json long_q = image_body(cases[2].url_path.string(), "Describe the image.");
        long_q["max_tokens"] = 80;
        long_q["ignore_eos"] = true;
        const Reply long_reply = post(cli, long_q);
        REQUIRE(long_reply.status == 200);
        CHECK(long_reply.body["usage"]["completion_tokens"] == 80);
        CHECK(long_reply.body["choices"][0]["finish_reason"] == "length");
    }

    // Usage counts N + 2 per image, and an image request never reports cached tokens.
    {
        Json q = image_body(cases[2].url_path.string(), kQuestion);
        q["max_tokens"] = 8;
        const Reply r = post(cli, q);
        REQUIRE(r.status == 200);
        const am::ChatRequest request = must(am::parse_chat_request(q, am::sampling_defaults(engine.sampling_defaults()), 1));
        const am::ImagePrompt expected = must(am::build_image_prompt(
            request, tmpl, tok, must(engine.vision_prompt_spec()), std::vector<am::vision::Preprocessed>{cases[2].image}));
        CHECK(r.body["usage"]["prompt_tokens"] == int(expected.tokens.size()));
        CHECK(r.body["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);
        // A second identical image request must not reuse the prefix cache either.
        const Reply again = post(cli, q);
        CHECK(again.body["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);
        CHECK(again.body["usage"]["prompt_tokens"] == int(expected.tokens.size()));
    }

    // Error matrix: all 400s before submit.
    {
        Json bad = image_body("data:image/png;base64,@@@@", "What is this?");
        Reply r = post(cli, bad);
        CHECK(r.status == 400);
        CHECK(r.body["error"]["message"].get<std::string>().find("base64") != std::string::npos);

        r = post(cli, image_body("/nonexistent/missing.png", "What is this?"));
        CHECK(r.status == 400);
        CHECK(r.body["error"]["message"].get<std::string>().find("cannot open") != std::string::npos);

        r = post(cli, image_body("data:image/png;base64," +
                                     base64_encode(std::vector<std::byte>{
                                         std::byte{'n'}, std::byte{'o'}, std::byte{'t'}, std::byte{' '}, std::byte{'i'},
                                         std::byte{'m'}, std::byte{'g'}}),
                                 "What is this?"));
        CHECK(r.status == 400);
        CHECK(r.body["error"]["message"].get<std::string>().find("decode") != std::string::npos);

        r = post(cli, image_body("http://127.0.0.1/image.png", "What is this?"));
        CHECK(r.status == 400);
        CHECK(r.body["error"]["message"].get<std::string>().find("http(s)") != std::string::npos);

        const Json marker_clash = {
            {"messages",
             Json::array({{{"role", "user"},
                           {"content", Json::array({{{"type", "text"}, {"text", "a literal <__media__> in the text"}},
                                                    {{"type", "image_url"},
                                                     {"image_url", {{"url", cases[1].url_path.string()}}}}})}}})},
            {"temperature", 0}};
        r = post(cli, marker_clash);
        CHECK(r.status == 400);
        CHECK(r.body["error"]["message"].get<std::string>().find("image markers") != std::string::npos);

        // A prompt over the context (one small image plus enough text) is a 400 after tokenization.
        std::string huge;
        huge.reserve(size_t(context + 100) * 6);
        for (int i = 0; i < context + 100; ++i)
            huge += " hello";
        Json too_long = image_body(cases[2].url_path.string(), huge);
        r = post(cli, too_long);
        CHECK(r.status == 400);
        CHECK(r.body["error"]["message"].get<std::string>().find("context") != std::string::npos);
    }

    // Two questions per image, 64 greedy tokens: coherent answers, printed for inspection.
    for (const char* stem : kImages) {
        const auto it = std::find_if(cases.begin(), cases.end(), [&](const Case& c) { return stem == c.stem; });
        REQUIRE(it != cases.end());
        for (const char* question :
             {"Describe this image in one sentence.", "What is the main subject of this image?"}) {
            Json q = image_body(it->url_path.string(), question);
            q["max_tokens"] = 64;
            const Reply r = post(cli, q);
            REQUIRE(r.status == 200);
            const std::string content = answer_text(r.body["choices"][0]["message"]);
            std::printf("[vision_e2e] %s | %s\n  -> %s\n", stem, question, content.c_str());
            CHECK_FALSE(content.empty());
            CHECK(content.find("\xef\xbf\xbd") == std::string::npos);
        }
    }

    // Text-only requests on the same engine still work and do not report cached tokens here.
    {
        Json text = {{"messages", {{{"role", "user"}, {"content", kQuestion}}}}, {"temperature", 0}, {"max_tokens", 8}};
        const Reply r = post(cli, text);
        REQUIRE(r.status == 200);
        CHECK(r.body["usage"]["prompt_tokens"] > 0);
        CHECK(r.body["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);
    }

    server->stop();
    runner.join();
}

TEST_CASE("the vision API answers one image on TP=2") {
    const auto devices = am::gpu::list_devices();
    if (!devices || devices.value().size() < 2) {
        am::test::skip("two GPUs are not available");
        return;
    }
    const std::optional<std::vector<std::string>> base_paths = am::test::reference_paths();
    if (!base_paths) {
        am::test::skip("AUTOMOE_TEST_MODEL_DIR is not set");
        return;
    }
    const auto root = am::test::data_dir("vision/mmproj-BF16");
    if (!root) {
        am::test::skip("the vision fixtures are not present");
        return;
    }
    const fs::path model_dir(std::getenv("AUTOMOE_TEST_MODEL_DIR"));
    const std::string mmproj = (model_dir / "mmproj-BF16.gguf").string();
    std::vector<std::string> paths = *base_paths;
    paths.push_back(mmproj);
    const am::GgufModel model = must(am::GgufModel::open(paths));
    const am::Tokenizer tok = must(am::Tokenizer::from_gguf(model));
    const am::ChatTemplate tmpl = must(am::ChatTemplate::from_gguf(model, tok));
    const fs::path dir = *root / "kinsey_mess_hall";
    const fs::path source = manifest_of(dir).at("image");
    REQUIRE_MESSAGE(fs::exists(source), "source image not found: ", source.string());
    const Json body = image_body(source.string(), "What is in this image? Answer in one sentence.");

    am::Engine engine = must(am::Engine::create(
        model, am::qwen4_loader(), {.devices = {0, 1}, .keep_free_ram_bytes = uint64_t(2048) << 20, .max_seqs = 1, .autotune = false}));
    REQUIRE(engine.has_vision());
    std::unique_ptr<am::Server> server = must(am::Server::bind(
        engine, tok, tmpl,
        {.host = "127.0.0.1", .port = 0, .model_id = "ref-vision-tp2", .sampling = am::sampling_defaults(engine.sampling_defaults())}));
    std::thread runner([&] { server->run(); });
    const ServerJoiner joiner{server.get(), &runner};
    httplib::Client cli("127.0.0.1", server->port());
    cli.set_read_timeout(600s);

    const Reply reply = post(cli, body);
    REQUIRE(reply.status == 200);
    const std::string tp2_answer = answer_text(reply.body["choices"][0]["message"]);
    CHECK_FALSE(tp2_answer.empty());
    CHECK(reply.body["usage"]["completion_tokens"].get<int>() > 0);
    // Same greedy image request as the 1-GPU test above: the two schedules should agree on the answer text.
    if (!g_one_gpu_small_reply.empty()) {
        const size_t common = size_t(std::mismatch(tp2_answer.begin(), tp2_answer.end(), g_one_gpu_small_reply.begin(),
                                                   g_one_gpu_small_reply.end())
                                         .first -
                                     tp2_answer.begin());
        std::printf("[vision_e2e] TP=2 answer common prefix %zu chars (1-GPU %zu, TP=2 %zu)\n", common,
                    g_one_gpu_small_reply.size(), tp2_answer.size());
        // The two reduction orders drift after a while; the opening must still be the same answer.
        CHECK(common >= 64);
    }
    CHECK(reply.body["usage"]["prompt_tokens_details"]["cached_tokens"] == 0);

    const am::ChatRequest request = must(am::parse_chat_request(body, am::sampling_defaults(engine.sampling_defaults()), 1));
    const am::vision::Image decoded = must(am::vision::load(read_bytes(source)));
    const am::vision::Preprocessed prepared =
        must(am::vision::preprocess(decoded, must(engine.vision_preprocess_config())));
    const am::ImagePrompt expected = must(am::build_image_prompt(
        request, tmpl, tok, must(engine.vision_prompt_spec()), std::vector<am::vision::Preprocessed>{prepared}));
    CHECK(reply.body["usage"]["prompt_tokens"] == int(expected.tokens.size()));

    server->stop();
    runner.join();
}
