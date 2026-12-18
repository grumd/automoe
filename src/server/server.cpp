#include "server/server.h"

#include "base/log.h"
#include "server/api.h"
#include "text/output_parser.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <ctime>
#include <format>
#include <fstream>
#include <httplib.h>
#include <iterator>
#include <mutex>
#include <optional>
#include <random>
#include <string_view>
#include <thread>

namespace am {

namespace {

using Json = nlohmann::ordered_json;
using namespace std::chrono_literals;

// Requests waiting for a sequence of the cap, /v1/models and /health get these threads beyond one per sequence.
constexpr int kExtraHttpThreads = 4;

// Messages can quote the request's raw bytes (a JSON parse error does), so invalid UTF-8 is replaced, not thrown on.
void send_error(httplib::Response& res, int status, std::string_view message, std::string_view param = {}) {
    res.status = status;
    res.set_content(error_json(message, status == 400 ? "invalid_request_error" : "server_error", param)
                        .dump(-1, ' ', false, Json::error_handler_t::replace),
                    "application/json");
}

int base64_value(char c) {
    if (c >= 'A' && c <= 'Z')
        return c - 'A';
    if (c >= 'a' && c <= 'z')
        return c - 'a' + 26;
    if (c >= '0' && c <= '9')
        return c - '0' + 52;
    if (c == '+')
        return 62;
    if (c == '/')
        return 63;
    return -1;
}

// Strict base64 for data: URLs. Padding is optional, but stray '=', whitespace or any other character is an error,
// so a truncated or mangled data URL fails before an image decoder sees it.
Result<std::vector<std::byte>> base64_decode(std::string_view text) {
    size_t end = text.size();
    size_t padding = 0;
    while (end > 0 && text[end - 1] == '=' && padding < 3) {
        --end;
        ++padding;
    }
    for (size_t i = 0; i < end; ++i)
        if (text[i] == '=')
            return make_error("invalid base64 image data: '=' before the end");
    if (padding > 2 || (padding > 0 && (end + padding) % 4 != 0))
        return make_error("invalid base64 image data: bad padding");
    if (end % 4 == 1)
        return make_error("invalid base64 image data: truncated input");
    std::vector<std::byte> out;
    out.reserve(end / 4 * 3 + 2);
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < end; ++i) {
        const int v = base64_value(text[i]);
        if (v < 0)
            return make_error("invalid base64 image data: character '{}' at offset {}", text[i], i);
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(std::byte((acc >> bits) & 0xff));
        }
    }
    if (bits > 0 && (acc & ((1u << bits) - 1)) != 0)
        return make_error("invalid base64 image data: non-zero padding bits");
    return out;
}

// v1 image sources: data:image/<fmt>;base64,..., an absolute local path, or file:// with an absolute path.
// HTTP(S) needs an SSRF/allowlist policy and is rejected with a clear error.
Result<std::vector<std::byte>> read_image_url(std::string_view url) {
    if (url.starts_with("http://") || url.starts_with("https://"))
        return make_error("http(s) image URLs are not supported; use a data: URL, an absolute path or file://");
    if (url.starts_with("data:")) {
        const size_t comma = url.find(',');
        if (comma == std::string_view::npos)
            return make_error("invalid data: image URL: no ',' before the base64 payload");
        const std::string_view header = url.substr(5, comma - 5);
        if (!header.starts_with("image/") || !header.ends_with(";base64"))
            return make_error("invalid data: image URL: expected data:image/<fmt>;base64, got 'data:{}'", header);
        return base64_decode(url.substr(comma + 1));
    }
    std::string path;
    if (url.starts_with("file://")) {
        path = std::string(url.substr(7));
        if (path.empty() || path.front() != '/')
            return make_error("invalid file:// image URL: expected file:///<absolute path>");
    } else if (!url.empty() && url.front() == '/') {
        path = std::string(url);
    } else {
        return make_error("unsupported image URL '{}': use a data: URL, an absolute path or file://", url);
    }
    std::ifstream file(path, std::ios::binary);
    if (!file)
        return make_error("cannot open image file '{}'", path);
    const std::string data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (file.bad())
        return make_error("cannot read image file '{}'", path);
    std::vector<std::byte> bytes(data.size());
    std::memcpy(bytes.data(), data.data(), data.size());
    return bytes;
}

Result<vision::Preprocessed> preprocess_image(std::string_view url, const vision::PreprocessConfig& config) {
    AM_TRY(const std::vector<std::byte> bytes, read_image_url(url));
    AM_TRY(const vision::Image image, vision::load(bytes));
    return vision::preprocess(image, config);
}

// One reply as it streams from the engine: the token channel, detokenization and the reply parser. HTTP thread.
struct Reply {
    std::shared_ptr<Channel> channel;
    const Tokenizer& tokenizer;
    const OutputParser& parser;
    Detokenizer detok;
    ReplyStream stream;
    std::string id;
    std::string model;
    int64_t created = 0;
    int prompt_tokens = 0;
    int tokens_read = 0;
    int cached_tokens = 0; // from the engine at admission, with the first event
    std::atomic<bool> done{false};

    Reply(std::shared_ptr<Channel> ch, const Tokenizer& tok, const OutputParser& p, ReplyStream s)
        : channel(std::move(ch)), tokenizer(tok), parser(p), detok(tok), stream(std::move(s)) {}

    // Reads the channel to the end of the reply, calling send(delta) once per token that adds text. Returns the
    // finish, or nothing when the client went away (send returned false or alive() did): the request is cancelled.
    template <class Send, class Alive>
    std::optional<Finish> drive(Send&& send, Alive&& alive) {
        for (;;) {
            Channel::Events ev = channel->read(100ms);
            cached_tokens = ev.cached_tokens;
            for (int32_t token : ev.tokens) {
                if (stream.stopped())
                    break;
                ++tokens_read;
                // llama-server renders only the special tokens the parser reads (<think>, <tool_call>, ...).
                const bool shown =
                    !tokenizer.is_special(token) || parser.is_output_tag(tokenizer.token_to_piece(token));
                const MessageDelta d = stream.push(shown ? detok.push(token) : std::string());
                if (stream.stopped())
                    channel->cancel();
                if (!d.empty() && !send(d)) {
                    channel->cancel();
                    return std::nullopt;
                }
            }
            if (stream.stopped())
                return Finish{.reason = FinishReason::Stop,
                              .error = {},
                              .prompt_tokens = prompt_tokens,
                              .completion_tokens = tokens_read,
                              .cached_tokens = cached_tokens};
            if (ev.finish)
                return ev.finish;
            if (!alive()) {
                channel->cancel();
                return std::nullopt;
            }
        }
    }

    // The text held back at the end (an unfinished character, a possible stop string, a forming tag).
    MessageDelta tail() {
        MessageDelta d = stream.push(detok.flush());
        MessageDelta rest = stream.finish();
        d.reasoning += rest.reasoning;
        d.content += rest.content;
        d.calls.insert(d.calls.end(), rest.calls.begin(), rest.calls.end());
        return d;
    }

    std::string finish_reason(const Finish& f) const {
        if (f.reason == FinishReason::Length)
            return "length";
        return stream.message().tool_calls.empty() ? "stop" : "tool_calls";
    }
};

} // namespace

struct Server::Impl {
    Engine& engine;
    const Tokenizer& tokenizer;
    const ChatTemplate& chat_template;
    std::unique_ptr<OutputParser> output_parser;
    ServeOptions options;
    httplib::Server http;
    int port = 0;
    int threads = 0;
    int64_t created = 0;
    std::mutex rng_mu;
    std::mt19937_64 rng{std::random_device{}()};
    std::once_flag stopped;

    Impl(Engine& e, const Tokenizer& t, const ChatTemplate& c, ServeOptions o)
        : engine(e), tokenizer(t), chat_template(c), output_parser(make_output_parser(e.arch())),
          options(std::move(o)) {}

    void chat(const httplib::Request& req, httplib::Response& res);
};

void Server::Impl::chat(const httplib::Request& req, httplib::Response& res) {
    Json body;
    try {
        body = Json::parse(req.body);
    } catch (const Json::exception& e) {
        return send_error(res, 400, std::string("invalid JSON: ") + e.what());
    }
    uint64_t seed = 0;
    uint64_t id_seed = 0;
    std::string id;
    {
        std::lock_guard lock(rng_mu);
        seed = rng();
        id_seed = rng();
        id = "chatcmpl-" + random_id(rng, 24);
    }
    std::string error_param;
    Result<ChatRequest> parsed = parse_chat_request(body, options.sampling, seed, &error_param);
    if (!parsed)
        return send_error(res, 400, parsed.error().message, error_param);
    const ChatRequest& cr = parsed.value();
    if (!cr.image_urls.empty() && !engine.has_vision())
        return send_error(res, 400, "model does not support image input");
    std::vector<vision::Preprocessed> images;
    std::string prompt_text;
    std::vector<int32_t> ids;
    std::vector<std::array<int32_t, 4>> positions;
    std::vector<ImagePromptSpan> image_spans;
    int64_t next_pos = -1;
    if (cr.image_urls.empty()) {
        const Result<std::string> prompt = chat_template.apply(cr.template_body, true);
        if (!prompt)
            return send_error(res, 400, prompt.error().message);
        prompt_text = prompt.value();
        ids = tokenizer.encode(prompt_text, true);
    } else {
        const Result<vision::PreprocessConfig> preprocess_config = engine.vision_preprocess_config();
        if (!preprocess_config)
            return send_error(res, 500, preprocess_config.error().message);
        images.reserve(cr.image_urls.size());
        for (size_t i = 0; i < cr.image_urls.size(); ++i) {
            Result<vision::Preprocessed> image = preprocess_image(cr.image_urls[i], preprocess_config.value());
            if (!image)
                return send_error(res, 400, std::format("image {}: {}", i, image.error().message));
            images.push_back(std::move(image).value());
        }
        const Result<vision::PromptSpec> prompt_spec = engine.vision_prompt_spec();
        if (!prompt_spec)
            return send_error(res, 500, prompt_spec.error().message);
        Result<ImagePrompt> built = build_image_prompt(cr, chat_template, tokenizer, prompt_spec.value(), images);
        if (!built)
            return send_error(res, 400, built.error().message);
        ImagePrompt prompt = std::move(built).value();
        next_pos = prompt.next_pos;
        prompt_text = std::move(prompt.text);
        ids = std::move(prompt.tokens);
        positions = std::move(prompt.positions);
        image_spans = std::move(prompt.image_spans);
    }
    const int context = engine.memory_plan().max_context;
    if (ids.size() > size_t(context))
        return send_error(res, 400,
                          std::format("the prompt has {} tokens, more than the {}-token context", ids.size(), context));
    const int prompt_tokens = int(ids.size());
    Request request{.prompt = std::move(ids),
                    .prompt_positions = std::move(positions),
                    .next_pos = next_pos,
                    .sampling = cr.sampling,
                    .max_tokens = cr.max_tokens.value_or(std::max(1, context - prompt_tokens)),
                    .images = {},
                    .image_spans = {},
                    .stop_tokens = cr.ignore_eos ? std::vector<int32_t>{} : tokenizer.end_of_generation()};
    if (!images.empty()) {
        request.images = std::move(images);
        request.image_spans.reserve(image_spans.size());
        for (ImagePromptSpan& span : image_spans)
            request.image_spans.push_back({.cells = std::move(span.cells)});
    }
    const bool reasoning_open = output_parser->reasoning_open_from_prompt(prompt_text);
    auto reply = std::make_shared<Reply>(engine.submit(std::move(request)), tokenizer, *output_parser,
                                         ReplyStream(*output_parser, cr.stop, reasoning_open, cr.tools, id_seed));
    reply->id = std::move(id);
    reply->model = cr.model.empty() ? options.model_id : cr.model;
    reply->created = int64_t(std::time(nullptr));
    reply->prompt_tokens = prompt_tokens;

    if (!cr.stream) {
        const std::optional<Finish> f =
            reply->drive([](const MessageDelta&) { return true; }, [&] { return !req.is_connection_closed(); });
        reply->done = true;
        if (!f)
            return; // the client is gone
        if (f->reason == FinishReason::Error)
            return send_error(res, 500, f->error);
        reply->tail();
        const Usage usage{.prompt_tokens = prompt_tokens,
                          .completion_tokens = reply->stream.stopped() ? reply->tokens_read : f->completion_tokens,
                          .cached_tokens = f->cached_tokens};
        res.set_content(chat_completion(reply->id, reply->created, reply->model, reply->stream.message(),
                                        reply->finish_reason(*f), usage)
                            .dump(-1, ' ', false, Json::error_handler_t::replace),
                        "application/json");
        return;
    }

    const bool include_usage = cr.include_usage;
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "text/event-stream",
        [reply, include_usage](size_t /*offset*/, httplib::DataSink& sink) {
            const auto write = [&](const Json& event) {
                const std::string s = sse_event(event);
                return sink.write(s.data(), s.size());
            };
            const auto chunk = [&](const Json& delta, const Json& finish) {
                return chat_chunk(reply->id, reply->created, reply->model, delta, finish);
            };
            // OpenAI clients expect the role first.
            if (!write(chunk({{"role", "assistant"}, {"content", nullptr}}, nullptr))) {
                reply->channel->cancel();
                return false;
            }
            const std::optional<Finish> f =
                reply->drive([&](const MessageDelta& d) { return write(chunk(delta_json(d), nullptr)); },
                             [&] { return sink.is_writable(); });
            reply->done = true;
            if (!f)
                return false;
            if (f->reason == FinishReason::Error) {
                write(error_json(f->error, "server_error"));
                sink.done();
                return true;
            }
            if (const MessageDelta d = reply->tail(); !d.empty())
                write(chunk(delta_json(d), nullptr));
            write(chunk(Json::object(), reply->finish_reason(*f)));
            if (include_usage) {
                const Usage usage{.prompt_tokens = reply->prompt_tokens,
                                  .completion_tokens =
                                      reply->stream.stopped() ? reply->tokens_read : f->completion_tokens,
                                  .cached_tokens = f->cached_tokens};
                Json last = chunk(Json::object(), nullptr);
                last["choices"] = Json::array();
                last["usage"] = usage_json(usage);
                write(last);
            }
            const std::string done = "data: [DONE]\n\n";
            sink.write(done.data(), done.size());
            sink.done();
            return true;
        },
        // Also runs when the client goes away before the provider does.
        [reply](bool /*success*/) {
            if (!reply->done)
                reply->channel->cancel();
        });
}

Server::Server(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Server::~Server() = default;

Result<std::unique_ptr<Server>> Server::bind(Engine& engine, const Tokenizer& tokenizer,
                                             const ChatTemplate& chat_template, ServeOptions options) {
    init_chat_request_schema();
    auto impl = std::make_unique<Impl>(engine, tokenizer, chat_template, std::move(options));
    Impl& m = *impl;
    m.created = int64_t(std::time(nullptr));
    m.threads = engine.memory_plan().max_seqs + kExtraHttpThreads;
    const size_t threads = size_t(m.threads);
    m.http.new_task_queue = [threads] { return new httplib::ThreadPool(threads); };
    m.http.Post("/v1/chat/completions",
                [&m](const httplib::Request& req, httplib::Response& res) { m.chat(req, res); });
    m.http.Get("/v1/models", [&m](const httplib::Request&, httplib::Response& res) {
        const Json models = {{"object", "list"},
                             {"data", Json::array({{{"id", m.options.model_id},
                                                    {"object", "model"},
                                                    {"created", m.created},
                                                    {"owned_by", "automoe"},
                                                    {"max_model_len", m.engine.memory_plan().max_context}}})}};
        res.set_content(models.dump(-1, ' ', false, Json::error_handler_t::replace), "application/json");
    });
    // The server exists only once the engine is up.
    m.http.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"status":"ok"})", "application/json");
    });

    const std::string& host = m.options.host;
    if (m.options.port == 0) {
        m.port = m.http.bind_to_any_port(host);
        if (m.port < 0)
            return make_error("server: can't bind {} to any port", host);
    } else {
        if (!m.http.bind_to_port(host, m.options.port))
            return make_error("server: can't bind {}:{} (in use, or not an address of this host?)", host,
                              m.options.port);
        m.port = m.options.port;
    }
    log_info("http: {} worker threads ({} sequences + {})", m.threads, engine.memory_plan().max_seqs,
             kExtraHttpThreads);
    return std::unique_ptr<Server>(new Server(std::move(impl)));
}

int Server::port() const {
    return impl_->port;
}

int Server::http_threads() const {
    return impl_->threads;
}

void Server::run() {
    Impl& m = *impl_;
    std::thread engine_thread([&m] { m.engine.run(); });
    m.http.listen_after_bind();
    stop();
    engine_thread.join();
}

void Server::stop() {
    // The engine first: it finishes every request, so the HTTP threads can drain before the pool joins them.
    std::call_once(impl_->stopped, [this] {
        impl_->engine.stop();
        impl_->http.stop();
    });
}

} // namespace am
