#include "server/api.h"

#include <algorithm>
#include <format>

namespace am {

namespace {

using Json = nlohmann::ordered_json;

// A field that is present and not null.
const Json* field(const Json& body, const char* key) {
    const auto it = body.find(key);
    return it == body.end() || it->is_null() ? nullptr : &*it;
}

} // namespace

kernels::SamplingParams sampling_defaults(const GgufModel& model) {
    // llama.cpp's common_params_sampling defaults, overridden by the GGUF's general.sampling.* keys.
    kernels::SamplingParams p{.temperature = 0.8f, .top_k = 40, .top_p = 0.95f, .min_p = 0.05f, .seed = 0, .step = 0};
    const auto real = [&](const char* key, float& dst) {
        if (model.has(key))
            if (const Result<double> v = model.f64(key); v)
                dst = float(v.value());
    };
    real("general.sampling.temp", p.temperature);
    real("general.sampling.top_p", p.top_p);
    real("general.sampling.min_p", p.min_p);
    if (model.has("general.sampling.top_k"))
        if (const Result<int64_t> v = model.i64("general.sampling.top_k"); v)
            p.top_k = int32_t(v.value());
    return p;
}

namespace {

Result<ChatRequest> parse_request(const Json& body, const kernels::SamplingParams& defaults, uint64_t random_seed) {
    if (!body.is_object())
        return make_error("the request body must be a JSON object");
    ChatRequest r;
    r.sampling = defaults;
    r.sampling.seed = random_seed;

    const Json* messages = field(body, "messages");
    if (messages == nullptr || !messages->is_array())
        return make_error("'messages' must be an array");
    if (!messages->empty() && messages->back().is_object() && messages->back().value("role", Json()) == "assistant")
        return make_error("a final assistant message (continuing a reply) is not supported");

    std::string tool_choice = "auto";
    if (const Json* tc = field(body, "tool_choice")) {
        if (!tc->is_string() || (*tc != "auto" && *tc != "none"))
            return make_error("tool_choice {} is not supported: only \"auto\" and \"none\"", tc->dump());
        tool_choice = tc->get<std::string>();
    }
    r.template_body = {{"messages", *messages}};
    if (const Json* tools = field(body, "tools")) {
        if (!tools->is_array())
            return make_error("'tools' must be an array");
        // tool_choice "none" renders without tools, so the model is not offered any.
        if (tool_choice == "auto") {
            r.template_body["tools"] = *tools;
            r.tools = *tools;
        }
    }

    Json kwargs = Json::object();
    if (const Json* k = field(body, "chat_template_kwargs")) {
        if (!k->is_object())
            return make_error("'chat_template_kwargs' must be an object");
        kwargs = *k;
    }
    // As llama-server: "none" and "off" turn thinking off, other levels go to the template, which checks them.
    if (const Json* effort = field(body, "reasoning_effort")) {
        if (!effort->is_string())
            return make_error("'reasoning_effort' must be a string");
        const std::string e = effort->get<std::string>();
        if (e == "none" || e == "off") {
            kwargs["enable_thinking"] = false;
            kwargs.erase("reasoning_effort");
        } else {
            kwargs["reasoning_effort"] = e;
        }
    }
    if (!kwargs.empty())
        r.template_body["chat_template_kwargs"] = std::move(kwargs);

    if (const Json* m = field(body, "model"); m != nullptr && m->is_string())
        r.model = m->get<std::string>();

    const auto boolean = [&](const Json& obj, const char* key, bool& dst) -> Status {
        if (const Json* v = field(obj, key)) {
            if (!v->is_boolean())
                return make_error("'{}' must be a boolean", key);
            dst = v->get<bool>();
        }
        return {};
    };
    AM_CHECK(boolean(body, "stream", r.stream));
    AM_CHECK(boolean(body, "ignore_eos", r.ignore_eos));
    if (const Json* so = field(body, "stream_options")) {
        if (!so->is_object())
            return make_error("'stream_options' must be an object");
        AM_CHECK(boolean(*so, "include_usage", r.include_usage));
    }

    for (const char* key : {"max_completion_tokens", "max_tokens"}) {
        const Json* v = field(body, key);
        if (v == nullptr)
            continue;
        if (!v->is_number_integer() || v->get<int64_t>() < 1 || v->get<int64_t>() > INT32_MAX)
            return make_error("'{}' must be a positive integer", key);
        r.max_tokens = int(v->get<int64_t>());
        break;
    }

    const auto number = [&](const char* key, float& dst, double lo, double hi) -> Status {
        if (const Json* v = field(body, key)) {
            if (!v->is_number() || v->get<double>() < lo || v->get<double>() > hi)
                return make_error("'{}' must be a number from {} to {}", key, lo, hi);
            dst = float(v->get<double>());
        }
        return {};
    };
    AM_CHECK(number("temperature", r.sampling.temperature, 0.0, 1e9));
    AM_CHECK(number("top_p", r.sampling.top_p, 0.0, 1.0));
    AM_CHECK(number("min_p", r.sampling.min_p, 0.0, 1.0));
    if (const Json* v = field(body, "top_k")) {
        if (!v->is_number_integer())
            return make_error("'top_k' must be an integer");
        r.sampling.top_k = int32_t(std::clamp<int64_t>(v->get<int64_t>(), 0, INT32_MAX));
    }
    // A negative seed is llama.cpp's "random".
    if (const Json* v = field(body, "seed")) {
        if (!v->is_number_integer())
            return make_error("'seed' must be an integer");
        if (v->is_number_unsigned() || v->get<int64_t>() >= 0)
            r.sampling.seed = v->get<uint64_t>();
    }

    if (const Json* v = field(body, "stop")) {
        const Json list = v->is_string() ? Json::array({*v}) : *v;
        if (!list.is_array())
            return make_error("'stop' must be a string or an array of strings");
        for (const Json& s : list) {
            if (!s.is_string())
                return make_error("'stop' must be a string or an array of strings");
            if (!s.get_ref<const std::string&>().empty())
                r.stop.push_back(s.get<std::string>());
        }
    }

    // Supported only at their default values.
    const auto reject = [&](const char* key, const Json& default_value) -> Status {
        if (const Json* v = field(body, key); v != nullptr && *v != default_value)
            return make_error("'{}' = {} is not supported (only {})", key, v->dump(), default_value.dump());
        return {};
    };
    AM_CHECK(reject("n", 1));
    AM_CHECK(reject("logprobs", false));
    AM_CHECK(reject("frequency_penalty", 0));
    AM_CHECK(reject("presence_penalty", 0));
    AM_CHECK(reject("repeat_penalty", 1));
    if (const Json* rf = field(body, "response_format")) {
        if (!rf->is_object() || rf->value("type", Json("text")) != "text")
            return make_error("'response_format' {} is not supported (only type \"text\")", rf->dump());
    }
    return r;
}

} // namespace

Result<ChatRequest> parse_chat_request(const nlohmann::ordered_json& body, const kernels::SamplingParams& defaults,
                                       uint64_t random_seed) {
    // The checks above test each type before reading it; a JSON access they missed is still a 400, not a crash.
    try {
        return parse_request(body, defaults, random_seed);
    } catch (const Json::exception& e) {
        return make_error("invalid request: {}", e.what());
    }
}

ReplyStream::ReplyStream(std::vector<std::string> stop, bool reasoning_open, nlohmann::ordered_json tools,
                         uint64_t id_seed)
    : stop_(std::move(stop)), reasoning_open_(reasoning_open), tools_(std::move(tools)), ids_(id_seed) {}

MessageDelta ReplyStream::push(std::string_view piece) {
    if (stopped_)
        return {};
    const size_t from = text_.size();
    text_ += piece;
    // The earliest stop string that ends in the new text; the text from it on is never sent.
    size_t cut = std::string::npos;
    for (const std::string& s : stop_)
        cut = std::min(cut, text_.find(s, from >= s.size() - 1 ? from - (s.size() - 1) : 0));
    if (cut != std::string::npos) {
        text_.resize(cut);
        stopped_ = true;
        return advance(parse_qwen_output(text_, reasoning_open_, tools_, false));
    }
    // Hold back the longest tail that may still become a stop string.
    size_t held = 0;
    for (const std::string& s : stop_) {
        for (size_t k = std::min(s.size() - 1, text_.size()); k > held; --k) {
            if (std::string_view(text_).ends_with(std::string_view(s).substr(0, k))) {
                held = k;
                break;
            }
        }
    }
    const std::string_view visible = std::string_view(text_).substr(0, text_.size() - held);
    return advance(parse_qwen_output(visible, reasoning_open_, tools_, false));
}

MessageDelta ReplyStream::finish() {
    const ParsedMessage final_message = parse_qwen_output(text_, reasoning_open_, tools_, true);
    MessageDelta d = advance(final_message);
    // The reply is the final parse; a call that streamed but then failed to parse is not in it.
    std::vector<ToolCall> calls = final_message.tool_calls;
    for (size_t i = 0; i < calls.size() && i < sent_.tool_calls.size(); ++i)
        calls[i].id = sent_.tool_calls[i].id;
    sent_ = final_message;
    sent_.tool_calls = std::move(calls);
    return d;
}

// Each field's growth since the last call. Fields only grow while the parse is partial; anything else is not sent.
MessageDelta ReplyStream::advance(const ParsedMessage& now) {
    MessageDelta d;
    const auto grow = [](std::string& sent, const std::string& now_text, std::string& delta) {
        if (now_text.size() > sent.size() && now_text.starts_with(sent)) {
            delta = now_text.substr(sent.size());
            sent = now_text;
        }
    };
    grow(sent_.reasoning, now.reasoning, d.reasoning);
    grow(sent_.content, now.content, d.content);
    for (size_t i = 0; i < now.tool_calls.size(); ++i) {
        const ToolCall& call = now.tool_calls[i];
        if (i < sent_.tool_calls.size()) {
            MessageDelta::Call c{.index = i, .id = {}, .name = {}, .arguments = {}};
            grow(sent_.tool_calls[i].arguments_json, call.arguments_json, c.arguments);
            if (!c.arguments.empty())
                d.calls.push_back(std::move(c));
            continue;
        }
        ToolCall shown = call;
        shown.id = "call_" + random_id(ids_, 24);
        d.calls.push_back({.index = i, .id = shown.id, .name = shown.name, .arguments = shown.arguments_json});
        sent_.tool_calls.push_back(std::move(shown));
    }
    return d;
}

std::string random_id(std::mt19937_64& rng, size_t n) {
    static constexpr std::string_view kChars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string id(n, ' ');
    for (char& c : id)
        c = kChars[rng() % kChars.size()];
    return id;
}

nlohmann::ordered_json usage_json(const Usage& usage) {
    return {{"prompt_tokens", usage.prompt_tokens},
            {"completion_tokens", usage.completion_tokens},
            {"total_tokens", usage.prompt_tokens + usage.completion_tokens}};
}

nlohmann::ordered_json chat_completion(const std::string& id, int64_t created, const std::string& model,
                                       const ParsedMessage& message, const std::string& finish_reason,
                                       const Usage& usage) {
    Json msg = {{"role", "assistant"}, {"content", message.content}};
    if (!message.reasoning.empty())
        msg["reasoning_content"] = message.reasoning;
    if (!message.tool_calls.empty()) {
        Json calls = Json::array();
        for (const ToolCall& c : message.tool_calls)
            calls.push_back({{"id", c.id},
                             {"type", "function"},
                             {"function", {{"name", c.name}, {"arguments", c.arguments_json}}}});
        msg["tool_calls"] = std::move(calls);
    }
    return {{"id", id},
            {"object", "chat.completion"},
            {"created", created},
            {"model", model},
            {"choices", Json::array({{{"index", 0}, {"message", std::move(msg)}, {"finish_reason", finish_reason}}})},
            {"usage", usage_json(usage)}};
}

nlohmann::ordered_json chat_chunk(const std::string& id, int64_t created, const std::string& model,
                                  const nlohmann::ordered_json& delta, const nlohmann::ordered_json& finish_reason) {
    return {{"id", id},
            {"object", "chat.completion.chunk"},
            {"created", created},
            {"model", model},
            {"choices", Json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", finish_reason}}})}};
}

nlohmann::ordered_json delta_json(const MessageDelta& delta) {
    Json d = Json::object();
    if (!delta.reasoning.empty())
        d["reasoning_content"] = delta.reasoning;
    if (!delta.content.empty())
        d["content"] = delta.content;
    if (!delta.calls.empty()) {
        Json calls = Json::array();
        for (const MessageDelta::Call& c : delta.calls) {
            Json call = {{"index", c.index}};
            if (!c.id.empty()) {
                call["id"] = c.id;
                call["type"] = "function";
            }
            Json fn = Json::object();
            if (!c.name.empty())
                fn["name"] = c.name;
            if (!c.arguments.empty())
                fn["arguments"] = c.arguments;
            call["function"] = std::move(fn);
            calls.push_back(std::move(call));
        }
        d["tool_calls"] = std::move(calls);
    }
    return d;
}

nlohmann::ordered_json error_json(std::string_view message, std::string_view type) {
    return {{"error", {{"message", message}, {"type", type}}}};
}

std::string sse_event(const nlohmann::ordered_json& data) {
    return "data: " + data.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n\n";
}

} // namespace am
