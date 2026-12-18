#include "server/api.h"

#include "model/model.h"

#include "text/chat_template.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <climits>
#include <format>
#include <limits>
#include <nlohmann/json-schema.hpp>

namespace am {

namespace {

using Json = nlohmann::ordered_json;

// Draft-07 schema for POST /v1/chat/completions. Optional fields accept null (clients send explicit nulls);
// fields supported only at their default value are constrained with const/enum; unknown top-level fields are allowed.
constexpr std::string_view kChatRequestSchema = R"json({
  "$schema": "http://json-schema.org/draft-07/schema#",
  "type": "object",
  "required": ["messages"],
  "properties": {
    "messages": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["role"],
        "anyOf": [
          {"required": ["content"]},
          {"required": ["tool_calls"]}
        ],
        "properties": {
          "role": {"enum": ["system", "developer", "user", "assistant", "tool"]},
          "content": {
            "anyOf": [
              {"type": ["string", "null"]},
              {
                "type": "array",
                "items": {
                  "anyOf": [
                    {
                      "type": "object",
                      "required": ["type", "text"],
                      "properties": {
                        "type": {"const": "text"},
                        "text": {"type": "string"}
                      }
                    },
                    {
                      "type": "object",
                      "required": ["type", "image_url"],
                      "properties": {
                        "type": {"const": "image_url"},
                        "image_url": {
                          "type": "object",
                          "required": ["url"],
                          "properties": {
                            "url": {"type": "string"},
                            "detail": {"type": ["string", "null"]}
                          }
                        }
                      }
                    }
                  ]
                }
              }
            ]
          },
          "reasoning_content": {"type": ["string", "null"]},
          "name": {"type": ["string", "null"]},
          "tool_call_id": {"type": ["string", "null"]},
          "tool_calls": {
            "anyOf": [
              {"type": "null"},
              {
                "type": "array",
                "items": {
                  "type": "object",
                  "required": ["type", "function"],
                  "properties": {
                    "id": {"type": ["string", "null"]},
                    "type": {"const": "function"},
                    "function": {
                      "type": "object",
                      "required": ["name", "arguments"],
                      "properties": {
                        "name": {"type": "string"},
                        "arguments": {"type": ["string", "object"]}
                      }
                    }
                  }
                }
              }
            ]
          }
        }
      }
    },
    "tools": {
      "anyOf": [
        {"type": "null"},
        {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["type", "function"],
            "properties": {
              "type": {"const": "function"},
              "function": {
                "type": "object",
                "required": ["name"],
                "properties": {
                  "name": {"type": "string"},
                  "description": {"type": ["string", "null"]},
                  "parameters": {"type": ["object", "null"]}
                }
              }
            }
          }
        }
      ]
    },
    "tool_choice": {"enum": ["auto", "none", null]},
    "chat_template_kwargs": {"type": ["object", "null"]},
    "reasoning_effort": {"type": ["string", "null"]},
    "model": {"type": ["string", "null"]},
    "stream": {"type": ["boolean", "null"]},
    "ignore_eos": {"type": ["boolean", "null"]},
    "stream_options": {
      "anyOf": [
        {"type": "null"},
        {
          "type": "object",
          "properties": {
            "include_usage": {"type": ["boolean", "null"]}
          }
        }
      ]
    },
    "max_tokens": {
      "anyOf": [
        {"type": "null"},
        {"type": "integer", "minimum": 1, "maximum": 2147483647}
      ]
    },
    "max_completion_tokens": {
      "anyOf": [
        {"type": "null"},
        {"type": "integer", "minimum": 1, "maximum": 2147483647}
      ]
    },
    "temperature": {
      "anyOf": [
        {"type": "null"},
        {"type": "number", "minimum": 0, "maximum": 1000000000}
      ]
    },
    "top_p": {
      "anyOf": [
        {"type": "null"},
        {"type": "number", "minimum": 0, "maximum": 1}
      ]
    },
    "min_p": {
      "anyOf": [
        {"type": "null"},
        {"type": "number", "minimum": 0, "maximum": 1}
      ]
    },
    "top_k": {"type": ["integer", "null"]},
    "seed": {"type": ["integer", "null"]},
    "stop": {
      "anyOf": [
        {"type": ["string", "null"]},
        {"type": "array", "items": {"type": "string"}}
      ]
    },
    "n": {"enum": [1, null]},
    "logprobs": {"enum": [false, null]},
    "frequency_penalty": {
      "anyOf": [
        {"type": "null"},
        {"type": "number", "const": 0}
      ]
    },
    "presence_penalty": {
      "anyOf": [
        {"type": "null"},
        {"type": "number", "const": 0}
      ]
    },
    "repeat_penalty": {
      "anyOf": [
        {"type": "null"},
        {"type": "number", "const": 1}
      ]
    },
    "response_format": {
      "anyOf": [
        {"type": "null"},
        {
          "type": "object",
          "properties": {
            "type": {"const": "text"}
          }
        }
      ]
    }
  }
})json";

const nlohmann::json_schema::json_validator& chat_request_validator() {
    static const nlohmann::json_schema::json_validator validator = [] {
        nlohmann::json_schema::json_validator v;
        v.set_root_schema(nlohmann::json::parse(kChatRequestSchema));
        return v;
    }();
    return validator;
}

// Convert ordered_json to nlohmann::json for the validator only; the template keeps the ordered body.
nlohmann::json to_unordered(const Json& j) {
    if (j.is_object()) {
        nlohmann::json out = nlohmann::json::object();
        for (const auto& [k, v] : j.items())
            out.emplace(k, to_unordered(v));
        return out;
    }
    if (j.is_array()) {
        nlohmann::json out = nlohmann::json::array();
        for (const Json& v : j)
            out.push_back(to_unordered(v));
        return out;
    }
    if (j.is_string())
        return j.get<std::string>();
    if (j.is_boolean())
        return j.get<bool>();
    if (j.is_number_unsigned())
        return j.get<uint64_t>();
    if (j.is_number_integer())
        return j.get<int64_t>();
    if (j.is_number_float())
        return j.get<double>();
    return nullptr;
}

class FirstErrorHandler : public nlohmann::json_schema::error_handler {
public:
    void error(const nlohmann::json::json_pointer& ptr, const nlohmann::json& /*instance*/,
               const std::string& message) override {
        if (failed_)
            return;
        failed_ = true;
        pointer_ = ptr.to_string();
        message_ = message;
    }

    bool failed() const { return failed_; }
    const std::string& pointer() const { return pointer_; }
    const std::string& message() const { return message_; }

private:
    bool failed_ = false;
    std::string pointer_;
    std::string message_;
};

// A field that is present and not null.
const Json* field(const Json& body, const char* key) {
    const auto it = body.find(key);
    return it == body.end() || it->is_null() ? nullptr : &*it;
}

} // namespace

void init_chat_request_schema() {
    (void)chat_request_validator();
}

kernels::SamplingParams sampling_defaults(const SamplingDefaults& defaults) {
    return {.temperature = defaults.temperature,
            .top_k = defaults.top_k,
            .top_p = defaults.top_p,
            .min_p = defaults.min_p,
            .seed = 0,
            .step = 0};
}

Result<ChatRequest> parse_chat_request(const nlohmann::ordered_json& body, const kernels::SamplingParams& defaults,
                                       uint64_t random_seed, std::string* error_param) {
    FirstErrorHandler err;
    chat_request_validator().validate(to_unordered(body), err);
    if (err.failed()) {
        if (error_param)
            *error_param = err.pointer();
        if (err.pointer().empty())
            return Error{err.message()};
        return make_error("{}: {}", err.pointer(), err.message());
    }

    const Json& messages = body.at("messages");
    if (!messages.empty() && messages.back().at("role") == "assistant") {
        const std::string ptr = std::format("/messages/{}/role", messages.size() - 1);
        if (error_param)
            *error_param = ptr;
        return make_error("{}: a final assistant message (continuing a reply) is not supported", ptr);
    }

    // Images are inputs of user and tool turns only, collected in message order: the template renders one
    // <__media__> marker per image and the server preprocesses each url.
    std::vector<std::string> image_urls;
    for (size_t mi = 0; mi < messages.size(); ++mi) {
        const Json& message = messages[mi];
        const auto content = message.find("content");
        if (content == message.end() || !content->is_array())
            continue;
        const std::string role = message.at("role").get<std::string>();
        for (size_t pi = 0; pi < content->size(); ++pi) {
            const Json& part = (*content)[pi];
            if (part.at("type") != "image_url")
                continue;
            const std::string ptr = std::format("/messages/{}/content/{}", mi, pi);
            if (role != "user" && role != "tool") {
                if (error_param)
                    *error_param = ptr;
                return make_error("{}: images are allowed only in user and tool messages", ptr);
            }
            std::string url = part.at("image_url").at("url").get<std::string>();
            if (url.empty()) {
                if (error_param)
                    *error_param = ptr + "/image_url/url";
                return make_error("{}/image_url/url: the image url is empty", ptr);
            }
            image_urls.push_back(std::move(url));
        }
    }

    ChatRequest r;
    r.sampling = defaults;
    r.sampling.seed = random_seed;
    r.image_urls = std::move(image_urls);

    const std::string tool_choice =
        field(body, "tool_choice") ? body.at("tool_choice").get<std::string>() : std::string("auto");
    r.template_body = {{"messages", messages}};
    if (const Json* tools = field(body, "tools"); tools != nullptr && tool_choice == "auto") {
        r.template_body["tools"] = *tools;
        r.tools = *tools;
    }

    Json kwargs = field(body, "chat_template_kwargs") ? body.at("chat_template_kwargs") : Json::object();
    // As llama-server: "none" and "off" turn thinking off, other levels go to the template, which checks them.
    if (const Json* effort = field(body, "reasoning_effort")) {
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

    if (const Json* m = field(body, "model"))
        r.model = m->get<std::string>();
    if (const Json* v = field(body, "stream"))
        r.stream = v->get<bool>();
    if (const Json* v = field(body, "ignore_eos"))
        r.ignore_eos = v->get<bool>();
    if (const Json* so = field(body, "stream_options"))
        if (const Json* v = field(*so, "include_usage"))
            r.include_usage = v->get<bool>();

    for (const char* key : {"max_completion_tokens", "max_tokens"}) {
        if (const Json* v = field(body, key)) {
            r.max_tokens = int(v->get<int64_t>());
            break;
        }
    }

    if (const Json* v = field(body, "temperature"))
        r.sampling.temperature = float(v->get<double>());
    if (const Json* v = field(body, "top_p"))
        r.sampling.top_p = float(v->get<double>());
    if (const Json* v = field(body, "min_p"))
        r.sampling.min_p = float(v->get<double>());
    if (const Json* v = field(body, "top_k"))
        r.sampling.top_k = int32_t(std::clamp<int64_t>(v->get<int64_t>(), 0, INT32_MAX));
    // A negative seed is llama.cpp's "random".
    if (const Json* v = field(body, "seed"))
        if (v->is_number_unsigned() || v->get<int64_t>() >= 0)
            r.sampling.seed = v->get<uint64_t>();

    if (const Json* v = field(body, "stop")) {
        if (v->is_string()) {
            if (!v->get_ref<const std::string&>().empty())
                r.stop.push_back(v->get<std::string>());
        } else {
            for (const Json& s : *v)
                if (!s.get_ref<const std::string&>().empty())
                    r.stop.push_back(s.get<std::string>());
        }
    }
    return r;
}

Result<ImagePrompt> build_image_prompt(const ChatRequest& request, const ChatTemplate& chat_template,
                                       const Tokenizer& tokenizer, const vision::PromptSpec& prompt_spec,
                                       const std::vector<vision::Preprocessed>& images) {
    if (images.empty())
        return make_error("build_image_prompt: no images");
    if (request.image_urls.size() != images.size())
        return make_error("build_image_prompt: {} image urls for {} images", request.image_urls.size(), images.size());
    if (prompt_spec.layout == vision::PromptLayout::RowsBreakEnd && prompt_spec.mrope)
        return make_error("prompt spec: a row-break image layout cannot carry M-RoPE positions");
    const auto special_id = [&](const std::string& text, const char* what) -> Result<int32_t> {
        if (text.empty())
            return make_error("the vision prompt spec has no {} token", what);
        const std::optional<int32_t> id = tokenizer.id_of(text);
        if (!id)
            return make_error("the tokenizer has no {} token '{}'", what, text);
        return *id;
    };
    std::optional<int32_t> start_token;
    if (prompt_spec.layout == vision::PromptLayout::StartPadsEnd) {
        AM_TRY(start_token, special_id(prompt_spec.start_token, "image start"));
    }
    AM_TRY(const int32_t image_token, special_id(prompt_spec.image_token, "image"));
    std::optional<int32_t> break_token;
    if (prompt_spec.layout == vision::PromptLayout::RowsBreakEnd) {
        AM_TRY(break_token, special_id(prompt_spec.break_token, "image row-break"));
    }
    AM_TRY(const int32_t end_token, special_id(prompt_spec.end_token, "image end"));

    AM_TRY(const std::string rendered, chat_template.apply(request.template_body, true));

    // Split the rendered prompt at the media markers, as mtmd_tokenize does. A marker in the user's own text makes
    // the count disagree with the images: reject rather than guessing which marker is real.
    static constexpr std::string_view kMarker = "<__media__>";
    std::vector<std::string_view> text;
    for (size_t begin = 0;;) {
        const size_t at = rendered.find(kMarker, begin);
        if (at == std::string::npos) {
            text.push_back(std::string_view(rendered).substr(begin));
            break;
        }
        text.push_back(std::string_view(rendered).substr(begin, at - begin));
        begin = at + kMarker.size();
    }
    if (text.size() - 1 != images.size())
        return make_error("the rendered prompt has {} image markers for {} images", text.size() - 1, images.size());

    ImagePrompt out;
    out.text = rendered;
    out.tokens.reserve(rendered.size());
    int64_t position = 0; // scalar temporal position; advances all cells, or unique M-RoPE positions
    const auto check_position = [&](int64_t p) -> Status {
        if (p > std::numeric_limits<int32_t>::max())
            return make_error("image prompt position {} overflows int32", p);
        return {};
    };
    // A single text-like token (text segment or the BOS/EOS wrapper) at the current position.
    const auto push_scalar = [&](int32_t id) -> Status {
        if (prompt_spec.mrope) {
            AM_CHECK(check_position(position));
            out.positions.push_back({int32_t(position), int32_t(position), int32_t(position), 0});
            ++position;
        }
        out.tokens.push_back(id);
        return {};
    };
    // Emit BOS once before segment 0 if the vocab asks for it; interior segments encode without specials.
    if (tokenizer.adds_bos()) {
        const std::optional<int32_t> bos = tokenizer.bos();
        if (!bos)
            return make_error("the tokenizer adds BOS but has no bos token id");
        AM_CHECK(push_scalar(*bos));
    }
    for (size_t i = 0; i < text.size(); ++i) {
        // Text keeps the scalar position in t, x and y (llama.cpp expands a token to [p, p, p, 0]); z is unused by
        // the zero-width z section. Encoding each segment separately matches mtmd_tokenize's split at the marker;
        // add_special=false keeps BOS/EOS out of interior segments.
        for (int32_t id : tokenizer.encode(text[i], true, /*add_special=*/false))
            AM_CHECK(push_scalar(id));
        if (i == images.size())
            break;
        const vision::Preprocessed& image = images[i];
        const int nx = image.grid.nx;
        const int ny = image.grid.ny;
        if (nx <= 0 || ny <= 0)
            return make_error("image {} has an empty {}x{} token grid", i, nx, ny);
        ImagePromptSpan span;
        span.cells.reserve(size_t(nx) * size_t(ny));
        if (prompt_spec.layout == vision::PromptLayout::StartPadsEnd) {
            const int32_t p = int32_t(position);
            if (prompt_spec.mrope)
                AM_CHECK(check_position(position + std::max(nx, ny) + 1));
            AM_CHECK(push_scalar(*start_token));
            for (int row = 0; row < ny; ++row) {
                for (int col = 0; col < nx; ++col) {
                    if (prompt_spec.mrope) {
                        out.positions.push_back({p + 1, p + 1 + row, p + 1 + col, 0});
                        out.tokens.push_back(image_token);
                    } else {
                        AM_CHECK(push_scalar(image_token));
                    }
                    span.cells.push_back(int32_t(out.tokens.size() - 1));
                }
            }
            const int32_t end = p + 1 + std::max(nx, ny);
            if (prompt_spec.mrope) {
                out.positions.push_back({end, end, end, 0});
                out.tokens.push_back(end_token);
                position = int64_t(end) + 1;
            } else {
                AM_CHECK(push_scalar(end_token));
            }
        } else {
            for (int row = 0; row < ny; ++row) {
                for (int col = 0; col < nx; ++col) {
                    AM_CHECK(push_scalar(image_token));
                    span.cells.push_back(int32_t(out.tokens.size() - 1));
                }
                AM_CHECK(push_scalar(row + 1 == ny ? end_token : *break_token));
            }
        }
        out.image_spans.push_back(std::move(span));
    }
    if (tokenizer.adds_eos())
        AM_CHECK(push_scalar(tokenizer.eos()));
    out.next_pos = prompt_spec.mrope ? position : int64_t(out.tokens.size());
    return out;
}

ReplyStream::ReplyStream(const OutputParser& parser, std::vector<std::string> stop, bool reasoning_open,
                         nlohmann::ordered_json tools, uint64_t id_seed)
    : parser_(&parser), stop_(std::move(stop)), reasoning_open_(reasoning_open), tools_(std::move(tools)),
      ids_(id_seed) {}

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
        return advance(parser_->parse(text_, reasoning_open_, tools_, false));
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
    return advance(parser_->parse(visible, reasoning_open_, tools_, false));
}

MessageDelta ReplyStream::finish() {
    const ParsedMessage final_message = parser_->parse(text_, reasoning_open_, tools_, true);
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
            {"total_tokens", usage.prompt_tokens + usage.completion_tokens},
            {"prompt_tokens_details", {{"cached_tokens", usage.cached_tokens}}}};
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

nlohmann::ordered_json error_json(std::string_view message, std::string_view type, std::string_view param) {
    Json err = {{"message", message}, {"type", type}};
    if (!param.empty())
        err["param"] = param;
    return {{"error", std::move(err)}};
}

std::string sse_event(const nlohmann::ordered_json& data) {
    return "data: " + data.dump(-1, ' ', false, Json::error_handler_t::replace) + "\n\n";
}

} // namespace am
