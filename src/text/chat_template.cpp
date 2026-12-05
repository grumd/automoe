// The request normalization follows llama.cpp common/chat.cpp (common_chat_msgs_parse_oaicompat,
// common_chat_msg::to_json_oaicompat, common_chat_tools_*_oaicompat, the workarounds and
// common_chat_template_direct_apply_impl), commit c59af87cb, https://github.com/ggml-org/llama.cpp, MIT licence,
// Copyright (c) 2023-2026 The ggml authors. Rewritten to build the template context directly.
#include "text/chat_template.h"

#include <exception>
#include <minja/minja.hpp>
#include <stdexcept>

namespace am {

namespace {

using Json = nlohmann::ordered_json;

[[noreturn]] void bad_request(const std::string& what) {
    throw std::invalid_argument(what);
}

std::string string_field(const Json& obj, const char* key) {
    const Json& v = obj.at(key);
    if (!v.is_string())
        bad_request(std::format("'{}' must be a string, got {}", key, v.dump()));
    return v.get<std::string>();
}

// Messages as llama-server hands them to a template: only the OpenAI keys, empty ones dropped, "developer"
// read as "system", content null or empty as "", text parts kept as parts, tool call arguments as objects.
Json normalize_messages(const Json& messages) {
    if (!messages.is_array())
        bad_request("'messages' must be an array");
    Json out = Json::array();
    for (const Json& m : messages) {
        if (!m.is_object())
            bad_request("a message must be an object, got " + m.dump());
        if (!m.contains("role"))
            bad_request("a message has no 'role': " + m.dump());
        const std::string role = string_field(m, "role");
        const bool has_content = m.contains("content");
        const bool has_calls = m.contains("tool_calls");
        if (!has_content && !has_calls)
            bad_request("a message needs 'content' or 'tool_calls': " + m.dump());

        Json msg = {{"role", role == "developer" ? "system" : role}};
        Json content = "";
        if (has_content) {
            const Json& c = m.at("content");
            if (c.is_string()) {
                if (!c.get_ref<const std::string&>().empty())
                    content = c;
            } else if (c.is_array()) {
                Json parts = Json::array();
                for (const Json& p : c) {
                    if (!p.is_object() || !p.contains("type"))
                        bad_request("a content part has no 'type': " + p.dump());
                    if (p.at("type") != "text")
                        bad_request("unsupported content part type " + p.at("type").dump());
                    parts.push_back({{"type", "text"}, {"text", string_field(p, "text")}});
                }
                if (!parts.empty())
                    content = std::move(parts);
            } else if (!c.is_null()) {
                bad_request("'content' must be a string, an array of parts or null, got " + c.dump());
            }
        }
        msg["content"] = std::move(content);
        for (const char* key : {"reasoning_content", "name", "tool_call_id"})
            if (m.contains(key))
                if (std::string v = string_field(m, key); !v.empty())
                    msg[key] = std::move(v);

        if (has_calls) {
            const Json& calls_in = m.at("tool_calls");
            if (!calls_in.is_array())
                bad_request("'tool_calls' must be an array");
            Json calls = Json::array();
            for (const Json& tc : calls_in) {
                if (!tc.is_object() || !tc.contains("type") || tc.at("type") != "function")
                    bad_request("unsupported tool call type: " + tc.dump());
                if (!tc.contains("function") || !tc.at("function").is_object() || !tc.at("function").contains("name"))
                    bad_request("a tool call has no function name: " + tc.dump());
                const Json& fn = tc.at("function");
                const Json& args = fn.at("arguments");
                Json parsed;
                if (args.is_string()) {
                    try {
                        parsed = Json::parse(args.get<std::string>());
                    } catch (const std::exception& e) {
                        bad_request(std::string("tool call arguments are not JSON: ") + e.what());
                    }
                } else {
                    parsed = args;
                }
                Json call = {{"type", "function"},
                             {"function", {{"name", string_field(fn, "name")}, {"arguments", std::move(parsed)}}}};
                if (tc.contains("id"))
                    if (std::string id = string_field(tc, "id"); !id.empty())
                        call["id"] = std::move(id);
                calls.push_back(std::move(call));
            }
            if (!calls.empty())
                msg["tool_calls"] = std::move(calls);
        }
        out.push_back(std::move(msg));
    }
    return out;
}

// Tools rebuilt as {type, function: {name, description, parameters}}, description and parameters defaulted.
Json normalize_tools(const Json& tools) {
    if (!tools.is_array())
        bad_request("'tools' must be an array");
    Json out = Json::array();
    for (const Json& tool : tools) {
        if (!tool.is_object() || !tool.contains("type") || tool.at("type") != "function")
            bad_request("unsupported tool type: " + tool.dump());
        if (!tool.contains("function") || !tool.at("function").is_object())
            bad_request("a tool has no function: " + tool.dump());
        const Json& fn = tool.at("function");
        Json function = {{"name", string_field(fn, "name")},
                         {"description", fn.contains("description") ? string_field(fn, "description") : ""},
                         {"parameters", fn.contains("parameters") ? fn.at("parameters") : Json::object()}};
        out.push_back({{"type", "function"}, {"function", std::move(function)}});
    }
    return out;
}

} // namespace

struct ChatTemplate::Impl {
    std::shared_ptr<minja::TemplateNode> root;
    std::string bos_token;
    std::string eos_token;
};

ChatTemplate::ChatTemplate(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ChatTemplate::ChatTemplate(ChatTemplate&&) noexcept = default;
ChatTemplate& ChatTemplate::operator=(ChatTemplate&&) noexcept = default;
ChatTemplate::~ChatTemplate() = default;

Result<ChatTemplate> ChatTemplate::from_gguf(const GgufModel& model, const Tokenizer& tokenizer) {
    AM_TRY(const std::string source, model.str("tokenizer.chat_template"));
    auto impl = std::make_unique<Impl>();
    try {
        impl->root = minja::Parser::parse(source, {/*trim_blocks=*/true, /*lstrip_blocks=*/true,
                                                   /*keep_trailing_newline=*/false});
    } catch (const std::exception& e) {
        return make_error("chat template: {}", e.what());
    }
    if (const std::optional<int32_t> bos = tokenizer.bos())
        impl->bos_token = tokenizer.token_to_piece(*bos);
    impl->eos_token = tokenizer.token_to_piece(tokenizer.eos());
    return ChatTemplate(std::move(impl));
}

Result<std::string> ChatTemplate::apply(const nlohmann::ordered_json& body, bool add_generation_prompt) const {
    try {
        if (!body.is_object() || !body.contains("messages"))
            bad_request("the request has no 'messages'");
        // The context llama-server builds: thinking on by default, the request's chat_template_kwargs on top,
        // bos_token and eos_token always from the model. It passes the date too; the Qwen4 template reads none.
        Json ctx = {{"messages", normalize_messages(body.at("messages"))},
                    {"bos_token", impl_->bos_token},
                    {"eos_token", impl_->eos_token},
                    {"enable_thinking", true}};
        if (body.contains("tools") && !body.at("tools").is_null())
            if (Json tools = normalize_tools(body.at("tools")); !tools.empty())
                ctx["tools"] = std::move(tools);
        if (body.contains("chat_template_kwargs")) {
            const Json& kwargs = body.at("chat_template_kwargs");
            if (!kwargs.is_object())
                bad_request("'chat_template_kwargs' must be an object");
            for (const auto& [key, value] : kwargs.items())
                ctx[key] = value;
        }
        if (add_generation_prompt)
            ctx["add_generation_prompt"] = true;
        ctx["bos_token"] = impl_->bos_token;
        ctx["eos_token"] = impl_->eos_token;

        return impl_->root->render(minja::Context::make(minja::Value(ctx)));
    } catch (const std::exception& e) {
        return make_error("chat template: {}", e.what());
    }
}

} // namespace am
