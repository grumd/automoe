// The request normalization follows llama.cpp common/chat.cpp (common_chat_msgs_parse_oaicompat,
// common_chat_msg::to_json_oaicompat, common_chat_tools_*_oaicompat, the workarounds and
// common_chat_template_direct_apply_impl), commit c59af87cb, https://github.com/ggml-org/llama.cpp, MIT licence,
// Copyright (c) 2023-2026 The ggml authors. Rewritten to build the template context directly.
#include "text/chat_template.h"

#include "text/families/registry.h"

#include <algorithm>
#include <exception>
#include <minja/minja.hpp>

namespace am {

namespace {

using Json = nlohmann::ordered_json;

// Messages as llama-server hands them to a template: only the OpenAI keys, empty ones dropped, "developer"
// read as "system", content null or empty as "", text parts kept as parts, tool call arguments as objects.
// Precondition: `messages` was validated against the server's request schema.
Json normalize_messages(const Json& messages) {
    Json out = Json::array();
    for (const Json& m : messages) {
        const std::string role = m.at("role").get<std::string>();
        Json msg = {{"role", role == "developer" ? "system" : role}};
        Json content = "";
        if (const auto it = m.find("content"); it != m.end() && !it->is_null()) {
            if (it->is_string()) {
                if (!it->get_ref<const std::string&>().empty())
                    content = *it;
            } else if (std::ranges::any_of(*it, [](const Json& p) { return p.at("type") == "image_url"; })) {
                // A message with media is flattened to one string with llama.cpp's marker, joined like
                // common_chat_msg::to_json_oaicompat: a newline before a text part unless the previous part was a
                // marker, and no newline around markers. The Qwen4 template renders a typed image part as a single
                // <|image_pad|>; the server expands markers after rendering instead.
                std::string text;
                bool last_was_media = false;
                for (const Json& p : *it) {
                    if (p.at("type") == "image_url") {
                        text += kMediaMarker;
                        last_was_media = true;
                        continue;
                    }
                    if (!last_was_media && !text.empty())
                        text += '\n';
                    text += p.at("text").get_ref<const std::string&>();
                    last_was_media = false;
                }
                content = std::move(text);
            } else {
                Json parts = Json::array();
                for (const Json& p : *it)
                    parts.push_back({{"type", "text"}, {"text", p.at("text")}});
                if (!parts.empty())
                    content = std::move(parts);
            }
        }
        msg["content"] = std::move(content);
        for (const char* key : {"reasoning_content", "name", "tool_call_id"}) {
            if (const auto it = m.find(key); it != m.end() && !it->is_null()) {
                if (!it->get_ref<const std::string&>().empty())
                    msg[key] = *it;
            }
        }
        if (const auto it = m.find("tool_calls"); it != m.end() && !it->is_null()) {
            Json calls = Json::array();
            for (const Json& tc : *it) {
                const Json& fn = tc.at("function");
                const Json& args = fn.at("arguments");
                Json parsed = args.is_string() ? Json::parse(args.get_ref<const std::string&>()) : args;
                Json call = {{"type", "function"},
                             {"function", {{"name", fn.at("name")}, {"arguments", std::move(parsed)}}}};
                if (const auto id = tc.find("id"); id != tc.end() && !id->is_null())
                    if (!id->get_ref<const std::string&>().empty())
                        call["id"] = *id;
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
    Json out = Json::array();
    for (const Json& tool : tools) {
        const Json& fn = tool.at("function");
        const auto desc = fn.find("description");
        const auto params = fn.find("parameters");
        Json function = {{"name", fn.at("name")},
                         {"description", desc != fn.end() && !desc->is_null() ? *desc : Json("")},
                         {"parameters", params != fn.end() && !params->is_null() ? *params : Json::object()}};
        out.push_back({{"type", "function"}, {"function", std::move(function)}});
    }
    return out;
}

} // namespace

struct ChatTemplate::Impl {
    std::shared_ptr<minja::TemplateNode> root;
    std::string bos_token;
    std::string eos_token;
    std::string_view closed_turn;
    std::string_view model_turn;
    RequestPolicy request_policy = nullptr;
    bool strip_bos = false; // the tokenizer adds BOS itself, so the template's own is dropped (as llama.cpp does)
    bool strip_eos = false;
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
    impl->strip_bos = tokenizer.adds_bos();
    impl->strip_eos = tokenizer.adds_eos();
    impl->closed_turn = tokenizer.family().closed_turn;
    impl->model_turn = tokenizer.family().model_turn;
    impl->request_policy = tokenizer.family().request_policy;
    return ChatTemplate(std::move(impl));
}

Result<std::string> ChatTemplate::apply(const nlohmann::ordered_json& body, bool add_generation_prompt) const {
    try {
        nlohmann::ordered_json prepared = body;
        if (impl_->request_policy) {
            const Result<void> policy = impl_->request_policy(prepared);
            if (!policy)
                return policy.error();
        }
        // The context llama-server builds: thinking on by default, the request's chat_template_kwargs on top,
        // bos_token and eos_token always from the model. It passes the date too; the Qwen4 template reads none.
        Json ctx = {{"messages", normalize_messages(prepared.at("messages"))},
                    {"bos_token", impl_->bos_token},
                    {"eos_token", impl_->eos_token},
                    {"enable_thinking", true}};
        if (const auto it = prepared.find("tools"); it != prepared.end() && !it->is_null())
            if (Json tools = normalize_tools(*it); !tools.empty())
                ctx["tools"] = std::move(tools);
        if (const auto it = prepared.find("chat_template_kwargs"); it != prepared.end() && !it->is_null())
            for (const auto& [key, value] : it->items())
                ctx[key] = value;
        if (add_generation_prompt)
            ctx["add_generation_prompt"] = true;
        ctx["bos_token"] = impl_->bos_token;
        ctx["eos_token"] = impl_->eos_token;

        std::string prompt = impl_->root->render(minja::Context::make(minja::Value(ctx)));
        if (add_generation_prompt && !impl_->closed_turn.empty() && prompt.ends_with(impl_->closed_turn))
            prompt += impl_->model_turn;
        if (impl_->strip_bos && !impl_->bos_token.empty() && prompt.starts_with(impl_->bos_token))
            prompt.erase(0, impl_->bos_token.size());
        if (impl_->strip_eos && !impl_->eos_token.empty() && prompt.ends_with(impl_->eos_token))
            prompt.resize(prompt.size() - impl_->eos_token.size());
        return prompt;
    } catch (const std::exception& e) {
        return make_error("chat template: {}", e.what());
    }
}

} // namespace am
