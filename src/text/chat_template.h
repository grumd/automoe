#pragma once

#include "base/result.h"
#include "gguf/gguf.h"
#include "text/tokenizer.h"

#include <memory>
#include <nlohmann/json.hpp>
#include <string>

namespace am {

// The Jinja chat template stored in the GGUF (tokenizer.chat_template), compiled once with minja.
class ChatTemplate {
public:
    // bos_token and eos_token for the template come from the tokenizer.
    static Result<ChatTemplate> from_gguf(const GgufModel& model, const Tokenizer& tokenizer);

    ChatTemplate(ChatTemplate&&) noexcept;
    ChatTemplate& operator=(ChatTemplate&&) noexcept;
    ~ChatTemplate();

    // Renders an OpenAI-style chat request: "messages", optional "tools" and "chat_template_kwargs". Messages
    // and tools are first normalized the way llama-server does it, so the prompt matches llama.cpp byte for
    // byte. Ordered JSON keeps the request's key order, which tool definitions render in. Bad requests and
    // template errors (raise_exception) come back as an Error.
    Result<std::string> apply(const nlohmann::ordered_json& body, bool add_generation_prompt) const;

private:
    struct Impl;
    explicit ChatTemplate(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace am
