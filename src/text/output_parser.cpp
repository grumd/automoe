#include "text/output_parser.h"

#include "text/qwen_output.h"

namespace am {

namespace {

class QwenOutputParser final : public OutputParser {
public:
    ParsedOutput parse(std::string_view generated, bool reasoning_open, const nlohmann::ordered_json& tools,
                       bool complete) const override {
        return parse_qwen_output(generated, reasoning_open, tools, complete);
    }

    bool has_reasoning() const override { return true; }

    bool reasoning_open_from_prompt(std::string_view prompt_text) const override {
        return prompt_text.ends_with("<think>");
    }

    bool is_output_tag(std::string_view special_text) const override { return is_qwen_output_tag(special_text); }
};

class PlainOutputParser final : public OutputParser {
public:
    ParsedOutput parse(std::string_view generated, bool /*reasoning_open*/, const nlohmann::ordered_json& /*tools*/,
                       bool /*complete*/) const override {
        return ParsedOutput{.reasoning = {}, .content = std::string(generated), .tool_calls = {}};
    }

    bool has_reasoning() const override { return false; }

    bool reasoning_open_from_prompt(std::string_view /*prompt_text*/) const override { return false; }

    bool is_output_tag(std::string_view /*special_text*/) const override { return false; }
};

} // namespace

std::unique_ptr<OutputParser> make_output_parser(std::string_view arch) {
    if (arch.starts_with("qwen"))
        return std::make_unique<QwenOutputParser>();
    return std::make_unique<PlainOutputParser>();
}

} // namespace am
