#include "text/output_parser.h"

#include "text/families/registry.h"

namespace am {

namespace {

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
    if (const TextFamily* family = find_text_family_by_arch(arch))
        return family->make_parser();
    return std::make_unique<PlainOutputParser>();
}

} // namespace am
