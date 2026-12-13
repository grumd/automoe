#pragma once

#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace am {

struct ToolCall {
    std::string id; // set by the server, stable for the life of a response
    std::string name;
    std::string arguments_json; // a JSON object once the call is complete; a prefix of one while it streams
};

struct ParsedOutput {
    std::string reasoning;
    std::string content;
    std::vector<ToolCall> tool_calls;
};

using ParsedMessage = ParsedOutput;

// Model-agnostic interface for parsing generated assistant text into reasoning, content and tool calls.
class OutputParser {
public:
    virtual ~OutputParser() = default;

    virtual ParsedOutput parse(std::string_view generated, bool reasoning_open, const nlohmann::ordered_json& tools,
                               bool complete) const = 0;

    ParsedOutput parse(std::string_view generated, bool reasoning_open) const {
        return parse(generated, reasoning_open, nlohmann::ordered_json{}, true);
    }

    virtual bool has_reasoning() const = 0;
    // Whether the rendered prompt ended inside a reasoning block (e.g. "<think>").
    virtual bool reasoning_open_from_prompt(std::string_view prompt_text) const = 0;
    // Special tokens whose text this parser consumes (llama-server renders only these specials into generated text).
    virtual bool is_output_tag(std::string_view special_text) const = 0;
};

// Selects an OutputParser by model architecture (e.g. "qwen4exp" -> QwenOutputParser; unknown -> plain text parser).
std::unique_ptr<OutputParser> make_output_parser(std::string_view arch);

} // namespace am
