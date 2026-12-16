#pragma once

#include "text/output_parser.h"

#include <memory>

#include <nlohmann/json.hpp>
#include <string_view>

namespace am {

// Parses what the model generated after the generation prompt: reasoning (<think>...</think>) and Qwen3-Coder XML
// tool calls, the format of the qwen4exp templates, as llama.cpp's qwen3-coder parser does. `reasoning_open`: the
// prompt ended inside <think>. `tools`: the request's tool definitions (null or empty: no tool calls are parsed);
// parameter values are typed by their JSON schema.
//
// Streaming re-parses the text so far with complete = false: a tag that may still be forming is held back, and every
// field of a later parse extends the earlier one. complete = true parses the final text, holding nothing back.
ParsedMessage parse_qwen_output(std::string_view generated, bool reasoning_open, const nlohmann::ordered_json& tools,
                                bool complete);

// Special tokens whose text the parser reads (<think>, <tool_call>, ...). llama-server renders only these specials
// into the generated text, so the server drops the text of every other special token.
bool is_qwen_output_tag(std::string_view special_text);

std::unique_ptr<OutputParser> make_qwen_output_parser();

} // namespace am
