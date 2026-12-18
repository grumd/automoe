#pragma once

#include "text/output_parser.h"

#include <memory>
#include <nlohmann/json.hpp>
#include <string_view>

namespace am {

// Parses what the model generated after the generation prompt: reasoning in [THINK]...[/THINK] (or ended
// implicitly by a tool call) and Mistral tool calls [TOOL_CALLS]name[ARGS]{json}, as Mistral's reference vLLM
// parser does. `reasoning_open`: the prompt ended inside a [THINK]. `tools`: the request's tool definitions (null
// or empty: no tool calls are parsed). Tool names are not schema-validated; arguments are the first complete JSON
// value after the name, as Mistral's parser extracts them.
//
// Streaming re-parses the text so far with complete = false: a tag that may still be forming is held back, and
// every field of a later parse extends the earlier one. complete = true parses the final text, holding nothing
// back.
ParsedMessage parse_nemochonk_output(std::string_view generated, bool reasoning_open,
                                     const nlohmann::ordered_json& tools, bool complete);

// Special tokens whose text the parser reads ([THINK], [/THINK], [TOOL_CALLS], [ARGS]). llama-server renders
// only these specials into the generated text, so the server drops the text of every other special token.
bool is_nemochonk_output_tag(std::string_view special_text);

std::unique_ptr<OutputParser> make_nemochonk_output_parser();

} // namespace am
