#pragma once

#include "text/output_parser.h"

#include <memory>
#include <nlohmann/json.hpp>
#include <string_view>

namespace am {

// Parses Hy4.1-flash generated text: reasoning in <think:opensource>...</think:opensource> and XML tool calls in
// <tool_calls:opensource><tool_call:opensource>name<arg_key:opensource>k</arg_key:opensource>
// <arg_value:opensource>v</arg_value:opensource></tool_call:opensource></tool_calls:opensource> (standalone
// <tool_call:opensource> blocks are also tolerated).
//
// `reasoning_open`: the prompt ended inside <think:opensource>. `tools`: optional tool definitions whose JSON Schema
// guides string vs non-string argument typing; when omitted or unknown, valid JSON non-string values are parsed as
// JSON and everything else falls back to a string.
//
// Streaming re-parses the text so far with complete = false: any trailing proper prefix of a hy_v4 tag is held back,
// and tool calls are emitted atomically once closed so earlier outputs are always prefixes of later ones. When
// complete = true, incomplete or malformed fragments are flushed into content without dropping text.
ParsedMessage parse_hy_v4_output(std::string_view generated, bool reasoning_open, const nlohmann::ordered_json& tools,
                                 bool complete);

// Special tokens consumed by the Hy4.1-flash parser (all 10 <...:opensource> tags).
bool is_hy_v4_output_tag(std::string_view special_text);

std::unique_ptr<OutputParser> make_hy_v4_output_parser();

} // namespace am
