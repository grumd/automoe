#pragma once

#include "text/output_parser.h"

#include <memory>
#include <nlohmann/json.hpp>
#include <string_view>

namespace am {

// Parses what the model generated after the generation prompt: reasoning in <|channel>thought ... <channel|> and
// tool calls <|tool_call>call:NAME{key:value,...}<tool_call|> with Gemma's argument syntax (strings in <|"|>
// quotes), as llama.cpp's gemma4 parser does. `reasoning_open`: the prompt ended inside the thought channel. `tools`:
// the request's tool definitions (null or empty: no tool calls are parsed); arguments must follow each tool's
// parameter schema, with its properties in case-insensitive name order, as the template renders them.
//
// Re-parsing the text so far gives a prefix-extending message at any split, as in llama.cpp's streaming: a tool call
// shows once its name and the opening brace are in, with the arguments written so far as a prefix of the JSON object.
// `complete` changes only text that fits no message (a channel that is not a thought channel): while streaming it
// gives an empty message; as a finished reply, which llama.cpp rejects, it comes back as content. A reply that ends
// inside a call is parsed the same lenient way either way and keeps the call as far as it got.
ParsedMessage parse_gemma_output(std::string_view generated, bool reasoning_open, const nlohmann::ordered_json& tools,
                                 bool complete);

// Special tokens whose text the parser reads. llama-server renders only these specials (its preserved tokens, and
// <|"|> which is a user-defined token) into the generated text.
bool is_gemma_output_tag(std::string_view special_text);

std::unique_ptr<OutputParser> make_gemma_output_parser();

} // namespace am
