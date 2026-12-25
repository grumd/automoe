#include "text/families/hy_v4/hy_v4_output.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace am {

namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kThinkOpen = "<think:opensource>";
constexpr std::string_view kThinkClose = "</think:opensource>";
constexpr std::string_view kToolCallsOpen = "<tool_calls:opensource>";
constexpr std::string_view kToolCallsClose = "</tool_calls:opensource>";
constexpr std::string_view kToolCallOpen = "<tool_call:opensource>";
constexpr std::string_view kToolCallClose = "</tool_call:opensource>";
constexpr std::string_view kArgKeyOpen = "<arg_key:opensource>";
constexpr std::string_view kArgKeyClose = "</arg_key:opensource>";
constexpr std::string_view kArgValueOpen = "<arg_value:opensource>";
constexpr std::string_view kArgValueClose = "</arg_value:opensource>";

constexpr std::array<std::string_view, 10> kAllOutputTags = {
    kThinkOpen,     kThinkClose, kToolCallsOpen, kToolCallsClose, kToolCallOpen,
    kToolCallClose, kArgKeyOpen, kArgKeyClose,   kArgValueOpen,   kArgValueClose,
};

constexpr int kMaxSchemaDepth = 64;

// JSON value kinds allowed by a tool parameter schema.
enum : unsigned { kString = 1, kNumber = 2, kBool = 4, kNull = 8, kObject = 16, kArray = 32, kAny = 63 };

bool is_space(char c) {
    return std::isspace(static_cast<unsigned char>(c)) != 0;
}

std::string_view trim_view(std::string_view s) {
    while (!s.empty() && is_space(s.front()))
        s.remove_prefix(1);
    while (!s.empty() && is_space(s.back()))
        s.remove_suffix(1);
    return s;
}

std::string rtrim_copy(std::string_view s) {
    while (!s.empty() && is_space(s.back()))
        s.remove_suffix(1);
    return std::string(s);
}

unsigned kind_of(const Json& v) {
    if (v.is_null())
        return kNull;
    if (v.is_boolean())
        return kBool;
    if (v.is_number())
        return kNumber;
    if (v.is_string())
        return kString;
    return v.is_array() ? kArray : kObject;
}

bool has_properties(const Json& s) {
    return s.contains("properties") || (s.contains("additionalProperties") && s.at("additionalProperties") != true);
}

unsigned schema_kinds(const Json& s, const Json& root, int depth);

unsigned all_of_kinds(const Json& s, const Json& root, int depth) {
    unsigned kinds = kAny;
    for (const Json& child : s.at("allOf"))
        kinds &= schema_kinds(child, root, depth + 1);
    return kinds;
}

unsigned schema_kinds(const Json& s, const Json& root, int depth) {
    if (depth > kMaxSchemaDepth)
        return 0;
    if (!s.is_object())
        return kAny;
    if (s.contains("$ref")) {
        const Json& ref = s.at("$ref");
        if (!ref.is_string() || !ref.get_ref<const std::string&>().starts_with('#'))
            return kAny;
        try {
            const Json::json_pointer ptr(ref.get<std::string>().substr(1));
            return root.contains(ptr) ? schema_kinds(root.at(ptr), root, depth + 1) : kAny;
        } catch (const Json::exception&) {
            return kAny;
        }
    }
    for (const char* key : {"oneOf", "anyOf"}) {
        if (s.contains(key) && s.at(key).is_array()) {
            unsigned kinds = 0;
            for (const Json& child : s.at(key))
                kinds |= schema_kinds(child, root, depth + 1);
            return kinds;
        }
    }
    const Json type = s.value("type", Json());
    if (type.is_array()) {
        unsigned kinds = 0;
        for (const Json& t : type) {
            Json alt = s;
            alt["type"] = t;
            kinds |= schema_kinds(alt, root, depth + 1);
        }
        return kinds;
    }
    if (s.contains("const"))
        return kind_of(s.at("const"));
    if (s.contains("enum") && s.at("enum").is_array()) {
        unsigned kinds = 0;
        for (const Json& v : s.at("enum"))
            kinds |= kind_of(v);
        return kinds;
    }
    const bool has_all_of = s.contains("allOf") && s.at("allOf").is_array();
    if (!type.is_string()) {
        if (has_properties(s))
            return kObject;
        if (has_all_of)
            return all_of_kinds(s, root, depth);
        if (s.contains("items") || s.contains("prefixItems"))
            return kArray;
        for (const char* key : {"pattern", "minLength", "maxLength", "format"})
            if (s.contains(key))
                return kString;
        return kAny;
    }
    const std::string& name = type.get_ref<const std::string&>();
    if (name == "object")
        return !has_properties(s) && has_all_of ? all_of_kinds(s, root, depth) : kObject;
    if (name == "string")
        return has_all_of ? all_of_kinds(s, root, depth) : kString;
    if (name == "array")
        return kArray;
    if (name == "integer" || name == "number")
        return kNumber;
    if (name == "boolean")
        return kBool;
    if (name == "null")
        return kNull;
    return kAny;
}

using ParamSchemaMap = std::unordered_map<std::string, unsigned>;
using ToolSchemaMap = std::unordered_map<std::string, ParamSchemaMap>;

ToolSchemaMap build_tool_schemas(const Json& tools) {
    ToolSchemaMap out;
    if (!tools.is_array())
        return out;
    for (const Json& t : tools) {
        if (!t.is_object() || !t.contains("function") || !t.at("function").is_object())
            continue;
        const Json& fn = t.at("function");
        if (!fn.contains("name") || !fn.at("name").is_string())
            continue;
        const std::string tool_name = fn.at("name").get<std::string>();
        ParamSchemaMap params_map;
        const Json params = fn.value("parameters", Json());
        if (params.is_object() && params.contains("properties") && params.at("properties").is_object()) {
            for (const auto& [name, schema] : params.at("properties").items())
                params_map.emplace(name, schema_kinds(schema, params, 0));
        }
        out.emplace(tool_name, std::move(params_map));
    }
    return out;
}

std::optional<unsigned> lookup_param_kinds(const ToolSchemaMap& schemas, const std::string& tool_name,
                                           const std::string& arg_key) {
    const auto tool_it = schemas.find(tool_name);
    if (tool_it == schemas.end())
        return std::nullopt;
    const auto param_it = tool_it->second.find(arg_key);
    if (param_it == tool_it->second.end())
        return std::nullopt;
    return param_it->second;
}

Json typed_arg_value(std::string_view raw, std::optional<unsigned> kinds_opt) {
    if (kinds_opt.has_value()) {
        const unsigned kinds = *kinds_opt;
        // String-only schema: keep raw text verbatim as a JSON string.
        if (kinds == kString)
            return Json(std::string(raw));

        const std::string_view trimmed = trim_view(raw);
        if (!trimmed.empty()) {
            Json parsed = Json::parse(trimmed, nullptr, false);
            if (!parsed.is_discarded() && (kind_of(parsed) & kinds) != 0)
                return parsed;
        }
        return Json(std::string(raw));
    }

    // No schema: parse valid non-string JSON values (numbers, booleans, null, objects, arrays), else string.
    const std::string_view trimmed = trim_view(raw);
    if (!trimmed.empty()) {
        Json parsed = Json::parse(trimmed, nullptr, false);
        if (!parsed.is_discarded() && !parsed.is_string())
            return parsed;
    }
    return Json(std::string(raw));
}

struct TermMatch {
    size_t pos = std::string_view::npos;
    std::string_view term;
    bool partial = false;
};

constexpr std::array<std::string_view, 5> kContentTerms = {
    kThinkOpen, kThinkClose, kToolCallsOpen, kToolCallsClose, kToolCallOpen,
};
constexpr std::array<std::string_view, 4> kReasoningTerms = {
    kThinkOpen,
    kThinkClose,
    kToolCallsOpen,
    kToolCallOpen,
};
constexpr std::array<std::string_view, 3> kToolCallsTerms = {
    kToolCallOpen,
    kToolCallsClose,
    kThinkOpen,
};
constexpr std::array<std::string_view, 2> kToolNameTerms = {
    kArgKeyOpen,
    kToolCallClose,
};
constexpr std::array<std::string_view, 1> kArgKeyCloseTerms = {kArgKeyClose};
constexpr std::array<std::string_view, 1> kArgValueOpenTerms = {kArgValueOpen};
constexpr std::array<std::string_view, 1> kArgValueCloseTerms = {kArgValueClose};

// Earliest full terminal at or after `from`; while streaming, a trailing proper prefix of any terminal stops the scan
// so a forming tag is never emitted as text.
TermMatch next_terminal(std::string_view s, size_t from, std::span<const std::string_view> terms, bool complete) {
    TermMatch out;
    for (std::string_view term : terms) {
        const size_t p = s.find(term, from);
        if (p != std::string_view::npos && p < out.pos) {
            out.pos = p;
            out.term = term;
            out.partial = false;
        }
    }
    if (complete || from >= s.size())
        return out;
    for (std::string_view term : terms) {
        const size_t max_k = std::min(term.size() - 1, s.size() - from);
        for (size_t k = max_k; k >= 1; --k) {
            const size_t start = s.size() - k;
            if (s.substr(start, k) == term.substr(0, k)) {
                if (start < out.pos) {
                    out.pos = start;
                    out.term = {};
                    out.partial = true;
                }
                break;
            }
        }
    }
    return out;
}

// Parse one <tool_call:opensource>...</tool_call:opensource> body starting just after kToolCallOpen.
// Returns true if a complete call was parsed and `pos` advanced past kToolCallClose.
// If incomplete while `!complete`, leaves `pos` unchanged and returns false (caller stops scanning).
// If `complete` and malformed/unclosed, sets `pos` to `generated.size()` and appends the raw fragment to `content`.
bool parse_one_tool_call(std::string_view generated, size_t call_tag_start, size_t body_start,
                         const ToolSchemaMap& schemas, bool complete, std::vector<ToolCall>& calls,
                         std::string& content, size_t& next_pos) {
    const size_t n = generated.size();
    const TermMatch name_end = next_terminal(generated, body_start, kToolNameTerms, complete);
    if (name_end.pos == std::string_view::npos || name_end.partial) {
        if (complete) {
            content.append(generated.substr(call_tag_start));
            next_pos = n;
        }
        return false;
    }

    const std::string tool_name(trim_view(generated.substr(body_start, name_end.pos - body_start)));
    if (tool_name.empty()) {
        if (complete) {
            const size_t end_tag = generated.find(kToolCallClose, name_end.pos);
            if (end_tag != std::string_view::npos) {
                const size_t after = end_tag + kToolCallClose.size();
                content.append(generated.substr(call_tag_start, after - call_tag_start));
                next_pos = after;
                return true;
            }
            content.append(generated.substr(call_tag_start));
            next_pos = n;
        }
        return false;
    }

    Json args = Json::object();
    size_t p = name_end.pos;
    if (name_end.term == kToolCallClose) {
        next_pos = p + kToolCallClose.size();
        calls.push_back({.id = {}, .name = tool_name, .arguments_json = args.dump()});
        return true;
    }

    // Consume zero or more <arg_key:opensource>k</arg_key:opensource><arg_value:opensource>v</arg_value:opensource>
    // pairs, followed by </tool_call:opensource>.
    for (;;) {
        if (!generated.substr(p).starts_with(kArgKeyOpen))
            break;
        p += kArgKeyOpen.size();
        const TermMatch key_end = next_terminal(generated, p, kArgKeyCloseTerms, complete);
        if (key_end.pos == std::string_view::npos || key_end.partial) {
            if (complete) {
                content.append(generated.substr(call_tag_start));
                next_pos = n;
            }
            return false;
        }
        const std::string arg_key(trim_view(generated.substr(p, key_end.pos - p)));
        p = key_end.pos + kArgKeyClose.size();

        while (p < n && is_space(generated[p]))
            ++p;
        if (p >= n) {
            if (complete) {
                content.append(generated.substr(call_tag_start));
                next_pos = n;
            }
            return false;
        }

        const TermMatch val_open = next_terminal(generated, p, kArgValueOpenTerms, complete);
        if (val_open.partial || (val_open.pos == std::string_view::npos && !complete)) {
            // Check whether the remaining bytes could still be kArgValueOpen.
            if (!complete)
                return false;
        }
        if (val_open.pos != p || val_open.partial) {
            if (complete) {
                content.append(generated.substr(call_tag_start));
                next_pos = n;
            }
            return false;
        }
        p += kArgValueOpen.size();

        const TermMatch val_end = next_terminal(generated, p, kArgValueCloseTerms, complete);
        if (val_end.pos == std::string_view::npos || val_end.partial) {
            if (complete) {
                content.append(generated.substr(call_tag_start));
                next_pos = n;
            }
            return false;
        }
        const std::string_view raw_val = generated.substr(p, val_end.pos - p);
        p = val_end.pos + kArgValueClose.size();

        if (!arg_key.empty())
            args[arg_key] = typed_arg_value(raw_val, lookup_param_kinds(schemas, tool_name, arg_key));

        while (p < n && is_space(generated[p]))
            ++p;
        if (p >= n) {
            if (complete) {
                content.append(generated.substr(call_tag_start));
                next_pos = n;
            }
            return false;
        }

        // Next must be either another <arg_key:opensource> or </tool_call:opensource>.
        const TermMatch next = next_terminal(generated, p, kToolNameTerms, complete);
        if (next.partial && next.pos == p)
            return false;
        if (next.pos != p) {
            if (complete) {
                content.append(generated.substr(call_tag_start));
                next_pos = n;
            }
            return false;
        }
        if (next.term == kToolCallClose) {
            next_pos = p + kToolCallClose.size();
            calls.push_back({.id = {}, .name = tool_name, .arguments_json = args.dump()});
            return true;
        }
        // Otherwise next.term == kArgKeyOpen; continue loop.
    }

    if (complete) {
        content.append(generated.substr(call_tag_start));
        next_pos = n;
    }
    return false;
}

class HyV4OutputParser final : public OutputParser {
public:
    ParsedOutput parse(std::string_view generated, bool reasoning_open, const nlohmann::ordered_json& tools,
                       bool complete) const override {
        return parse_hy_v4_output(generated, reasoning_open, tools, complete);
    }

    bool has_reasoning() const override { return true; }

    bool reasoning_open_from_prompt(std::string_view prompt_text) const override {
        while (!prompt_text.empty() && is_space(prompt_text.back()))
            prompt_text.remove_suffix(1);
        return prompt_text.ends_with(kThinkOpen);
    }

    bool is_output_tag(std::string_view special_text) const override { return is_hy_v4_output_tag(special_text); }
};

} // namespace

ParsedMessage parse_hy_v4_output(std::string_view generated, bool reasoning_open, const nlohmann::ordered_json& tools,
                                 bool complete) {
    const ToolSchemaMap schemas = build_tool_schemas(tools);
    enum class State { Content, Reasoning, ToolCalls };
    State state = reasoning_open ? State::Reasoning : State::Content;
    std::string reasoning;
    std::string content;
    std::vector<ToolCall> calls;
    size_t pos = 0;
    const size_t n = generated.size();

    while (pos < n) {
        if (state == State::Content) {
            const TermMatch m = next_terminal(generated, pos, kContentTerms, complete);
            const size_t end = m.pos == std::string_view::npos ? n : m.pos;
            if (end > pos)
                content.append(generated.substr(pos, end - pos));
            if (m.pos == std::string_view::npos || m.partial)
                break;
            if (m.term == kThinkOpen) {
                pos = m.pos + m.term.size();
                state = State::Reasoning;
            } else if (m.term == kToolCallsOpen) {
                pos = m.pos + m.term.size();
                state = State::ToolCalls;
            } else if (m.term == kToolCallOpen) {
                size_t next_pos = pos;
                if (!parse_one_tool_call(generated, m.pos, m.pos + m.term.size(), schemas, complete, calls, content,
                                         next_pos)) {
                    break;
                }
                pos = next_pos;
            } else {
                // Stray </think:opensource> or </tool_calls:opensource> in content is absorbed.
                pos = m.pos + m.term.size();
            }
            continue;
        }

        if (state == State::Reasoning) {
            const TermMatch m = next_terminal(generated, pos, kReasoningTerms, complete);
            const size_t end = m.pos == std::string_view::npos ? n : m.pos;
            if (end > pos)
                reasoning.append(generated.substr(pos, end - pos));
            if (m.pos == std::string_view::npos || m.partial)
                break;
            if (m.term == kThinkOpen) {
                pos = m.pos + m.term.size(); // absorb duplicate opener
            } else if (m.term == kThinkClose) {
                pos = m.pos + m.term.size();
                state = State::Content;
            } else if (m.term == kToolCallsOpen) {
                pos = m.pos + m.term.size();
                state = State::ToolCalls;
            } else {
                // Standalone <tool_call:opensource> closes reasoning and starts a call.
                size_t next_pos = pos;
                if (!parse_one_tool_call(generated, m.pos, m.pos + m.term.size(), schemas, complete, calls, content,
                                         next_pos)) {
                    break;
                }
                pos = next_pos;
                state = State::Content;
            }
            continue;
        }

        // State::ToolCalls
        const TermMatch m = next_terminal(generated, pos, kToolCallsTerms, complete);
        if (m.pos == std::string_view::npos || m.partial) {
            if (complete) {
                const std::string_view tail = generated.substr(pos);
                if (!trim_view(tail).empty())
                    content.append(tail);
            }
            break;
        }
        const std::string_view between = generated.substr(pos, m.pos - pos);
        if (!trim_view(between).empty())
            content.append(between);
        if (m.term == kToolCallOpen) {
            size_t next_pos = pos;
            if (!parse_one_tool_call(generated, m.pos, m.pos + m.term.size(), schemas, complete, calls, content,
                                     next_pos)) {
                break;
            }
            pos = next_pos;
        } else if (m.term == kToolCallsClose) {
            pos = m.pos + m.term.size();
            state = State::Content;
        } else {
            pos = m.pos + m.term.size();
            state = State::Reasoning;
        }
    }

    reasoning = rtrim_copy(reasoning);
    return ParsedMessage{
        .reasoning = std::move(reasoning), .content = std::move(content), .tool_calls = std::move(calls)};
}

bool is_hy_v4_output_tag(std::string_view special_text) {
    return std::ranges::find(kAllOutputTags, special_text) != kAllOutputTags.end();
}

std::unique_ptr<OutputParser> make_hy_v4_output_parser() {
    return std::make_unique<HyV4OutputParser>();
}

} // namespace am
