// The output format and its edge cases follow llama.cpp common/parsers/qwen3-coder.cpp and the mapper in
// common/chat-peg-parser.cpp, commit c59af87cb, https://github.com/ggml-org/llama.cpp, MIT licence, Copyright (c)
// 2023-2026 The ggml authors. Rewritten as a hand-written parser for this one format (no PEG framework).
#include "text/families/qwen/qwen_output.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <span>

namespace am {

namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kParamClose = "\n</parameter>\n";
constexpr int kMaxDepth = 64; // JSON nesting and $ref hops

// The JSON value kinds a parameter's schema allows. Integer and number parse alike.
enum : unsigned { kString = 1, kNumber = 2, kBool = 4, kNull = 8, kObject = 16, kArray = 32, kAny = 63 };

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

unsigned all_of(const Json& s, const Json& root, int depth) {
    unsigned kinds = kAny;
    for (const Json& child : s.at("allOf"))
        kinds &= schema_kinds(child, root, depth + 1);
    return kinds;
}

// The kinds of value a JSON schema allows, as llama.cpp's common_chat_schema::value_types() reads them.
unsigned schema_kinds(const Json& s, const Json& root, int depth) {
    if (depth > kMaxDepth)
        return 0; // a $ref cycle contributes no kind
    if (!s.is_object())
        return kAny;
    if (s.contains("$ref")) {
        const Json& ref = s.at("$ref");
        if (!ref.is_string() || !ref.get_ref<const std::string&>().starts_with("#"))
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
            return all_of(s, root, depth);
        if (s.contains("items") || s.contains("prefixItems"))
            return kArray;
        for (const char* key : {"pattern", "minLength", "maxLength", "format"})
            if (s.contains(key))
                return kString;
        return kAny;
    }
    const std::string& name = type.get_ref<const std::string&>();
    if (name == "object")
        return !has_properties(s) && has_all_of ? all_of(s, root, depth) : kObject;
    if (name == "string")
        return has_all_of ? all_of(s, root, depth) : kString;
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

struct Param {
    std::string name;
    unsigned kinds = kAny;
};

struct Tool {
    std::string name;
    std::vector<Param> required; // any order, each once, before the optional ones
    std::vector<Param> optional; // any order, any number of times
};

// The tools' functions with their parameters: the properties of an object schema, as llama.cpp's foreach_parameter.
// Precondition: `tools` is null or validated against the server's request schema; each tool's own
// `parameters` JSON Schema is arbitrary client input and is still read defensively.
std::vector<Tool> read_tools(const Json& tools) {
    std::vector<Tool> out;
    if (!tools.is_array())
        return out;
    for (const Json& t : tools) {
        const Json& fn = t.at("function");
        Tool tool{.name = fn.at("name").get<std::string>(), .required = {}, .optional = {}};
        Json params = fn.value("parameters", Json());
        if (params.is_null() || (params.is_object() && params.empty()))
            params = {{"type", "object"}, {"properties", Json::object()}};
        // Only an object schema has parameters; one behind $ref, anyOf, const or enum doesn't.
        const bool object =
            params.is_object() && !params.contains("$ref") && !params.contains("oneOf") && !params.contains("anyOf") &&
            !params.contains("const") && !params.contains("enum") &&
            (params.value("type", Json()) == "object" ? has_properties(params) || !params.contains("allOf")
                                                      : !params.contains("type") && has_properties(params));
        if (object && params.contains("properties") && params.at("properties").is_object()) {
            std::vector<std::string> required;
            if (params.contains("required") && params.at("required").is_array())
                for (const Json& r : params.at("required"))
                    if (r.is_string())
                        required.push_back(r.get<std::string>());
            for (const auto& [name, schema] : params.at("properties").items()) {
                Param p{.name = name, .kinds = schema_kinds(schema, params, 0)};
                const bool req = std::ranges::find(required, name) != required.end();
                (req ? tool.required : tool.optional).push_back(std::move(p));
            }
        }
        out.push_back(std::move(tool));
    }
    return out;
}

bool is_space(char c) {
    return std::isspace(static_cast<unsigned char>(c)) != 0;
}

std::string_view trim_trailing(std::string_view s) {
    while (!s.empty() && is_space(s.back()))
        s.remove_suffix(1);
    return s;
}

// A JSON string's text without its quotes.
std::string escape_json(std::string_view s) {
    const std::string quoted = Json(std::string(s)).dump(-1, ' ', false, Json::error_handler_t::replace);
    return quoted.substr(1, quoted.size() - 2);
}

// llama.cpp's normalize_quotes_to_json on a value its JSON grammar accepted: raw control characters inside strings
// become escapes; everything else is already JSON.
std::string normalize_json(std::string_view raw) {
    std::string out;
    bool in_string = false;
    for (size_t i = 0; i < raw.size(); ++i) {
        const char c = raw[i];
        if (in_string && c == '\\' && i + 1 < raw.size()) {
            out += c;
            out += raw[++i];
        } else if (in_string && static_cast<unsigned char>(c) < 0x20) {
            out += escape_json(std::string_view(&raw[i], 1));
        } else {
            in_string = in_string != (c == '"');
            out += c;
        }
    }
    return out;
}

// Unclosed '{' outside strings (llama.cpp's json_brace_depth): the closing braces a finished call gets.
int brace_depth(std::string_view s) {
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (char c : s) {
        if (escaped) {
            escaped = false;
        } else if (c == '\\' && in_string) {
            escaped = true;
        } else if (c == '"') {
            in_string = !in_string;
        } else if (!in_string) {
            depth += c == '{' ? 1 : c == '}' ? -1 : 0;
        }
    }
    return depth;
}

// Each step either matched (end is past it), needs more input (the text ran out inside it; end is where the matched
// part stops), or failed.
enum class St { Ok, More, Fail };
struct Step {
    St st;
    size_t end = 0;
};

class Parser {
public:
    Parser(std::string_view s, bool complete) : s_(s), complete_(complete) {}

    size_t skip_space(size_t p) const {
        while (p < s_.size() && is_space(s_[p]))
            ++p;
        return p;
    }

    bool starts(size_t p, std::string_view lit) const { return s_.substr(std::min(p, s_.size())).starts_with(lit); }

    Step literal(size_t p, std::string_view lit) const {
        for (size_t i = 0; i < lit.size(); ++i) {
            if (p + i >= s_.size())
                return {St::More, s_.size()};
            if (s_[p + i] != lit[i])
                return {St::Fail};
        }
        return {St::Ok, p + lit.size()};
    }

    // Text up to the first delimiter. Unless complete, a delimiter that may still form at the end of the text stops
    // it too (the tail is held back). With neither, the text runs to the end and needs more.
    Step until(size_t p, std::span<const std::string_view> delims) const {
        size_t stop = std::string_view::npos;
        for (std::string_view d : delims)
            stop = std::min(stop, s_.find(d, p));
        if (!complete_) {
            for (std::string_view d : delims) {
                const size_t from = std::max(p, s_.size() >= d.size() ? s_.size() - d.size() + 1 : 0);
                for (size_t q = from; q < s_.size() && q < stop; ++q)
                    if (d.starts_with(s_.substr(q)))
                        stop = q;
            }
        }
        return stop == std::string_view::npos ? Step{St::More, s_.size()} : Step{St::Ok, stop};
    }

    std::string_view text(size_t from, size_t to) const { return s_.substr(from, to - from); }
    size_t size() const { return s_.size(); }

    // One JSON value of the allowed kinds, as llama.cpp's PEG JSON grammar reads it: no surrounding whitespace, and
    // strings may hold raw control characters.
    Step json(size_t p, unsigned kinds, int depth = 0) const {
        if (depth > kMaxDepth)
            return {St::Fail};
        const std::array<std::pair<unsigned, Step (Parser::*)(size_t, int) const>, 6> alternatives{{
            {kObject, &Parser::json_object},
            {kArray, &Parser::json_array},
            {kString, &Parser::json_string},
            {kNumber, &Parser::json_number},
            {kBool, &Parser::json_bool},
            {kNull, &Parser::json_null},
        }};
        for (const auto& [kind, scan] : alternatives) {
            if ((kinds & kind) == 0)
                continue;
            if (const Step r = (this->*scan)(p, depth); r.st != St::Fail)
                return r;
        }
        return {St::Fail};
    }

private:
    Step json_string(size_t p, int /*depth*/) const {
        const Step open = literal(p, "\"");
        if (open.st != St::Ok)
            return open;
        size_t q = open.end;
        while (q < s_.size()) {
            const char c = s_[q];
            if (c == '"')
                return {St::Ok, q + 1};
            if (c != '\\') {
                ++q;
                continue;
            }
            // An escape cut off by the end of the text is left out of the value until it completes.
            if (q + 1 >= s_.size())
                return {St::More, q};
            const char e = s_[q + 1];
            if (std::string_view("\"\\/bfnrt").find(e) != std::string_view::npos) {
                q += 2;
            } else if (e == 'u') {
                for (size_t i = q + 2; i < q + 6; ++i) {
                    if (i >= s_.size())
                        return {St::More, q};
                    if (!std::isxdigit(static_cast<unsigned char>(s_[i])))
                        return {St::Fail};
                }
                q += 6;
            } else {
                return {St::Fail};
            }
        }
        return {St::More, s_.size()};
    }

    // -?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)?, then a character that can't continue a number.
    Step json_number(size_t p, int /*depth*/) const {
        const auto digit = [&](size_t i) { return i < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i])); };
        size_t q = p;
        if (q < s_.size() && s_[q] == '-')
            ++q;
        if (q >= s_.size())
            return {St::More, s_.size()};
        if (s_[q] == '0') {
            ++q;
        } else if (digit(q)) {
            while (digit(q))
                ++q;
        } else {
            return {St::Fail};
        }
        if (q < s_.size() && s_[q] == '.') {
            if (q + 1 >= s_.size())
                return {St::More, s_.size()};
            if (digit(q + 1)) {
                q += 2;
                while (digit(q))
                    ++q;
            }
        }
        if (q < s_.size() && (s_[q] == 'e' || s_[q] == 'E')) {
            size_t k = q + 1;
            if (k < s_.size() && (s_[k] == '+' || s_[k] == '-'))
                ++k;
            if (k >= s_.size())
                return {St::More, s_.size()};
            if (digit(k)) {
                while (digit(k))
                    ++k;
                q = k;
            }
        }
        if (q >= s_.size())
            return {St::More, s_.size()};
        if (std::string_view("0123456789.eE+-").find(s_[q]) != std::string_view::npos)
            return {St::Fail};
        return {St::Ok, q};
    }

    Step json_bool(size_t p, int /*depth*/) const {
        const Step t = literal(p, "true");
        return t.st != St::Fail ? t : literal(p, "false");
    }

    Step json_null(size_t p, int /*depth*/) const { return literal(p, "null"); }

    Step json_member(size_t p, int depth) const {
        Step r = json_string(p, depth);
        if (r.st != St::Ok)
            return r;
        r = literal(skip_space(r.end), ":");
        if (r.st != St::Ok)
            return r;
        return json(skip_space(r.end), kAny, depth + 1);
    }

    // open ws (close | item (ws "," ws item)* ws close)
    Step json_list(size_t p, int depth, char open, char close, Step (Parser::*item)(size_t, int) const) const {
        Step r = literal(p, std::string_view(&open, 1));
        if (r.st != St::Ok)
            return r;
        size_t q = skip_space(r.end);
        r = literal(q, std::string_view(&close, 1));
        if (r.st != St::Fail)
            return r;
        r = (this->*item)(q, depth);
        if (r.st != St::Ok)
            return r;
        q = r.end;
        while (q < s_.size()) {
            Step comma = literal(skip_space(q), ",");
            if (comma.st == St::Fail)
                break;
            if (comma.st == St::More)
                return comma;
            const Step next = (this->*item)(skip_space(comma.end), depth);
            if (next.st == St::Fail)
                break;
            if (next.st == St::More)
                return next;
            q = next.end;
        }
        return literal(skip_space(q), std::string_view(&close, 1));
    }

    Step json_object(size_t p, int depth) const { return json_list(p, depth, '{', '}', &Parser::json_member); }

    Step json_array(size_t p, int depth) const { return json_list(p, depth, '[', ']', &Parser::json_element); }

    Step json_element(size_t p, int depth) const { return json(p, kAny, depth + 1); }

    std::string_view s_;
    bool complete_;
};

// One <parameter=NAME>\nVALUE\n</parameter>\n. On Ok and More it appends the argument (as far as it got) to `args`;
// on Fail it leaves `args` alone.
St parse_arg(const Parser& P, size_t p, const Param& param, std::string& args, int& n_args, size_t& end) {
    const Step open = P.literal(p, "<parameter=" + param.name + ">\n");
    if (open.st != St::Ok)
        return open.st;
    std::string_view name = param.name;
    if (!name.empty() && is_space(name.front()))
        name.remove_prefix(1);
    const std::string key =
        (n_args > 0 ? "," : "") +
        Json(std::string(trim_trailing(name))).dump(-1, ' ', false, Json::error_handler_t::replace) + ":";
    p = open.end;

    if ((param.kinds & kString) == 0) {
        // Not a string: any JSON value, shown as it streams.
        const Step v = P.json(p, kAny);
        const Step close = v.st == St::Ok ? P.literal(v.end, kParamClose) : v;
        if (close.st == St::Fail)
            return St::Fail;
        args += key + normalize_json(P.text(p, v.end));
        ++n_args;
        end = close.end;
        return close.st;
    }
    if (param.kinds != kString) {
        // A string or other kinds: a JSON value of those kinds that fills the parameter, shown only once complete
        // (llama.cpp's atomic choice), else the text as a string.
        const Step v = P.json(p, param.kinds & ~kString);
        const Step close = v.st == St::Ok ? P.literal(v.end, kParamClose) : v;
        if (close.st != St::Fail) {
            args += key + (close.st == St::Ok ? normalize_json(P.text(p, v.end)) : "");
            ++n_args;
            end = close.end;
            return close.st;
        }
    }
    const Step v = P.until(p, std::span(&kParamClose, 1));
    args += key + "\"" + escape_json(P.text(p, v.end));
    ++n_args;
    if (v.st == St::More)
        return St::More;
    const Step close = P.literal(v.end, kParamClose);
    if (close.st != St::Ok)
        return close.st; // a delimiter still forming at the end
    args += "\"";
    end = close.end;
    return St::Ok;
}

// The first of `params` whose argument parses at p (llama.cpp's ordered choice).
St parse_one_of(const Parser& P, size_t p, std::span<const Param> params, std::vector<bool>* used, std::string& args,
                int& n_args, size_t& end) {
    for (size_t i = 0; i < params.size(); ++i) {
        if (used && (*used)[i])
            continue;
        const St st = parse_arg(P, p, params[i], args, n_args, end);
        if (st == St::Fail)
            continue;
        if (used && st == St::Ok)
            (*used)[i] = true;
        return st;
    }
    return St::Fail;
}

// After <function=NAME>: \n, the required arguments in any order (in schema order past 6, as llama.cpp's permute),
// any optional ones, then </function>\n.
St parse_body(const Parser& P, size_t p, const Tool& tool, ToolCall& call, size_t& end) {
    const Step nl = P.literal(p, "\n");
    if (nl.st != St::Ok)
        return nl.st;
    p = nl.end;
    int n_args = 0;
    if (tool.required.size() > 6) {
        for (const Param& param : tool.required)
            if (const St st = parse_arg(P, p, param, call.arguments_json, n_args, p); st != St::Ok)
                return st;
    } else {
        std::vector<bool> used(tool.required.size(), false);
        for (size_t n = 0; n < tool.required.size(); ++n)
            if (const St st = parse_one_of(P, p, tool.required, &used, call.arguments_json, n_args, p); st != St::Ok)
                return st;
    }
    while (p < P.size()) {
        const St st = parse_one_of(P, p, tool.optional, nullptr, call.arguments_json, n_args, p);
        if (st == St::Fail)
            break;
        if (st == St::More)
            return St::More;
    }
    const Step close = P.literal(p, "</function>\n");
    if (close.st != St::Ok)
        return close.st;
    call.arguments_json.append(size_t(std::max(0, brace_depth(call.arguments_json))), '}');
    end = close.end;
    return St::Ok;
}

// After <tool_call>: \n<function=NAME>, the body, </tool_call> and whitespace. A call shows from the moment its
// name is complete; a call that fails is dropped.
St parse_call(const Parser& P, size_t p, std::span<const Tool> tools, std::vector<ToolCall>& calls, size_t& end) {
    const Step nl = P.literal(p, "\n");
    if (nl.st != St::Ok)
        return nl.st;
    for (const Tool& tool : tools) {
        const Step open = P.literal(nl.end, "<function=" + tool.name + ">");
        if (open.st == St::Fail)
            continue;
        if (open.st == St::More)
            return St::More;
        ToolCall call{.id = {}, .name = std::string(trim_trailing(tool.name)), .arguments_json = "{"};
        size_t q = 0;
        const St st = parse_body(P, open.end, tool, call, q);
        if (st == St::Fail)
            continue;
        if (st == St::More) {
            calls.push_back(std::move(call));
            return St::More;
        }
        const Step close = P.literal(q, "</tool_call>");
        if (close.st == St::Fail)
            return St::Fail;
        calls.push_back(std::move(call));
        end = P.skip_space(close.end);
        return close.st;
    }
    return St::Fail;
}

} // namespace

ParsedMessage parse_qwen_output(std::string_view generated, bool reasoning_open, const nlohmann::ordered_json& tools,
                                bool complete) {
    const Parser P(generated, complete);
    ParsedMessage m;
    const auto done = [&] {
        if (std::ranges::all_of(m.reasoning, is_space))
            m.reasoning.clear();
        return m;
    };
    size_t p = 0;
    if (reasoning_open) {
        // The newline before </think> is not part of the reasoning; <tool_call> also ends it.
        constexpr std::array<std::string_view, 3> ends = {"\n</think>", "</think>", "<tool_call>"};
        p = P.skip_space(0);
        const Step r = P.until(p, ends);
        m.reasoning = P.text(p, r.end);
        if (r.st == St::More)
            return done();
        if (P.starts(r.end, ends[0]))
            p = r.end + ends[0].size();
        else if (P.starts(r.end, ends[1]))
            p = r.end + ends[1].size();
        else if (P.starts(r.end, ends[2]))
            p = r.end;
        else
            return done(); // the end tag is still forming
    }
    p = P.skip_space(p);
    const std::vector<Tool> tool_list = read_tools(tools);
    if (tool_list.empty()) {
        m.content = P.text(p, P.size());
        return done();
    }
    // The template puts one or two newlines between the content and the tool calls.
    constexpr std::array<std::string_view, 3> starts = {"\n\n<tool_call>", "\n<tool_call>", "<tool_call>"};
    const Step c = P.until(p, starts);
    m.content = P.text(p, c.end);
    if (c.st == St::More)
        return done();
    p = P.skip_space(c.end);
    while (p < P.size()) {
        const Step open = P.literal(p, "<tool_call>");
        if (open.st != St::Ok)
            break;
        if (parse_call(P, open.end, tool_list, m.tool_calls, p) != St::Ok)
            break;
    }
    return done();
}

bool is_qwen_output_tag(std::string_view special_text) {
    return special_text == "<think>" || special_text == "</think>" || special_text == "<tool_call>" ||
           special_text == "</tool_call>";
}

namespace {

class QwenOutputParser final : public OutputParser {
public:
    ParsedOutput parse(std::string_view generated, bool reasoning_open, const nlohmann::ordered_json& tools,
                       bool complete) const override {
        return parse_qwen_output(generated, reasoning_open, tools, complete);
    }

    bool has_reasoning() const override { return true; }

    bool reasoning_open_from_prompt(std::string_view prompt_text) const override {
        while (!prompt_text.empty() && (prompt_text.back() == '\n' || prompt_text.back() == '\r'))
            prompt_text.remove_suffix(1);
        return prompt_text.ends_with("<think>");
    }

    bool is_output_tag(std::string_view special_text) const override { return is_qwen_output_tag(special_text); }
};

} // namespace

std::unique_ptr<OutputParser> make_qwen_output_parser() {
    return std::make_unique<QwenOutputParser>();
}

} // namespace am
