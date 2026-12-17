// The output format and its edge cases follow llama.cpp common/parsers/gemma4.cpp and the mapper in
// common/chat-peg-parser.cpp (common_chat_peg_gemma4_mapper), commit c59af87cb, https://github.com/ggml-org/llama.cpp,
// MIT licence, Copyright (c) 2023-2026 The ggml authors. The grammar is built the way llama.cpp builds it, over the
// small PEG engine in gemma_peg.h.
#include "text/families/gemma/gemma_output.h"

#include "text/families/gemma/gemma_peg.h"
#include "text/families/gemma/gemma_schema.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <optional>

namespace am {

namespace {

using Json = nlohmann::ordered_json;
using gemma_peg::Grammar;

constexpr std::string_view kChannelStart = "<|channel>";
constexpr std::string_view kChannelEnd = "<channel|>";
constexpr std::string_view kToolStart = "<|tool_call>";
constexpr std::string_view kToolEnd = "<tool_call|>";
constexpr std::string_view kStringQuote = "<|\"|>";
constexpr std::string_view kGenerationPrompt = "<|turn>model\n";
constexpr std::string_view kThoughtOpen = "<|channel>thought\n";

// Node tags the mapper reads.
constexpr const char* kString = "gemma4-string";
constexpr const char* kStringContent = "gemma4-string-content";
constexpr const char* kNumber = "gemma4-number";
constexpr const char* kBool = "gemma4-bool";
constexpr const char* kNull = "gemma4-null";
constexpr const char* kArray = "gemma4-array";
constexpr const char* kDict = "gemma4-dict";
constexpr const char* kDictKv = "gemma4-dict-kv";
constexpr const char* kDictKey = "gemma4-dict-key";
constexpr const char* kDictKeyName = "gemma4-dict-key-name";

std::string str(std::string_view s) {
    return std::string(s);
}

// The JSON number grammar, which commits only once the next character cannot extend the number.
int json_number(Grammar& g) {
    const int digits = g.chars("0-9", 1, -1);
    const int int_part = g.choice({g.lit("0"), g.seq({g.chars("1-9", 1, 1), g.chars("0-9", 0, -1)})});
    const int frac = g.seq({g.lit("."), digits});
    const int exp = g.seq({g.choice({g.lit("e"), g.lit("E")}), g.opt(g.chars("+-", 1, 1)), digits});
    return g.seq({g.opt(g.lit("-")), int_part, g.opt(frac), g.opt(exp), g.negate(g.chars("0-9.eE+-", 1, 1))});
}

// The generic value rules: strings, dicts, arrays, numbers, booleans and null.
void define_value_rules(Grammar& g) {
    const int quote = g.token(str(kStringQuote));
    g.define("gemma4-string",
             g.tag(kString, g.seq({quote, g.tag(kStringContent, g.until({str(kStringQuote)})), quote})));
    g.define("gemma4-bool", g.tag(kBool, g.choice({g.lit("true"), g.lit("false")})));
    g.define("gemma4-null", g.tag(kNull, g.lit("null")));
    g.define("gemma4-number", g.tag(kNumber, json_number(g)));

    // Keys are bare in the template, but Gemma 4 occasionally wraps them in quotes.
    const auto name = [&](int body) { return g.tag(kDictKeyName, body); };
    g.define("gemma4-dict-key",
             g.tag(kDictKey, g.seq({g.choice({g.seq({quote, name(g.until({str(kStringQuote)})), quote}),
                                              g.seq({g.lit("\""), name(g.chars("^\"", 1, -1)), g.lit("\"")}),
                                              g.seq({g.lit("'"), name(g.chars("^'", 1, -1)), g.lit("'")}),
                                              name(g.chars("^:}", 1, -1))}),
                                    g.lit(":")})));
    const int ws = g.space();
    g.define("gemma4-dict-kv", g.tag(kDictKv, g.seq({g.ref("gemma4-dict-key"), ws, g.ref("gemma4-value")})));
    {
        const int member = g.ref("gemma4-dict-kv");
        const int members = g.seq({member, g.zero_or_more(g.seq({g.lit(","), ws, member}))});
        g.define("gemma4-dict",
                 g.tag(kDict, g.seq({g.lit("{"), ws, g.choice({g.lit("}"), g.seq({members, ws, g.lit("}")})})})));
    }
    {
        const int value = g.ref("gemma4-value");
        const int elements = g.seq({value, g.zero_or_more(g.seq({g.lit(","), ws, value}))});
        g.define("gemma4-array",
                 g.tag(kArray, g.seq({g.lit("["), ws, g.choice({g.lit("]"), g.seq({elements, ws, g.lit("]")})})})));
    }
    g.define("gemma4-value", g.choice({g.ref("gemma4-string"), g.ref("gemma4-dict"), g.ref("gemma4-array"),
                                       g.ref("gemma4-number"), g.ref("gemma4-bool"), g.ref("gemma4-null")}));
}

// Arguments that follow the shape of a parameter schema (llama.cpp's gemma4_schema_parser): the template sorts
// properties, so the grammar expects them sorted.
class ArgsGrammar {
public:
    ArgsGrammar(Grammar& g, std::string root) : g_(g), root_(std::move(root)) {}

    int visit(const GemmaSchema& node) { return visit(node, root_); }

private:
    using Kind = GemmaSchema::Kind;

    int visit(const GemmaSchema& node, const std::string& name) {
        if (++depth_ > 128) // COMMON_RECURSIVE_LIMIT: the schema is too deep for llama.cpp, which falls back
            return g_.ref("gemma4-value");
        const int out = visit_kind(node, name);
        --depth_;
        return out;
    }

    int visit_kind(const GemmaSchema& node, const std::string& name) {
        switch (node.kind) {
        case Kind::Ref:
            return visit_ref(node);
        case Kind::AnyOf:
            return visit_any_of(node, name);
        case Kind::AllOf:
            return node.children.size() == 1 ? visit(*node.children[0], name) : g_.ref("gemma4-value");
        case Kind::Array:
            return visit_array(node, name);
        case Kind::Tuple:
            return visit_tuple(node, name);
        case Kind::Object:
            return visit_object(node, name);
        case Kind::Other:
            break;
        }
        return g_.ref("gemma4-value");
    }

    // Whether a schema contributes a shape of its own, as opposed to accepting any value.
    static bool shaped(const GemmaSchema& node) {
        switch (node.kind) {
        case Kind::Ref:
            return node.target != nullptr;
        case Kind::AnyOf:
            return std::ranges::any_of(node.children, [](const GemmaSchemaPtr& c) { return shaped(*c); });
        case Kind::AllOf:
            return node.children.size() == 1 && shaped(*node.children[0]);
        case Kind::Array:
        case Kind::Tuple:
        case Kind::Object:
            return true;
        case Kind::Other:
            break;
        }
        return false;
    }

    // The template writes keys bare. Models keep that for identifiers and quote anything else, with single or
    // double quotes or the string delimiter, so those are accepted as well.
    int key(const std::string& key) {
        const auto name = [&] { return g_.tag(kDictKeyName, g_.lit(key)); };
        bool identifier = !key.empty() && !std::isdigit(static_cast<unsigned char>(key[0]));
        for (char c : key)
            if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_')
                identifier = false;
        if (identifier)
            return g_.tag(kDictKey, g_.seq({name(), g_.lit(":")}));

        std::vector<int> alts;
        if (!key.empty() && key.find_first_of(":}") == std::string::npos && std::string("'\"<").find(key[0]) == std::string::npos)
            alts.push_back(name()); // unambiguous bare
        alts.push_back(g_.seq({g_.token(str(kStringQuote)), name(), g_.token(str(kStringQuote))}));
        if (key.find('\'') == std::string::npos)
            alts.push_back(g_.seq({g_.lit("'"), name(), g_.lit("'")}));
        if (key.find('"') == std::string::npos)
            alts.push_back(g_.seq({g_.lit("\""), name(), g_.lit("\"")}));
        return g_.tag(kDictKey, g_.seq({g_.choice(std::move(alts)), g_.lit(":")}));
    }

    int visit_ref(const GemmaSchema& ref) {
        if (ref.target == nullptr)
            return g_.ref("gemma4-value");
        if (const auto it = refs_.find(ref.target); it != refs_.end())
            return g_.ref(it->second);
        // A target reached from several places gets one rule, named by the order it was first seen.
        const std::string rule = root_ + "-ref-" + std::to_string(refs_.size());
        refs_[ref.target] = rule;
        g_.define(rule, visit(*ref.target, rule + "-value"));
        return g_.ref(rule);
    }

    // Shaped alternatives are tried first, then anything else collapses into one generic value.
    int visit_any_of(const GemmaSchema& node, const std::string& name) {
        if (!shaped(node))
            return g_.ref("gemma4-value");
        if (node.children.size() == 1)
            return visit(*node.children[0], name);
        std::vector<int> alts;
        bool loose = false;
        for (size_t i = 0; i < node.children.size(); ++i) {
            if (shaped(*node.children[i]))
                alts.push_back(visit(*node.children[i], name + "-" + std::to_string(i)));
            else
                loose = true;
        }
        if (loose)
            alts.push_back(g_.ref("gemma4-value"));
        g_.define(name, g_.choice(std::move(alts)));
        return g_.ref(name);
    }

    int visit_array(const GemmaSchema& node, const std::string& name) {
        const int ws = g_.space();
        const int item = node.items && shaped(*node.items) ? visit(*node.items, name + "-item") : g_.ref("gemma4-value");
        const int elements = g_.seq({item, g_.zero_or_more(g_.seq({g_.lit(","), ws, item}))});
        g_.define(name, g_.tag(kArray, g_.seq({g_.lit("["), ws, g_.choice({g_.lit("]"), g_.seq({elements, ws, g_.lit("]")})})})));
        return g_.ref(name);
    }

    int visit_tuple(const GemmaSchema& node, const std::string& name) {
        const int ws = g_.space();
        std::vector<int> items;
        for (size_t i = 0; i < node.children.size(); ++i) {
            if (i > 0) {
                items.push_back(g_.lit(","));
                items.push_back(ws);
            }
            items.push_back(visit(*node.children[i], name + "-" + std::to_string(i)));
        }
        g_.define(name, g_.tag(kArray, g_.seq({g_.lit("["), ws, g_.seq(std::move(items)), ws, g_.lit("]")})));
        return g_.ref(name);
    }

    int visit_object(const GemmaSchema& node, const std::string& name) {
        const int ws = g_.space();
        std::vector<const GemmaSchemaProperty*> props;
        for (const GemmaSchemaProperty& p : node.properties)
            props.push_back(&p);
        // The Gemma 4 jinja template sorts properties, so the rules must match.
        const auto lower = [](std::string s) {
            for (char& c : s)
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return s;
        };
        std::ranges::stable_sort(props, [&](const GemmaSchemaProperty* a, const GemmaSchemaProperty* b) {
            return lower(a->name) < lower(b->name);
        });

        if (props.empty()) {
            if (node.additional)
                return g_.ref("gemma4-dict");
            g_.define(name, g_.tag(kDict, g_.seq({g_.lit("{"), ws, g_.lit("}")})));
            return g_.ref(name);
        }

        std::optional<int> rest;
        std::optional<int> first;
        if (node.additional) {
            const int kv = g_.ref("gemma4-dict-kv");
            rest = g_.zero_or_more(g_.seq({g_.lit(","), ws, kv}));
            first = g_.opt(g_.seq({kv, *rest}));
        }
        const auto then_rest = [&](int parser) { return rest ? g_.seq({parser, *rest}) : parser; };

        for (size_t i = props.size(); i-- > 0;) {
            const GemmaSchemaProperty& prop = *props[i];
            const int kv = g_.tag(kDictKv, g_.seq({key(prop.name), ws, visit(*prop.schema, name + "-" + std::to_string(i))}));
            int rest_i = then_rest(g_.seq({g_.lit(","), ws, kv}));
            int first_i = then_rest(kv);
            if (!prop.required) {
                rest_i = then_rest(g_.opt(g_.seq({g_.lit(","), ws, kv})));
                first_i = first ? g_.choice({first_i, *first}) : g_.opt(first_i);
            }
            if (i > 0) {
                const std::string rule = name + "-rest-" + std::to_string(i);
                g_.define(rule, rest_i);
                rest = g_.ref(rule);
            }
            first = first_i;
        }
        g_.define(name, g_.tag(kDict, g_.seq({g_.lit("{"), ws, *first, ws, g_.lit("}")})));
        return g_.ref(name);
    }

    Grammar& g_;
    std::string root_;
    int depth_ = 0;
    std::map<const GemmaSchema*, std::string> refs_;
};

// The tool call argument grammar of one tool: its parameter schema when that is an object, else any dict.
int tool_args_grammar(Grammar& g, const Json& function, size_t index) {
    int args = g.ref("gemma4-dict");
    Json params = Json::object();
    if (const auto it = function.find("parameters"); it != function.end() && !it->is_null() && !(it->is_object() && it->empty()))
        params = *it;
    else
        params = {{"type", "object"}, {"properties", Json::object()}};
    const std::optional<GemmaSchemaDoc> doc = gemma_schema_from_json(params);
    if (doc && doc->root->kind == GemmaSchema::Kind::Object)
        args = ArgsGrammar(g, "tool-" + std::to_string(index) + "-args").visit(*doc->root);
    return args;
}

struct Built {
    Grammar g;
    int root = 0;
};

Built build_grammar(const Json& tools) {
    Built b;
    Grammar& g = b.g;
    const int start = g.opt(g.seq({g.token("<|turn>"), g.lit("model\n")}));
    const int channel_start = g.token(str(kChannelStart));
    const int channel_end = g.token(str(kChannelEnd));
    const int tool_start = g.token(str(kToolStart));

    // A tool call may start before the thought channel is closed.
    const int think_end = g.choice({channel_end, g.peek(tool_start)});
    const int thought_rule =
        g.seq({channel_start, g.lit("thought"), g.space(),
               g.tag("reasoning", g.until({str(kChannelEnd), str(kToolStart)})), think_end});
    // Channels that are not thought channels are consumed, then a thought channel must follow.
    const int skip_channels = g.zero_or_more(g.seq({channel_start, g.negate(g.lit("thought"))}));
    const int thought = g.choice({g.seq({g.peek(channel_start), skip_channels, thought_rule}), g.negate(channel_start)});

    const bool has_tools = tools.is_array() && !tools.empty();
    if (!has_tools) {
        const int content = g.tag("content", g.until({str(kChannelStart), str(kChannelEnd)}));
        b.root = g.seq({start, g.repeat(g.seq({thought, content}), 1, -1)});
        return b;
    }

    define_value_rules(g);
    std::vector<int> choices;
    for (size_t i = 0; i < tools.size(); ++i) {
        const Json& tool = tools[i];
        if (tool.value("type", Json()) != "function" || !tool.contains("function"))
            continue;
        const Json& function = tool.at("function");
        const int name = g.atomic(g.tag("tool-name", g.lit(function.at("name").get<std::string>())));
        const int open = g.atomic(g.tag("tool-open", g.seq({name, g.peek(g.lit("{"))})));
        const int args = g.tag("tool-args", tool_args_grammar(g, function, i));
        choices.push_back(g.tag("tool", g.seq({open, args})));
    }
    const int tool_rest = g.seq({g.lit("call:"), g.choice(std::move(choices)), g.token(str(kToolEnd))});
    const int tool_call = g.seq({tool_start, tool_rest});
    const int tool_calls = g.seq({tool_start, tool_rest, g.zero_or_more(tool_call)});

    const int content = g.tag("content", g.until({str(kChannelStart), str(kChannelEnd), str(kToolStart)}));
    const int message = g.seq({thought, content});
    b.root = g.seq({start, g.zero_or_more(message), g.until({str(kToolStart)}), g.opt(tool_calls)});
    return b;
}

// The message of a parse, as llama.cpp's gemma4 mapper reads the nodes.
class Mapper {
public:
    Mapper(const gemma_peg::Parse& parse, std::string_view input) : nodes_(parse.nodes), in_(input) {}

    ParsedMessage map(const std::vector<int>& roots) {
        for (int id : roots)
            visit(id);
        return std::move(out_);
    }

private:
    std::string_view text(const gemma_peg::Node& n) const {
        return n.start < in_.size() ? in_.substr(n.start, n.end - n.start) : std::string_view();
    }

    static std::string escape(std::string_view s) {
        const std::string quoted = Json(std::string(s)).dump(-1, ' ', false, Json::error_handler_t::replace);
        return quoted.substr(1, quoted.size() - 2);
    }

    // The first descendant with `tag` within `depth` levels, as llama.cpp's find_by_tag.
    int find(const gemma_peg::Node& parent, std::string_view tag, int depth = 3) const {
        for (int id : parent.children) {
            const gemma_peg::Node& child = nodes_[size_t(id)];
            if (child.tag == tag)
                return id;
            if (depth > 1)
                if (const int found = find(child, tag, depth - 1); found >= 0)
                    return found;
        }
        return -1;
    }

    // The nearest descendants with `tag`, looking through other nodes.
    void collect(const gemma_peg::Node& node, std::string_view tag, std::vector<int>& out) const {
        for (int id : node.children) {
            const gemma_peg::Node& child = nodes_[size_t(id)];
            if (child.tag == tag)
                out.push_back(id);
            else
                collect(child, tag, out);
        }
    }

    // A value node as JSON. A node still open gets no closing quote, bracket or brace, so the text is a prefix of
    // the final JSON.
    std::string to_json(int id) const {
        const gemma_peg::Node& n = nodes_[size_t(id)];
        const std::string_view t = text(n);
        if (t.empty())
            return {};
        if (n.tag == kNumber || n.tag == kBool || n.tag == kNull)
            return str(t);
        if (n.tag == kStringContent)
            return escape(t);
        if (n.tag == kString) {
            std::string out = "\"";
            for (int c : n.children)
                out += to_json(c);
            return n.partial ? out : out + "\"";
        }
        if (n.tag == kArray) {
            std::string out = "[";
            for (size_t i = 0; i < n.children.size(); ++i)
                out += (i > 0 ? "," : "") + to_json(n.children[i]);
            return n.partial ? out : out + "]";
        }
        if (n.tag == kDictKey) {
            std::string out = "\"";
            if (const int name = find(n, kDictKeyName); name >= 0)
                out += escape(text(nodes_[size_t(name)]));
            return n.partial ? out : out + "\":";
        }
        if (n.tag == kDict) {
            std::vector<int> members;
            collect(n, kDictKv, members);
            std::string out = "{";
            for (size_t i = 0; i < members.size(); ++i)
                out += (i > 0 ? "," : "") + to_json(members[i]);
            return n.partial ? out : out + "}";
        }
        std::string out;
        for (int c : n.children)
            out += to_json(c);
        return out;
    }

    void visit(int id) {
        const gemma_peg::Node& n = nodes_[size_t(id)];
        if (n.tag == "reasoning") {
            out_.reasoning += text(n);
        } else if (n.tag == "content") {
            out_.content += text(n);
        } else if (n.tag == "tool") {
            const int name = find(n, "tool-name");
            const int args = find(n, "tool-args");
            if (name >= 0 && args >= 0 && !nodes_[size_t(name)].partial) {
                ToolCall call;
                call.name = str(text(nodes_[size_t(name)]));
                if (!nodes_[size_t(args)].children.empty())
                    call.arguments_json = to_json(nodes_[size_t(args)].children[0]);
                out_.tool_calls.push_back(std::move(call));
            }
        } else {
            for (int c : n.children)
                visit(c);
        }
    }

    const std::vector<gemma_peg::Node>& nodes_;
    std::string_view in_;
    ParsedMessage out_;
};

} // namespace

ParsedMessage parse_gemma_output(std::string_view generated, bool reasoning_open, const Json& tools, bool complete) {
    const Built grammar = build_grammar(tools);
    // llama.cpp parses the generation prompt followed by the generated text.
    std::string input(kGenerationPrompt);
    if (reasoning_open)
        input += kThoughtOpen;
    input += generated;

    const gemma_peg::Parse parse = grammar.g.parse(grammar.root, input);
    if (parse.result.status == gemma_peg::Status::Fail) {
        // No message fits. While streaming llama.cpp shows nothing; it rejects a finished reply, where the text
        // is shown as it is.
        return ParsedMessage{.reasoning = {}, .content = complete ? std::string(generated) : std::string(), .tool_calls = {}};
    }
    return Mapper(parse, input).map(parse.result.nodes);
}

bool is_gemma_output_tag(std::string_view special_text) {
    return special_text == kChannelStart || special_text == kChannelEnd || special_text == kToolStart ||
           special_text == kToolEnd || special_text == "<|turn>" || special_text == kStringQuote;
}

namespace {

class GemmaOutputParser final : public OutputParser {
public:
    ParsedOutput parse(std::string_view generated, bool reasoning_open, const nlohmann::ordered_json& tools,
                       bool complete) const override {
        return parse_gemma_output(generated, reasoning_open, tools, complete);
    }

    bool has_reasoning() const override { return true; }

    bool reasoning_open_from_prompt(std::string_view prompt_text) const override {
        return prompt_text.ends_with(kThoughtOpen);
    }

    bool is_output_tag(std::string_view special_text) const override { return is_gemma_output_tag(special_text); }
};

} // namespace

std::unique_ptr<OutputParser> make_gemma_output_parser() {
    return std::make_unique<GemmaOutputParser>();
}

} // namespace am
