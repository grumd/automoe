// The output format follows the Mistral parser in vLLM (vllm/parser/mistral.py and vllm/parser/engine/),
// https://github.com/vllm-project/vllm, Apache-2.0. Rewritten as a stateless hand-written parser over the text
// so far; this one format has no schema-typed arguments (names and JSON are taken as generated).
#include "text/families/nemochonk/nemochonk_output.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <optional>
#include <span>

namespace am {

namespace {

constexpr std::string_view kThinkOpen = "[THINK]";
constexpr std::string_view kThinkClose = "[/THINK]";
constexpr std::string_view kToolCalls = "[TOOL_CALLS]";
constexpr std::string_view kArgs = "[ARGS]";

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

std::string trim_copy(std::string_view s) {
    return std::string(trim_view(s));
}

std::string rtrim_copy(std::string_view s) {
    while (!s.empty() && is_space(s.back()))
        s.remove_suffix(1);
    return std::string(s);
}

// Whether s starts with one complete JSON value, and where it ends (nlohmann/Python raw_decode style: trailing
// text after the first value is ignored). Defensive iterative/recursive scan over untrusted model text.
class JsonValueEnd {
public:
    explicit JsonValueEnd(std::string_view s) : s_(s) {}

    std::optional<size_t> scan() const {
        size_t p = 0;
        if (!value(p, 0))
            return std::nullopt;
        return p;
    }

private:
    void ws(size_t& p) const {
        while (p < s_.size() && (s_[p] == ' ' || s_[p] == '\t' || s_[p] == '\n' || s_[p] == '\r'))
            ++p;
    }

    bool string(size_t& p) const {
        if (p >= s_.size() || s_[p] != '"')
            return false;
        ++p;
        while (p < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[p]);
            if (c == '"') {
                ++p;
                return true;
            }
            if (c == '\\') {
                ++p;
                if (p >= s_.size())
                    return false;
                const char e = s_[p++];
                if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't')
                    continue;
                if (e != 'u')
                    return false;
                for (int i = 0; i < 4; ++i) {
                    if (p >= s_.size() || !std::isxdigit(static_cast<unsigned char>(s_[p])))
                        return false;
                    ++p;
                }
                continue;
            }
            if (c < 0x20)
                return false;
            ++p;
        }
        return false; // unterminated
    }

    bool number(size_t& p) const {
        const auto digit = [&](size_t i) {
            return i < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i])) != 0;
        };
        if (p < s_.size() && s_[p] == '-')
            ++p;
        if (p >= s_.size())
            return false;
        if (s_[p] == '0') {
            ++p;
        } else if (digit(p)) {
            while (digit(p))
                ++p;
        } else {
            return false;
        }
        if (p < s_.size() && s_[p] == '.') {
            ++p;
            if (!digit(p))
                return false;
            while (digit(p))
                ++p;
        }
        if (p < s_.size() && (s_[p] == 'e' || s_[p] == 'E')) {
            ++p;
            if (p < s_.size() && (s_[p] == '+' || s_[p] == '-'))
                ++p;
            if (!digit(p))
                return false;
            while (digit(p))
                ++p;
        }
        return true;
    }

    bool literal(size_t& p, std::string_view lit) const {
        if (!s_.substr(p).starts_with(lit))
            return false;
        p += lit.size();
        return true;
    }

    bool array(size_t& p, int depth) const {
        if (++depth > 128 || p >= s_.size() || s_[p] != '[')
            return false;
        ++p;
        ws(p);
        if (p < s_.size() && s_[p] == ']') {
            ++p;
            return true;
        }
        for (;;) {
            if (!value(p, depth))
                return false;
            ws(p);
            if (p >= s_.size())
                return false;
            if (s_[p] == ']') {
                ++p;
                return true;
            }
            if (s_[p] != ',')
                return false;
            ++p;
            ws(p);
        }
    }

    bool object(size_t& p, int depth) const {
        if (++depth > 128 || p >= s_.size() || s_[p] != '{')
            return false;
        ++p;
        ws(p);
        if (p < s_.size() && s_[p] == '}') {
            ++p;
            return true;
        }
        for (;;) {
            if (!string(p))
                return false;
            ws(p);
            if (p >= s_.size() || s_[p] != ':')
                return false;
            ++p;
            ws(p);
            if (!value(p, depth))
                return false;
            ws(p);
            if (p >= s_.size())
                return false;
            if (s_[p] == '}') {
                ++p;
                return true;
            }
            if (s_[p] != ',')
                return false;
            ++p;
            ws(p);
        }
    }

    bool value(size_t& p, int depth) const {
        if (depth > 128 || p >= s_.size())
            return false;
        switch (s_[p]) {
        case '{':
            return object(p, depth);
        case '[':
            return array(p, depth);
        case '"':
            return string(p);
        case 't':
            return literal(p, "true");
        case 'f':
            return literal(p, "false");
        case 'n':
            return literal(p, "null");
        default:
            return number(p);
        }
    }

    std::string_view s_;
};

// Mistral's _extract_args_json: the first complete JSON value in the raw argument text, whitespace-trimmed; raw
// stripped text when it is not (yet) valid JSON, and "{}" when empty. Truncating at the first complete value makes
// the result prefix-extending while streaming.
std::string extract_args_json(std::string_view raw) {
    const std::string_view s = trim_view(raw);
    if (s.empty())
        return "{}";
    if (const std::optional<size_t> end = JsonValueEnd(s).scan())
        return std::string(s.substr(0, *end));
    return std::string(s);
}

struct TermMatch {
    size_t pos = std::string_view::npos;
    std::string_view term;
    bool partial = false;
};

constexpr std::array<std::string_view, 2> kContentTermsNoTools = {kThinkOpen, kThinkClose};
constexpr std::array<std::string_view, 3> kContentTermsWithTools = {kThinkOpen, kThinkClose, kToolCalls};
constexpr std::array<std::string_view, 3> kReasoningTerms = {kThinkOpen, kThinkClose, kToolCalls};
constexpr std::array<std::string_view, 1> kToolArgsTerms = {kToolCalls};

// Earliest full terminal at or after `from`; while streaming, a trailing proper prefix of a terminal also stops
// the text (held back) so a forming tag is never emitted as text.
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

} // namespace

ParsedMessage parse_nemochonk_output(std::string_view generated, bool reasoning_open,
                                     const nlohmann::ordered_json& tools, bool complete) {
    const bool has_tools = tools.is_array() && !tools.empty();
    enum class State { Content, Reasoning, ToolName, ToolArgs };
    State state = reasoning_open ? State::Reasoning : State::Content;
    std::string reasoning;
    std::string content;
    std::vector<ToolCall> calls;
    std::string current_name;
    bool current_has_name = false;
    size_t pos = 0;
    const size_t n = generated.size();

    const auto finish = [&]() {
        // Mistral keeps reasoning right-trimmed (deferring trailing whitespace while streaming) and strips
        // content only when tool calls are involved. With tool parsing enabled we apply the same trim to content
        // throughout, so a call that appears later never retracts content already streamed.
        reasoning = rtrim_copy(reasoning);
        if (has_tools)
            content = trim_copy(content);
        return ParsedMessage{
            .reasoning = std::move(reasoning), .content = std::move(content), .tool_calls = std::move(calls)};
    };

    while (pos < n) {
        if (state == State::Content) {
            const TermMatch m = next_terminal(generated, pos,
                                              has_tools ? std::span<const std::string_view>(kContentTermsWithTools)
                                                        : std::span<const std::string_view>(kContentTermsNoTools),
                                              complete);
            const size_t end = m.pos == std::string_view::npos ? n : m.pos;
            if (end > pos)
                content.append(generated.substr(pos, end - pos));
            if (m.pos == std::string_view::npos)
                break;
            if (m.partial)
                break; // the trailing suffix may still become a tag
            pos = m.pos + m.term.size();
            if (m.term == kThinkOpen)
                state = State::Reasoning;
            else if (m.term == kToolCalls)
                state = State::ToolName;
            // a stray [/THINK] in content is absorbed
            continue;
        }

        if (state == State::Reasoning) {
            const TermMatch m = next_terminal(generated, pos, kReasoningTerms, complete);
            const size_t end = m.pos == std::string_view::npos ? n : m.pos;
            if (end > pos)
                reasoning.append(generated.substr(pos, end - pos));
            if (m.pos == std::string_view::npos)
                break;
            if (m.partial)
                break;
            pos = m.pos + m.term.size();
            if (m.term == kThinkOpen) {
                continue; // duplicate opener inside reasoning is absorbed
            } else if (m.term == kThinkClose) {
                state = State::Content;
            } else if (has_tools) {
                state = State::ToolName;
            } else {
                // Without tools a [TOOL_CALLS] still ends reasoning, as in llama.cpp's Ministral parser; it stays
                // in content.
                content.append(kToolCalls);
                state = State::Content;
            }
            continue;
        }

        if (state == State::ToolName) {
            const size_t name_start = pos;
            const size_t f_args = generated.find(kArgs, pos);
            const size_t f_brace = generated.find('{', pos);
            const size_t f_marker = generated.find(kToolCalls, pos);
            const auto before = [](size_t a, size_t b) {
                return a != std::string_view::npos && (b == std::string_view::npos || a < b);
            };
            const bool marker_next = before(f_marker, f_args) && before(f_marker, f_brace);
            if (marker_next) {
                // An argument-less call ends at the next [TOOL_CALLS]; an empty slot between two markers is skipped.
                if (f_marker > name_start)
                    calls.push_back({.id = {},
                                     .name = trim_copy(generated.substr(name_start, f_marker - name_start)),
                                     .arguments_json = "{}"});
                pos = f_marker + kToolCalls.size();
                current_has_name = false;
                continue;
            }
            if (f_args == std::string_view::npos && f_brace == std::string_view::npos) {
                if (complete) {
                    // A call with a name but no argument separator: Mistral emits it with "{}".
                    calls.push_back({.id = {}, .name = trim_copy(generated.substr(pos)), .arguments_json = "{}"});
                }
                break;
            }
            const bool brace =
                f_brace != std::string_view::npos && (f_args == std::string_view::npos || f_brace <= f_args);
            const size_t sep = brace ? f_brace : f_args;
            current_name = trim_copy(generated.substr(name_start, sep - name_start));
            current_has_name = sep > name_start;
            pos = brace ? sep : sep + kArgs.size();
            if (pos >= n) {
                // [ARGS] at end of text with no argument body: a complete parse still has a "{}" call.
                if (complete && current_has_name)
                    calls.push_back({.id = {}, .name = current_name, .arguments_json = "{}"});
                break;
            }
            state = State::ToolArgs;
            continue;
        }

        // State::ToolArgs: everything until the next [TOOL_CALLS] belongs to this call's argument text.
        const TermMatch m = next_terminal(generated, pos, kToolArgsTerms, complete);
        const size_t args_end = m.pos == std::string_view::npos ? n : m.pos;
        const bool marker_found = m.pos != std::string_view::npos && !m.partial;
        const bool terminated = marker_found || complete;
        const std::string_view raw = generated.substr(pos, args_end - pos);
        const bool has_args = !trim_view(raw).empty();
        if (has_args || (terminated && current_has_name)) {
            calls.push_back({.id = {}, .name = current_name, .arguments_json = extract_args_json(raw)});
        }
        if (!marker_found)
            break;
        pos = m.pos + kToolCalls.size();
        current_name.clear();
        current_has_name = false;
        state = State::ToolName;
    }
    return finish();
}

bool is_nemochonk_output_tag(std::string_view special_text) {
    return special_text == kThinkOpen || special_text == kThinkClose || special_text == kToolCalls ||
           special_text == kArgs;
}

namespace {

class NemochonkOutputParser final : public OutputParser {
public:
    ParsedOutput parse(std::string_view generated, bool reasoning_open, const nlohmann::ordered_json& tools,
                       bool complete) const override {
        return parse_nemochonk_output(generated, reasoning_open, tools, complete);
    }

    bool has_reasoning() const override { return true; }

    bool reasoning_open_from_prompt(std::string_view prompt_text) const override {
        const size_t open = prompt_text.rfind(kThinkOpen);
        if (open == std::string_view::npos)
            return false;
        const size_t close = prompt_text.rfind(kThinkClose);
        return close == std::string_view::npos || open > close;
    }

    bool is_output_tag(std::string_view special_text) const override { return is_nemochonk_output_tag(special_text); }
};

} // namespace

std::unique_ptr<OutputParser> make_nemochonk_output_parser() {
    return std::make_unique<NemochonkOutputParser>();
}

} // namespace am
