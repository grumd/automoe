// The parser semantics follow llama.cpp common/peg-parser.cpp (parser_executor), commit c59af87cb,
// https://github.com/ggml-org/llama.cpp, MIT licence, Copyright (c) 2023-2026 The ggml authors. Reduced to the
// parsers the Gemma 4 grammar uses, over text instead of tokens.
#include "text/families/gemma/gemma_peg.h"

#include <algorithm>
#include <cctype>

namespace am::gemma_peg {

namespace {
constexpr int kRuleDepthLimit = 64; // llama.cpp RULE_RECURSIVE_LIMIT; a deeper input fails to match
}

int Grammar::add(Parser p) {
    parsers_.push_back(std::move(p));
    return int(parsers_.size()) - 1;
}

int Grammar::eps() {
    return add({});
}

int Grammar::lit(std::string text) {
    Parser p;
    p.kind = Kind::Literal;
    p.text = std::move(text);
    return add(std::move(p));
}

int Grammar::token(std::string text) {
    Parser p;
    p.kind = Kind::Token;
    p.text = std::move(text);
    return add(std::move(p));
}

int Grammar::seq(std::vector<int> children) {
    Parser p;
    p.kind = Kind::Seq;
    p.children = std::move(children);
    return add(std::move(p));
}

int Grammar::choice(std::vector<int> children) {
    Parser p;
    p.kind = Kind::Choice;
    p.children = std::move(children);
    return add(std::move(p));
}

int Grammar::repeat(int child, int min, int max) {
    Parser p;
    p.kind = Kind::Repeat;
    p.children = {child};
    p.min = min;
    p.max = max;
    return add(std::move(p));
}

int Grammar::peek(int child) {
    Parser p;
    p.kind = Kind::Peek;
    p.children = {child};
    return add(std::move(p));
}

int Grammar::negate(int child) {
    Parser p;
    p.kind = Kind::Negate;
    p.children = {child};
    return add(std::move(p));
}

int Grammar::space() {
    Parser p;
    p.kind = Kind::Space;
    return add(std::move(p));
}

int Grammar::chars(std::string_view spec, int min, int max) {
    Parser p;
    p.kind = Kind::Chars;
    p.min = min;
    p.max = max;
    p.set.assign(256, false);
    const bool negated = spec.starts_with('^');
    if (negated)
        spec.remove_prefix(1);
    for (size_t i = 0; i < spec.size(); ++i) {
        const auto from = static_cast<unsigned char>(spec[i]);
        if (i + 2 < spec.size() && spec[i + 1] == '-') {
            const auto to = static_cast<unsigned char>(spec[i + 2]);
            for (unsigned c = from; c <= to; ++c)
                p.set[c] = true;
            i += 2;
        } else {
            p.set[from] = true;
        }
    }
    if (negated)
        p.set.flip();
    return add(std::move(p));
}

int Grammar::until(std::vector<std::string> delimiters) {
    Parser p;
    p.kind = Kind::Until;
    p.words = std::move(delimiters);
    return add(std::move(p));
}

int Grammar::tag(std::string name, int child) {
    Parser p;
    p.kind = Kind::Tag;
    p.text = std::move(name);
    p.children = {child};
    return add(std::move(p));
}

int Grammar::atomic(int child) {
    Parser p;
    p.kind = Kind::Atomic;
    p.children = {child};
    return add(std::move(p));
}

int Grammar::ref(const std::string& rule) {
    Parser p;
    p.kind = Kind::Ref;
    p.text = rule;
    const auto [it, fresh] = rule_index_.try_emplace(rule, int(rules_.size()));
    if (fresh)
        rules_.push_back(-1);
    p.rule = it->second;
    return add(std::move(p));
}

void Grammar::define(const std::string& rule, int body) {
    const auto [it, fresh] = rule_index_.try_emplace(rule, int(rules_.size()));
    if (fresh)
        rules_.push_back(-1);
    rules_[size_t(it->second)] = body;
}

struct Executor {
    const Grammar& g;
    std::string_view in;
    std::vector<Node>& nodes;
    std::vector<int> depth;

    using Status = gemma_peg::Status;

    Result run(int id, size_t start) {
        const Grammar::Parser& p = g.parsers_[size_t(id)];
        switch (p.kind) {
        case Grammar::Kind::Eps:
            return {Status::Ok, start, {}};
        case Grammar::Kind::Literal:
            return literal(p, start);
        case Grammar::Kind::Token:
            if (start >= in.size())
                return {Status::More, start, {}};
            return in.substr(start).starts_with(p.text) ? Result{Status::Ok, start + p.text.size(), {}}
                                                        : Result{Status::Fail, start, {}};
        case Grammar::Kind::Seq:
            return sequence(p, start);
        case Grammar::Kind::Choice:
            for (int child : p.children)
                if (Result r = run(child, start); r.status != Status::Fail)
                    return r;
            return {Status::Fail, start, {}};
        case Grammar::Kind::Repeat:
            return repetition(p, start);
        case Grammar::Kind::Peek: {
            const Result r = run(p.children[0], start);
            return {r.status, start, {}};
        }
        case Grammar::Kind::Negate: {
            const Result r = run(p.children[0], start);
            return {r.status == Status::Ok ? Status::Fail : r.status == Status::More ? Status::More : Status::Ok, start,
                    {}};
        }
        case Grammar::Kind::Space: {
            size_t pos = start;
            while (pos < in.size() && std::isspace(static_cast<unsigned char>(in[pos])))
                ++pos;
            return {Status::Ok, pos, {}};
        }
        case Grammar::Kind::Chars:
            return chars(p, start);
        case Grammar::Kind::Until:
            return until(p, start);
        case Grammar::Kind::Tag: {
            Result r = run(p.children[0], start);
            if (r.status == Status::Fail)
                return r;
            nodes.push_back({.tag = p.text,
                             .start = start,
                             .end = r.end,
                             .partial = r.status == Status::More,
                             .children = std::move(r.nodes)});
            r.nodes = {int(nodes.size()) - 1};
            return r;
        }
        case Grammar::Kind::Atomic: {
            Result r = run(p.children[0], start);
            if (r.status == Status::More)
                r.nodes.clear();
            return r;
        }
        case Grammar::Kind::Ref: {
            if (depth[size_t(p.rule)] >= kRuleDepthLimit)
                return {Status::Fail, start, {}};
            const int body = g.rules_[size_t(p.rule)];
            if (body < 0)
                return {Status::Fail, start, {}};
            ++depth[size_t(p.rule)];
            Result r = run(body, start);
            --depth[size_t(p.rule)];
            return r;
        }
        }
        return {Status::Fail, start, {}};
    }

    Result literal(const Grammar::Parser& p, size_t start) const {
        size_t pos = start;
        for (char c : p.text) {
            if (pos >= in.size())
                return {Status::More, pos, {}};
            if (in[pos] != c)
                return {Status::Fail, start, {}};
            ++pos;
        }
        return {Status::Ok, pos, {}};
    }

    Result sequence(const Grammar::Parser& p, size_t start) {
        size_t pos = start;
        std::vector<int> out;
        for (int child : p.children) {
            Result r = run(child, pos);
            if (r.status == Status::Fail)
                return {Status::Fail, r.end, {}};
            out.insert(out.end(), r.nodes.begin(), r.nodes.end());
            if (r.status == Status::More)
                return {Status::More, r.end, std::move(out)};
            pos = r.end;
        }
        return {Status::Ok, pos, std::move(out)};
    }

    Result repetition(const Grammar::Parser& p, size_t start) {
        size_t pos = start;
        int count = 0;
        std::vector<int> out;
        while (p.max < 0 || count < p.max) {
            if (pos >= in.size())
                break;
            Result r = run(p.children[0], pos);
            if (r.status == Status::Ok) {
                if (r.end == pos)
                    break; // an empty match would loop forever
                out.insert(out.end(), r.nodes.begin(), r.nodes.end());
                pos = r.end;
                ++count;
                continue;
            }
            if (r.status == Status::More) {
                out.insert(out.end(), r.nodes.begin(), r.nodes.end());
                return {Status::More, r.end, std::move(out)};
            }
            break;
        }
        if (p.min > 0 && count < p.min) {
            if (pos >= in.size())
                return {Status::More, pos, std::move(out)};
            return {Status::Fail, pos, {}};
        }
        return {Status::Ok, pos, std::move(out)};
    }

    Result chars(const Grammar::Parser& p, size_t start) const {
        size_t pos = start;
        int count = 0;
        while (p.max < 0 || count < p.max) {
            if (pos >= in.size())
                return count >= p.min ? Result{Status::Ok, pos, {}} : Result{Status::More, pos, {}};
            if (!p.set[static_cast<unsigned char>(in[pos])])
                break;
            ++pos;
            ++count;
        }
        if (count < p.min)
            return {Status::Fail, pos, {}};
        return {Status::Ok, pos, {}};
    }

    Result until(const Grammar::Parser& p, size_t start) const {
        size_t stop = std::string_view::npos;
        for (const std::string& d : p.words)
            stop = std::min(stop, in.find(d, start));
        if (stop == std::string_view::npos)
            return {Status::More, in.size(), {}};
        return {Status::Ok, stop, {}};
    }
};

Parse Grammar::parse(int root, std::string_view input) const {
    Parse out;
    Executor ex{*this, input, out.nodes, std::vector<int>(rules_.size(), 0)};
    out.result = ex.run(root, 0);
    return out;
}

} // namespace am::gemma_peg
