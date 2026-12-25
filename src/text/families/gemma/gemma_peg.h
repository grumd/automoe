#pragma once

// A small PEG engine for the Gemma 4 output grammar, with the semantics of llama.cpp's common/peg-parser.cpp in
// lenient mode (input that ends inside a construct is "need more input", and its nodes are kept, marked partial).
// Special tokens (token(), and the delimiters of until()) never match partially at the end of the text.
#include <bitset>
#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace am::gemma_peg {

enum class Status { Ok, More, Fail };

struct Node {
    std::string_view tag; // points into the Grammar
    size_t start = 0;
    size_t end = 0;
    bool partial = false;
    std::vector<int> children;
};

struct Result {
    Status status = Status::Fail;
    size_t end = 0;
    std::vector<int> nodes;
};

// The nodes of one parse and where it ended.
struct Parse {
    std::vector<Node> nodes;
    Result result;
};

class Grammar {
public:
    int eps();
    int lit(std::string text);
    int token(std::string text); // a special token: matches whole or not at all, even at the end of the text
    int seq(std::vector<int> children);
    int choice(std::vector<int> children);
    int repeat(int child, int min, int max); // max < 0: unbounded
    int opt(int child) { return repeat(child, 0, 1); }
    int zero_or_more(int child) { return repeat(child, 0, -1); }
    int peek(int child);   // the child's outcome without consuming
    int negate(int child); // succeeds where the child fails
    int space();           // any run of whitespace
    // A run of `min`..`max` bytes of a set like "^\"" or "0-9+-" (a leading ^ negates); bytes >= 0x80 are in only
    // a negated set, which is how a UTF-8 character is read as a whole.
    int chars(std::string_view set, int min, int max);
    int until(std::vector<std::string> delimiters); // up to the first delimiter; need-more at the end of the text
    int tag(std::string name, int child);           // wraps the child's nodes in one node
    int atomic(int child);                          // need-more drops the child's nodes
    int ref(const std::string& rule);               // a rule defined with define(), possibly later
    void define(const std::string& rule, int body);

    Parse parse(int root, std::string_view input) const;

private:
    friend struct Executor;
    enum class Kind { Eps, Literal, Token, Seq, Choice, Repeat, Peek, Negate, Space, Chars, Until, Tag, Atomic, Ref };
    struct Parser {
        Kind kind = Kind::Eps;
        std::string text;               // literal, tag name or rule name
        std::vector<int> children;      // sequence, choice, or the one child
        std::vector<std::string> words; // until delimiters
        std::bitset<256> set;           // chars: 256 entries
        int min = 0;
        int max = -1;
        int rule = -1; // Ref: index into rules_
    };
    int add(Parser p);
    std::vector<Parser> parsers_;
    std::vector<int> rules_; // rule index -> body parser, -1 while undefined
    std::unordered_map<std::string, int> rule_index_;
};

} // namespace am::gemma_peg
