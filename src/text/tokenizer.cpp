// Derived from llama.cpp src/llama-vocab.cpp, commit c59af87cb, https://github.com/ggml-org/llama.cpp,
// MIT licence, Copyright (c) 2023-2026 The ggml authors. Kept for BPE (byte-level "gpt2" and SPM-style gemma4
// vocabs): vocab and merges loading, special-token partitioning (tokenizer_st_partition), the BPE session with
// ignore_merges, and token-to-piece. Restructured; llama.cpp's per-model special cases are dropped.
#include "text/tokenizer.h"

#include "text/families/registry.h"
#include "text/pre_tokenizer.h"
#include "text/unicode.h"

#include <algorithm>
#include <span>
#include <unordered_map>
#include <utility>

namespace am {

namespace {

// tokenizer.ggml.token_type values (llama.cpp's llama_token_type).
enum class TokenType : uint8_t { Undefined, Normal, Unknown, Control, UserDefined, Unused, Byte };

using MergeKey = std::pair<std::string_view, std::string_view>;

struct MergeHash {
    size_t operator()(const MergeKey& k) const noexcept {
        const size_t a = std::hash<std::string_view>{}(k.first);
        const size_t b = std::hash<std::string_view>{}(k.second);
        return a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2));
    }
};

struct Symbol {
    int prev;
    int next;
    uint32_t offset; // into the word
    uint32_t n;      // bytes; 0 once merged into its left neighbour
};

struct Bigram {
    int left;
    int right;
    int rank;
    uint32_t size;
};

// Heap order: the lowest rank first, then the leftmost (llama.cpp's llm_bigram_bpe::comparator).
bool later(const Bigram& l, const Bigram& r) {
    return l.rank > r.rank || (l.rank == r.rank && l.left > r.left);
}

// Per-call buffers, reused across the words of one encode().
struct Scratch {
    std::vector<uint32_t> cpts;
    std::vector<size_t> lengths;
    std::string word;
    std::vector<Symbol> symbols;
    std::vector<Bigram> queue;
};

constexpr std::string_view kEscapedSpace = "\xe2\x96\x81"; // U+2581

void replace_all(std::string& s, std::string_view from, std::string_view to) {
    for (size_t pos = 0; (pos = s.find(from, pos)) != s.npos; pos += to.size())
        s.replace(pos, from.size(), to);
}

// The byte of a "<0xXX>" token text, or -1.
int spm_byte_of(std::string_view text) {
    if (text.size() != 6 || !text.starts_with("<0x") || text[5] != '>')
        return -1;
    int value = 0;
    for (char c : text.substr(3, 2)) {
        const int d = c >= '0' && c <= '9'   ? c - '0'
                      : c >= 'A' && c <= 'F' ? c - 'A' + 10
                      : c >= 'a' && c <= 'f' ? c - 'a' + 10
                                             : -1;
        if (d < 0)
            return -1;
        value = value * 16 + d;
    }
    return value;
}

// A normal token's text spells bytes in the GPT-2 alphabet (llama.cpp's llama_decode_text).
std::string decode_token_text(std::string_view text) {
    std::vector<uint32_t> cpts;
    unicode::decode_utf8(text, cpts);
    std::string out;
    for (uint32_t cpt : cpts) {
        const int byte = unicode::char_to_byte(cpt);
        if (byte >= 0) {
            out.push_back(char(byte));
            continue;
        }
        std::string utf8;
        unicode::append_utf8(cpt, utf8);
        out += "[UNK_BYTE_0x";
        for (char c : utf8)
            out += std::format("{:02x}", uint8_t(c));
        out += text;
        out += "]";
    }
    return out;
}

} // namespace

struct Tokenizer::Impl {
    const TextFamily* family = nullptr;
    const PreTokenizer* pre = nullptr;
    BpeKind kind = BpeKind::Bytes;
    bool newline_run_lookup = false;
    std::vector<std::string> tokens; // as stored: normal tokens in the GPT-2 byte alphabet, or SPM-style text
    std::vector<TokenType> types;
    std::vector<std::string> pieces; // the bytes each token stands for
    std::unordered_map<std::string_view, int32_t> ids;
    std::vector<std::string> merges;
    std::unordered_map<MergeKey, int, MergeHash> ranks;
    std::vector<int32_t> specials; // longest text first
    std::vector<int32_t> eog;      // end of generation, sorted
    int32_t eos = -1;
    std::optional<int32_t> bos;
    bool add_bos = false;
    bool add_eos = false;

    int32_t find(std::string_view text) const {
        const auto it = ids.find(text);
        return it == ids.end() ? -1 : it->second;
    }

    void add_bigram(std::string_view word, Scratch& s, int left, int right) const {
        if (left < 0 || right < 0)
            return;
        const Symbol& l = s.symbols[left];
        const Symbol& r = s.symbols[right];
        const auto it = ranks.find({word.substr(l.offset, l.n), word.substr(r.offset, r.n)});
        if (it == ranks.end())
            return;
        s.queue.push_back({left, right, it->second, l.n + r.n});
        std::push_heap(s.queue.begin(), s.queue.end(), later);
    }

    // One pre-token, already in the byte alphabet (llama.cpp's llm_tokenizer_bpe_session::tokenize).
    void encode_word(std::string_view word, Scratch& s, std::vector<int32_t>& out) const {
        if (pre->ignore_merges) {
            if (const int32_t id = find(word); id >= 0) {
                out.push_back(id);
                return;
            }
        }
        s.symbols.clear();
        s.queue.clear();
        for (size_t offset = 0; offset < word.size();) {
            const size_t n = std::min(word.size() - offset, unicode::utf8_len(word[offset]));
            const int index = int(s.symbols.size());
            s.symbols.push_back({index - 1, offset + n == word.size() ? -1 : index + 1, uint32_t(offset), uint32_t(n)});
            offset += n;
        }
        for (int i = 1; i < int(s.symbols.size()); ++i)
            add_bigram(word, s, i - 1, i);

        while (!s.queue.empty()) {
            std::pop_heap(s.queue.begin(), s.queue.end(), later);
            const Bigram b = s.queue.back();
            s.queue.pop_back();
            Symbol& l = s.symbols[b.left];
            Symbol& r = s.symbols[b.right];
            if (l.n == 0 || r.n == 0 || l.n + r.n != b.size)
                continue; // stale
            l.n += r.n;
            r.n = 0;
            l.next = r.next;
            if (r.next >= 0)
                s.symbols[r.next].prev = b.left;
            add_bigram(word, s, l.prev, b.left);
            add_bigram(word, s, b.left, l.next);
        }

        for (const Symbol& sym : s.symbols) {
            if (sym.n == 0)
                continue;
            const std::string_view text = word.substr(sym.offset, sym.n);
            if (const int32_t id = find(text); id >= 0) {
                out.push_back(id);
                continue;
            }
            // Unknown symbol: llama.cpp looks up each of its bytes on its own, as a byte-alphabet character or as
            // a <0xXX> token.
            for (size_t j = 0; j < text.size(); ++j) {
                const int32_t id = kind == BpeKind::Bytes ? find(text.substr(j, 1))
                                                          : find(std::format("<0x{:02X}>", uint8_t(text[j])));
                if (id >= 0)
                    out.push_back(id);
            }
        }
    }

    // Text between special tokens: pre-tokenize, spell each pre-token in the vocab's alphabet, then BPE. SPM
    // style escapes spaces first and keeps raw UTF-8; with newline_run_lookup a run of newlines that is a vocab entry
    // is one token.
    void encode_text(std::string_view text, Scratch& s, std::vector<int32_t>& out) const {
        std::string escaped;
        if (kind == BpeKind::Spm) {
            escaped = text;
            replace_all(escaped, " ", kEscapedSpace);
            text = escaped;
        }
        s.cpts.clear();
        s.lengths.clear();
        unicode::decode_utf8(text, s.cpts);
        pre->split(s.cpts, s.lengths);
        size_t start = 0;
        std::string utf8;
        for (size_t len : s.lengths) {
            s.word.clear();
            bool only_newlines = true;
            for (size_t i = start; i < start + len; ++i) {
                utf8.clear();
                unicode::append_utf8(s.cpts[i], utf8);
                if (kind == BpeKind::Spm) {
                    s.word += utf8;
                    only_newlines = only_newlines && s.cpts[i] == '\n';
                    continue;
                }
                for (char c : utf8)
                    s.word += unicode::byte_to_char(uint8_t(c));
            }
            start += len;
            if (only_newlines && newline_run_lookup)
                if (const int32_t id = find(s.word); id >= 0) {
                    out.push_back(id);
                    continue;
                }
            encode_word(s.word, s, out);
        }
    }
};

Tokenizer::Tokenizer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
Tokenizer::~Tokenizer() = default;

Result<Tokenizer> Tokenizer::from_gguf(const GgufModel& model) {
    AM_TRY(const std::string kind, model.str("tokenizer.ggml.model"));
    std::string pre;
    if (model.has("tokenizer.ggml.pre")) {
        AM_TRY(pre, model.str("tokenizer.ggml.pre"));
    }
    const TextFamily* family = find_text_family(pre, kind);
    if (family == nullptr) {
        if (pre.empty())
            return make_error(
                "tokenizer: unsupported tokenizer.ggml.model '{}' without tokenizer.ggml.pre (supported: {})", kind,
                supported_tokenizer_names());
        return make_error("tokenizer: unsupported tokenizer.ggml.pre '{}' (supported: {})", pre,
                          supported_tokenizer_names());
    }
    return from_gguf(model, *family);
}

Result<Tokenizer> Tokenizer::from_gguf(const GgufModel& model, const TextFamily& family) {
    auto impl = std::make_unique<Impl>();
    Impl& t = *impl;

    AM_TRY(const std::string kind, model.str("tokenizer.ggml.model"));
    if (kind != family.tokenizer_model)
        return make_error("tokenizer: unsupported tokenizer.ggml.model '{}' (supported: {})", kind,
                          family.tokenizer_model);
    t.family = &family;
    t.pre = &family.pre;
    t.kind = family.bpe_kind;
    t.newline_run_lookup = family.newline_run_lookup;

    AM_TRY(t.tokens, model.strs("tokenizer.ggml.tokens"));
    const size_t n = t.tokens.size();
    if (n == 0 || n > size_t(INT32_MAX))
        return make_error("tokenizer: tokenizer.ggml.tokens has {} entries", n);

    t.types.assign(n, TokenType::Normal);
    if (model.has("tokenizer.ggml.token_type")) {
        AM_TRY(const std::vector<int64_t> types, model.ints("tokenizer.ggml.token_type"));
        if (types.size() < n)
            return make_error("tokenizer: {} token types for {} tokens", types.size(), n);
        for (size_t i = 0; i < n; ++i) {
            if (types[i] == int64_t(TokenType::Byte) && t.kind == BpeKind::Bytes)
                return make_error("tokenizer: token {} has the byte type, which gpt2 vocabs don't use", i);
            t.types[i] =
                types[i] >= 0 && types[i] <= int64_t(TokenType::Byte) ? TokenType(types[i]) : TokenType::Undefined;
        }
    }

    t.ids.reserve(n);
    t.pieces.resize(n);
    for (size_t i = 0; i < n; ++i) {
        std::string& text = t.tokens[i];
        if (text.empty())
            text = std::format("[EMPTY_{}]", i); // as llama.cpp
        const TokenType type = t.types[i];
        if (type == TokenType::Normal) {
            t.pieces[i] = text;
            if (t.kind == BpeKind::Bytes)
                t.pieces[i] = decode_token_text(text);
            else
                replace_all(t.pieces[i], kEscapedSpace, " ");
        } else if (type == TokenType::Byte) {
            const int byte = spm_byte_of(text);
            if (byte < 0)
                return make_error("tokenizer: byte token {} '{}' is not <0xXX>", i, text);
            t.pieces[i] = std::string(1, char(byte));
        } else if (type == TokenType::Control || type == TokenType::UserDefined || type == TokenType::Unknown)
            t.pieces[i] = text;
    }
    // After the loop: the views point into strings that no longer change. A duplicate text keeps the last id.
    for (size_t i = 0; i < n; ++i)
        t.ids[t.tokens[i]] = int32_t(i);

    AM_TRY(t.merges, model.strs("tokenizer.ggml.merges"));
    t.ranks.reserve(t.merges.size());
    for (size_t i = 0; i < t.merges.size(); ++i) {
        const std::string_view m = t.merges[i];
        const size_t sep = m.empty() ? m.npos : m.find(' ', 1);
        const MergeKey key = sep == m.npos ? MergeKey{} : MergeKey{m.substr(0, sep), m.substr(sep + 1)};
        t.ranks.emplace(key, int(i)); // a duplicate keeps its first rank
    }

    auto token_id = [&](std::string_view key) -> Result<std::optional<int32_t>> {
        if (!model.has(key))
            return std::optional<int32_t>{};
        AM_TRY(const uint64_t id, model.u64(key));
        if (id >= n)
            return make_error("tokenizer: {} = {} is outside the vocab ({} tokens)", key, id, n);
        return std::optional<int32_t>(int32_t(id));
    };
    AM_TRY(const std::optional<int32_t> eos, token_id("tokenizer.ggml.eos_token_id"));
    if (!eos)
        return make_error("tokenizer: tokenizer.ggml.eos_token_id is missing");
    t.eos = *eos;
    AM_TRY(t.bos, token_id("tokenizer.ggml.bos_token_id"));
    if (model.has("tokenizer.ggml.add_bos_token")) {
        AM_TRY(t.add_bos, model.boolean("tokenizer.ggml.add_bos_token"));
    }
    if (model.has("tokenizer.ggml.add_eos_token")) {
        AM_TRY(t.add_eos, model.boolean("tokenizer.ggml.add_eos_token"));
    }
    // llama.cpp forces BOS for gemma4 whose GGUFs may say otherwise (PR 21500).
    t.add_bos = t.add_bos || family.force_bos;
    if (t.add_bos && !t.bos)
        return make_error("tokenizer: add_bos_token is set but tokenizer.ggml.bos_token_id is missing");

    // End of generation as llama.cpp's llama_vocab sets it: EOS, EOT and EOM plus the family's extra token texts.
    t.eog.push_back(t.eos);
    for (const char* key : {"tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"}) {
        AM_TRY(const std::optional<int32_t> id, token_id(key));
        if (id)
            t.eog.push_back(*id);
    }
    for (std::string_view text : family.eog_texts)
        if (const int32_t id = t.find(text); id >= 0) {
            t.eog.push_back(id);
            // llama.cpp adds the control attribute to these where the GGUF types them as plain text (gemma4's "<eos>").
            if (t.types[id] != TokenType::Control && t.types[id] != TokenType::UserDefined &&
                t.types[id] != TokenType::Unknown) {
                t.types[id] = TokenType::Control;
                t.pieces[id] = t.tokens[id];
            }
        }
    std::ranges::sort(t.eog);
    t.eog.erase(std::unique(t.eog.begin(), t.eog.end()), t.eog.end());

    for (size_t i = 0; i < n; ++i)
        if (t.types[i] == TokenType::Control || t.types[i] == TokenType::UserDefined ||
            t.types[i] == TokenType::Unknown)
            t.specials.push_back(int32_t(i));
    std::stable_sort(t.specials.begin(), t.specials.end(),
                     [&](int32_t a, int32_t b) { return t.tokens[a].size() > t.tokens[b].size(); });

    return Tokenizer(std::move(impl));
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special, bool add_special) const {
    const Impl& t = *impl_;
    std::vector<int32_t> out;
    if (t.add_bos && add_special)
        out.push_back(*t.bos);

    // Split out special-token text, longest token first (llama.cpp's tokenizer_st_partition). A fragment is
    // a token id, or text with id -1. User-defined tokens are split out even without parse_special.
    struct Fragment {
        size_t offset;
        size_t length;
        int32_t id;
    };
    std::vector<Fragment> fragments;
    if (!text.empty())
        fragments.push_back({0, text.size(), -1});
    std::vector<Fragment> next;
    for (const int32_t special : t.specials) {
        if (!parse_special && t.types[special] != TokenType::UserDefined)
            continue;
        const std::string_view needle = t.tokens[special];
        next.clear();
        for (const Fragment& f : fragments) {
            if (f.id >= 0) {
                next.push_back(f);
                continue;
            }
            const size_t end = f.offset + f.length;
            size_t pos = f.offset;
            while (true) {
                const size_t match = text.substr(0, end).find(needle, pos);
                if (match == text.npos)
                    break;
                if (match > pos)
                    next.push_back({pos, match - pos, -1});
                next.push_back({match, needle.size(), special});
                pos = match + needle.size();
            }
            if (pos < end)
                next.push_back({pos, end - pos, -1});
        }
        fragments.swap(next);
    }

    Scratch scratch;
    for (const Fragment& f : fragments) {
        if (f.id >= 0)
            out.push_back(f.id);
        else
            t.encode_text(text.substr(f.offset, f.length), scratch, out);
    }
    if (t.add_eos && add_special)
        out.push_back(t.eos);
    return out;
}

std::string_view Tokenizer::token_to_piece(int32_t id) const {
    return id >= 0 && size_t(id) < impl_->pieces.size() ? std::string_view(impl_->pieces[id]) : std::string_view();
}

int32_t Tokenizer::vocab_size() const {
    return int32_t(impl_->tokens.size());
}
bool Tokenizer::adds_bos() const {
    return impl_->add_bos;
}
bool Tokenizer::adds_eos() const {
    return impl_->add_eos;
}
const TextFamily& Tokenizer::family() const {
    return *impl_->family;
}
int32_t Tokenizer::eos() const {
    return impl_->eos;
}
const std::vector<int32_t>& Tokenizer::end_of_generation() const {
    return impl_->eog;
}
std::optional<int32_t> Tokenizer::bos() const {
    return impl_->bos;
}

bool Tokenizer::is_special(int32_t id) const {
    if (id < 0 || size_t(id) >= impl_->types.size())
        return false;
    const TokenType type = impl_->types[id];
    return type == TokenType::Control || type == TokenType::UserDefined || type == TokenType::Unknown;
}

std::optional<int32_t> Tokenizer::id_of(std::string_view special_text) const {
    const int32_t id = impl_->find(special_text);
    return is_special(id) ? std::optional<int32_t>(id) : std::nullopt;
}

std::string Detokenizer::push(int32_t id) {
    pending_ += tokenizer_->token_to_piece(id);
    return take(false);
}

std::string Detokenizer::flush() {
    return take(true);
}

// Emits every complete, valid character of pending_; keeps an incomplete one at the end unless at_end.
std::string Detokenizer::take(bool at_end) {
    static constexpr std::string_view replacement = "\xef\xbf\xbd";
    std::string out;
    const size_t n = pending_.size();
    size_t i = 0;
    while (i < n) {
        const uint8_t lead = uint8_t(pending_[i]);
        const size_t len = lead < 0x80                    ? 1
                           : lead >= 0xc2 && lead <= 0xdf ? 2
                           : lead >= 0xe0 && lead <= 0xef ? 3
                           : lead >= 0xf0 && lead <= 0xf4 ? 4
                                                          : 0;
        if (len == 0) {
            out += replacement;
            ++i;
            continue;
        }
        // Continuation bytes are 80..BF; the second byte is narrower where needed to rule out overlong forms,
        // surrogates and codepoints above U+10FFFF.
        bool bad = false;
        size_t k = 1;
        for (; k < len && i + k < n; ++k) {
            const uint8_t c = uint8_t(pending_[i + k]);
            uint8_t lo = 0x80;
            uint8_t hi = 0xbf;
            if (k == 1) {
                lo = lead == 0xe0 ? 0xa0 : lead == 0xf0 ? 0x90 : lo;
                hi = lead == 0xed ? 0x9f : lead == 0xf4 ? 0x8f : hi;
            }
            if (c < lo || c > hi) {
                bad = true;
                break;
            }
        }
        if (bad) {
            out += replacement;
            ++i;
            continue;
        }
        if (k < len) { // the character continues in a later token
            if (at_end) {
                out += replacement;
                i = n;
            }
            break;
        }
        out.append(pending_, i, len);
        i += len;
    }
    pending_.erase(0, i);
    return out;
}

} // namespace am
