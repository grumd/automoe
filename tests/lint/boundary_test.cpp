// Module boundary lint (AGENTS.md "Clean boundaries"). Scans src/ and enforces:
// - family-private headers (model/<family>/...) are included only from inside that family;
// - kernels/arch/ headers are included only from kernels/arch/ and model families, plus the listed exceptions;
// - feature identifiers (Qwen4, PLE, MTP, DFlash, QSA, GDN, HC, NemoChonk, GDP, DSA, wide residual) in generic
//   modules never grow: each file's count is capped by tests/lint/boundary_allowlist.txt, a ratchet that only goes
//   down.
// AUTOMOE_LINT_UPDATE=1 rewrites the allowlist from the current tree (run it after removing leaks).

#include <doctest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

const fs::path kRoot = AUTOMOE_SOURCE_DIR;
const fs::path kAllowlist = kRoot / "tests/lint/boundary_allowlist.txt";

// Modules that must stay model-agnostic. kernels/arch is excluded below by path; the model API is added there.
const std::set<std::string> kGeneric = {"base", "gguf", "gpu", "kernels", "runtime", "engine", "text", "server", "app"};

// Files that still break an include rule. The migration removes them; these lists only shrink.
const std::set<std::string> kFamilyIncludeExceptions = {};
// The app registry is the one generic file that lists model families, so it includes their loaders by design.
const std::set<std::string> kFamilyRegistry = {"app/registry.cpp"};
const std::set<std::string> kArchIncludeExceptions = {};

struct SourceFile {
    std::string rel; // relative to src/, '/'-separated
    std::string module;
    std::string text;
};

std::vector<SourceFile> scan_src() {
    std::vector<SourceFile> out;
    const fs::path src = kRoot / "src";
    for (const auto& e : fs::recursive_directory_iterator(src)) {
        if (!e.is_regular_file())
            continue;
        const std::string ext = e.path().extension().string();
        if (ext != ".cpp" && ext != ".h" && ext != ".cu" && ext != ".cuh")
            continue;
        SourceFile f;
        f.rel = fs::relative(e.path(), src).generic_string();
        f.module = f.rel.substr(0, f.rel.find('/'));
        std::ifstream in(e.path(), std::ios::binary);
        std::ostringstream ss;
        ss << in.rdbuf();
        f.text = ss.str();
        out.push_back(std::move(f));
    }
    std::sort(out.begin(), out.end(), [](const SourceFile& a, const SourceFile& b) { return a.rel < b.rel; });
    return out;
}

std::vector<std::string> includes_of(const std::string& text) {
    static const std::regex re(R"re(^\s*#\s*include\s+"([^"]+)")re", std::regex::multiline);
    std::vector<std::string> out;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), re); it != std::sregex_iterator(); ++it)
        out.push_back((*it)[1].str());
    return out;
}

// The model family a src/-relative path belongs to ("qwen4" for model/qwen4/...), or "" outside a family.
std::string family_of(const std::string& rel) {
    if (!rel.starts_with("model/"))
        return {};
    const size_t slash = rel.find('/', 6);
    return slash == std::string::npos ? std::string() : rel.substr(6, slash - 6);
}

// Generic code: the generic modules minus kernels/arch, the registries and text/families/, plus the model API
// (src/model/ outside any family).
bool is_generic(const SourceFile& f) {
    // The registries list families by name, and text/families/ is family code.
    if (kFamilyRegistry.contains(f.rel) || f.rel.starts_with("text/families/"))
        return false;
    if (f.module == "model")
        return family_of(f.rel).empty();
    return kGeneric.contains(f.module) && !f.rel.starts_with("kernels/arch/");
}

// Code without comments and string literals, so prose about a feature does not count as a leak.
std::string strip_comments(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '/') {
            while (i < s.size() && s[i] != '\n')
                ++i;
            if (i < s.size())
                out += '\n';
        } else if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.size() && !(s[i] == '*' && s[i + 1] == '/'))
                ++i;
            ++i;
        } else if (s[i] == '"') {
            out += '"';
            ++i;
            while (i < s.size() && s[i] != '"' && s[i] != '\n') {
                if (s[i] == '\\')
                    ++i;
                ++i;
            }
            out += '"';
        } else {
            out += s[i];
        }
    }
    return out;
}

int feature_identifiers(const std::string& text) {
    // The same terms as the architecture map's leak count, minus vision (images are a generic input kind).
    // gemma must end the word or go on with a digit or underscore: GemmArgs (a GEMM argument struct) is not a leak.
    static const std::regex re(
        R"(\b(qwen[a-z0-9_]*|ple[a-z0-9_]*|engram[a-z0-9_]*|mtp[a-z0-9_]*|nextn[a-z0-9_]*|dflash[a-z0-9_]*|gemma(?:[0-9_][a-z0-9_]*)?)"
        R"(|qsa[a-z0-9_]*|indexer[a-z0-9_]*|compress_ratio|gdn[a-z0-9_]*|hc_[a-z0-9_]+|hyper_conn[a-z0-9_]*)"
        R"(|nemochonk[a-z0-9_]*|gdp[a-z0-9_]*|dsa[a-z0-9_]*|wide_residual[a-z0-9_]*)\b)",
        std::regex::icase);
    const std::string code = strip_comments(text);
    return int(std::distance(std::sregex_iterator(code.begin(), code.end(), re), std::sregex_iterator()));
}

std::map<std::string, int> read_allowlist() {
    std::map<std::string, int> out;
    std::ifstream in(kAllowlist);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream ls(line);
        std::string file;
        int n = 0;
        if (ls >> file >> n)
            out[file] = n;
    }
    return out;
}

} // namespace

TEST_CASE("family-private headers are included only inside their family") {
    for (const SourceFile& f : scan_src()) {
        for (const std::string& inc : includes_of(f.text)) {
            const std::string fam = family_of(inc);
            if (fam.empty() || !fs::is_directory(kRoot / "src/model" / fam) ||
                kFamilyIncludeExceptions.contains(f.rel) || kFamilyRegistry.contains(f.rel))
                continue;
            INFO(f.rel << " includes " << inc);
            CHECK(family_of(f.rel) == fam);
        }
    }
}

TEST_CASE("kernels/arch is included only from kernels/arch and model families") {
    for (const SourceFile& f : scan_src()) {
        if (f.rel.starts_with("kernels/arch/") || !family_of(f.rel).empty() || kArchIncludeExceptions.contains(f.rel))
            continue;
        for (const std::string& inc : includes_of(f.text)) {
            INFO(f.rel << " includes " << inc);
            CHECK_FALSE(inc.starts_with("kernels/arch/"));
        }
    }
}

TEST_CASE("feature identifiers in generic modules do not grow") {
    std::map<std::string, int> now;
    for (const SourceFile& f : scan_src())
        if (is_generic(f))
            if (const int n = feature_identifiers(f.text); n > 0)
                now[f.rel] = n;

    if (const char* u = std::getenv("AUTOMOE_LINT_UPDATE"); u != nullptr && std::string(u) == "1") {
        std::ofstream out(kAllowlist, std::ios::trunc);
        int total = 0;
        for (const auto& [file, n] : now)
            total += n;
        out << "# Feature identifiers per generic src/ file (tests/lint/boundary_test.cpp). Counts only go down.\n"
            << "# Regenerate with AUTOMOE_LINT_UPDATE=1 build/release/bin/boundary_lint. Total: " << total << "\n";
        for (const auto& [file, n] : now)
            out << file << ' ' << n << '\n';
        MESSAGE("allowlist rewritten: " << now.size() << " files, " << total << " identifiers");
        return;
    }

    const std::map<std::string, int> allowed = read_allowlist();
    REQUIRE_MESSAGE(!allowed.empty(), "missing " << kAllowlist.string());
    for (const auto& [file, n] : now) {
        const auto it = allowed.find(file);
        const int cap = it == allowed.end() ? 0 : it->second;
        INFO(file << ": " << n << " feature identifiers, allowlist cap " << cap);
        CHECK(n <= cap);
    }
    // A file that dropped below its cap must lower it, so the ratchet keeps the gain.
    for (const auto& [file, cap] : allowed) {
        const auto it = now.find(file);
        const int n = it == now.end() ? 0 : it->second;
        INFO(file << ": cap " << cap << " but only " << n << " left; rerun with AUTOMOE_LINT_UPDATE=1");
        CHECK(n >= cap);
    }
}
