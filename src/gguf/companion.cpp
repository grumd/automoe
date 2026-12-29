// Split-file expansion and companion resolution (PLE engram table, MTP pack, mmproj vision projector).
#include "base/log.h"
#include "base/time.h"
#include "gguf/gguf_internal.h"

#include <algorithm>
#include <cerrno>
#include <format>
#include <sys/stat.h>
#include <unordered_set>

namespace am {

namespace {

using namespace gguf_detail;

constexpr std::string_view kPleTensor = "per_layer_token_embd.weight";
constexpr std::string_view kWeightSuffix = ".weight";
constexpr std::string_view kScaleSuffix = ".scale";
constexpr std::string_view kInputScaleSuffix = ".input_scale";

// If `name` is `<stem>.scale` or `<stem>.input_scale`, returns `<stem>`; else empty.
std::string_view sidecar_stem(std::string_view name) {
    if (name.ends_with(kInputScaleSuffix))
        return name.substr(0, name.size() - kInputScaleSuffix.size());
    if (name.ends_with(kScaleSuffix))
        return name.substr(0, name.size() - kScaleSuffix.size());
    return {};
}

// Numbered split parts end in "-00001-of-0000N.gguf", as llama.cpp's llama_split_path writes them.
constexpr std::string_view kSplitFirst = "-00001-of-", kSplitExt = ".gguf";
constexpr size_t kSplitTail = kSplitFirst.size() + 5 + kSplitExt.size();

// N for the first part of a numbered split, else 0.
int first_split_count(std::string_view path) {
    if (path.size() <= kSplitTail || !path.ends_with(kSplitExt) ||
        !path.substr(path.size() - kSplitTail).starts_with(kSplitFirst))
        return 0;
    int n = 0;
    for (char ch : path.substr(path.size() - 5 - kSplitExt.size(), 5)) {
        if (ch < '0' || ch > '9')
            return 0;
        n = n * 10 + (ch - '0');
    }
    return n;
}

// general.type == value, when present and a string. Other files are not companions of that kind.
bool general_type_is(const ParsedFile& f, std::string_view value) {
    const MetaValue* v = find(f.meta, "general.type");
    return v != nullptr && !v->is_array && v->type == GgufType::Str && as_chars(v->raw) == value;
}

// Whether a file carries a vision encoder: clip.has_vision_encoder true, or a positive clip.vision.block_count
// (the two spellings llama.cpp accepts).
Result<bool> has_vision_encoder(const ParsedFile& f) {
    if (const MetaValue* v = find(f.meta, "clip.has_vision_encoder")) {
        if (v->is_array || v->type != GgufType::Bool)
            return wrong_type(*v, "bool");
        if (v->raw[0] != std::byte{0})
            return true;
    }
    if (const MetaValue* v = find(f.meta, "clip.vision.block_count")) {
        if (v->is_array || !is_int(v->type))
            return wrong_type(*v, "an integer");
        AM_TRY(int64_t n, int_at(*v, 0));
        if (n > 0)
            return true;
    }
    return false;
}

} // namespace

Result<GgufModel> GgufModel::open(std::span<const std::string> paths) {
    const Stopwatch timer;
    if (paths.empty())
        return make_error("no GGUF files given");
    auto impl = std::make_unique<Impl>();

    // The main set is one file or the parts of a numbered split; the other paths are companions. A lone
    // "-00001-of-00001" file is not a split set, as in llama.cpp.
    const int n_split = first_split_count(paths[0]);
    std::vector<std::string> main;
    if (n_split > 1) {
        const std::string_view prefix = std::string_view(paths[0]).substr(0, paths[0].size() - kSplitTail);
        for (int i = 0; i < n_split; ++i)
            main.push_back(std::format("{}-{:05}-of-{:05}.gguf", prefix, i + 1, n_split));
    } else {
        main.push_back(paths[0]);
    }

    // A part other than the first may be absent: the last part is often just the PLE table, and a user who
    // supplies the engram file instead should not have to download it. The tensor count below verifies that
    // the remaining files still hold everything the split declares.
    std::vector<int> shard; // the split index of each opened main file
    std::vector<std::string> missing;
    std::vector<ParsedFile> parsed;
    for (size_t i = 0; i < main.size(); ++i) {
        auto file = OpenedFile::open(main[i]);
        if (!file) {
            struct stat st{};
            const bool absent = ::stat(main[i].c_str(), &st) != 0 && errno == ENOENT;
            if (i == 0 || !absent)
                return file.error();
            missing.push_back(main[i]);
            continue;
        }
        shard.push_back(int(i));
        impl->paths.push_back(main[i]);
        impl->files.push_back(std::move(file).value());
        OpenedFile& cur = impl->files.back();
        auto p = parse_file(cur.bytes(), int(impl->paths.size() - 1), cur.fd());
        if (!p)
            return make_error("{}: {}", impl->paths.back(), p.error().message);
        cur.trim_to_header(p.value().data_start);
        parsed.push_back(std::move(p).value());
    }
    const size_t n_main = impl->paths.size();
    impl->paths.insert(impl->paths.end(), paths.begin() + 1, paths.end());

    for (size_t i = n_main; i < impl->paths.size(); ++i) {
        AM_TRY(OpenedFile file, OpenedFile::open(impl->paths[i]));
        impl->files.push_back(std::move(file));
        OpenedFile& cur = impl->files.back();
        auto p = parse_file(cur.bytes(), int(i), cur.fd());
        if (!p)
            return make_error("{}: {}", impl->paths[i], p.error().message);
        cur.trim_to_header(p.value().data_start);
        parsed.push_back(std::move(p).value());
    }

    // A split part opened under another name would otherwise load as a partial model.
    if (find(parsed[0].meta, "split.count")) {
        auto count = get_u64(parsed[0].meta, "split.count");
        if (!count)
            return make_error("{}: {}", impl->paths[0], count.error().message);
        const size_t expected = n_split > 1 ? size_t(n_split) : n_main;
        if (count.value() != expected)
            return make_error("{}: split.count is {}, but {} part(s) were opened; open the split by its "
                              "-00001-of-{:05}.gguf part",
                              impl->paths[0], count.value(), expected, count.value());
    }

    if (n_split > 1) {
        for (size_t i = 0; i < n_main; ++i) {
            auto no = get_u64(parsed[i].meta, "split.no");
            if (!no)
                return make_error("{}: {}", impl->paths[i], no.error().message);
            if (no.value() != size_t(shard[i]))
                return make_error("{}: split.no is {}, expected {}", impl->paths[i], no.value(), shard[i]);
        }
        if (missing.empty() && find(parsed[0].meta, "split.tensors.count")) {
            size_t found = 0;
            for (size_t i = 0; i < n_main; ++i)
                found += parsed[i].tensors.size();
            AM_TRY(uint64_t declared, get_u64(parsed[0].meta, "split.tensors.count"));
            if (declared != found)
                return make_error("{}: split.tensors.count is {}, but the {} parts hold {} tensors", impl->paths[0],
                                  declared, n_main, found);
        }
    }

    // Companion kinds: a PLE-only file (the engram table), an MTP pack (a standalone draft file, recognized by
    // its .nextn. tensors), a DFly2.1 drafter companion (recognized by its dfly. tensors), and a vision projector
    // (general.type = "mmproj"). The pack's blk tensors replace the main set's and its own token_embd/output
    // replicas are dropped. The projector only adds tensors; its metadata is kept apart from the main file's.
    std::vector<char> ple_only(parsed.size(), 0);
    std::vector<char> pack(parsed.size(), 0);
    std::vector<char> mmproj(parsed.size(), 0);
    std::vector<char> dfly(parsed.size(), 0);
    int mmproj_index = -1;
    std::unordered_set<std::string> replaced_stems;
    std::unordered_set<std::string> companion_sidecars;
    constexpr std::string_view kTableStem = kPleTensor.substr(0, kPleTensor.size() - kWeightSuffix.size());
    for (size_t i = n_main; i < parsed.size(); ++i) {
        const auto& ts = parsed[i].tensors;
        const bool table_only =
            std::ranges::any_of(ts, [](const TensorInfo& t) { return t.name == kPleTensor; }) &&
            std::ranges::all_of(ts, [](const TensorInfo& t) {
                return t.name == kPleTensor ||
                       (t.name.ends_with(kScaleSuffix) && sidecar_stem(t.name) == kTableStem);
            });
        ple_only[i] = table_only;
        bool has_dfly = false;
        for (const TensorInfo& t : parsed[i].tensors) {
            if (t.name.find(".nextn.") != std::string::npos)
                pack[i] = 1;
            if (t.name.starts_with("dfly."))
                has_dfly = true;
        }
        if (general_type_is(parsed[i], "mmproj")) {
            auto encoder = has_vision_encoder(parsed[i]);
            if (!encoder)
                return make_error("{}: {}", impl->paths[i], encoder.error().message);
            if (!encoder.value())
                return make_error("{}: general.type is mmproj but the file has no vision encoder "
                                  "(clip.has_vision_encoder is not true and clip.vision.block_count is not positive)",
                                  impl->paths[i]);
            if (pack[i])
                return make_error(
                    "{}: is both a vision projector (general.type mmproj) and an MTP pack (.nextn. tensors)",
                    impl->paths[i]);
            if (mmproj_index >= 0)
                return make_error("more than one mmproj companion: {} and {}", impl->paths[size_t(mmproj_index)],
                                  impl->paths[i]);
            mmproj_index = int(i);
            mmproj[i] = 1;
            continue;
        }
        if (has_dfly && !pack[i])
            dfly[i] = 1;
        // Record every main-set weight stem this companion replaces, plus any sidecars it brings itself.
        if (table_only) {
            replaced_stems.emplace(kTableStem);
            for (const TensorInfo& t : ts)
                if (!sidecar_stem(t.name).empty())
                    companion_sidecars.insert(t.name);
        } else if (pack[i]) {
            for (const TensorInfo& t : ts) {
                if (!t.name.starts_with("blk."))
                    continue;
                if (t.name.ends_with(kWeightSuffix))
                    replaced_stems.emplace(t.name.substr(0, t.name.size() - kWeightSuffix.size()));
                else if (!sidecar_stem(t.name).empty())
                    companion_sidecars.insert(t.name);
            }
        }
    }

    size_t n_dropped = 0;
    for (size_t i = 0; i < parsed.size(); ++i) {
        for (TensorInfo& t : parsed[i].tensors) {
            // Drop main-set .scale / .input_scale sidecars whose weight a companion replaces without providing its own
            // replacement sidecar (if the companion provides one, the duplicate branch below replaces it in place).
            if (i < n_main && !replaced_stems.empty()) {
                const std::string_view stem = sidecar_stem(t.name);
                if (!stem.empty() && replaced_stems.contains(std::string(stem)) &&
                    !companion_sidecars.contains(t.name)) {
                    log_info("gguf: {} of {} dropped with the tensor it scales", t.name, impl->paths[i]);
                    ++n_dropped;
                    continue;
                }
            }
            const auto [it, inserted] = impl->index.try_emplace(t.name, impl->tensors.size());
            if (inserted) {
                impl->tensors.push_back(std::move(t));
                continue;
            }
            TensorInfo& old = impl->tensors[it->second];
            const bool from_main = size_t(old.file_index) < n_main;
            if (from_main && (ple_only[i] || (pack[i] && t.name.starts_with("blk.")))) {
                log_info("gguf: {} replaces {} of {}", impl->paths[i], t.name, impl->paths[size_t(old.file_index)]);
                old = std::move(t);
            } else if (from_main && pack[i] && t.name == "output.weight" && t.bytes < old.bytes) {
                const std::string alias = "nextn.output.weight";
                const auto [ait, ains] = impl->index.try_emplace(alias, impl->tensors.size());
                if (!ains) {
                    const TensorInfo& existing = impl->tensors[ait->second];
                    return make_error("tensor '{}' is in both {} and {}", alias,
                                      impl->paths[size_t(existing.file_index)], impl->paths[i]);
                }
                log_info("gguf: {} keeps {} as {} (narrower than {})", impl->paths[i], t.name, alias,
                         impl->paths[size_t(old.file_index)]);
                t.name = alias;
                impl->tensors.push_back(std::move(t));
            } else if (from_main && pack[i]) {
                log_info("gguf: {} keeps {} of {} (mtp pack copy dropped)", impl->paths[i], t.name,
                         impl->paths[size_t(old.file_index)]);
            } else {
                return make_error("tensor '{}' is in both {} and {}", t.name, impl->paths[size_t(old.file_index)],
                                  impl->paths[i]);
            }
        }
    }

    // A missing part is tolerated only when the merged model still reaches the split's declared tensor count:
    // another file must hold what the part held. The mmproj's own tensors do not count towards that total.
    if (!missing.empty()) {
        std::string absent;
        for (const std::string& p : missing)
            absent += (absent.empty() ? "" : ", ") + p;
        size_t merged = n_dropped;
        for (const TensorInfo& t : impl->tensors)
            if (int(t.file_index) != mmproj_index && !dfly[size_t(t.file_index)])
                ++merged;
        if (find(parsed[0].meta, "split.tensors.count")) {
            AM_TRY(uint64_t declared, get_u64(parsed[0].meta, "split.tensors.count"));
            if (merged < declared)
                return make_error("{} is missing, and the other files hold {} of the {} tensors the split declares; "
                                  "supply the part or a file that holds its tensors",
                                  absent, merged, declared);
            log_warn("gguf: {} is missing; the merged model has {} tensors, the split declares {}", absent, merged,
                     declared);
        } else {
            log_warn("gguf: {} is missing; the split declares no tensor count, loading without it", absent);
        }
    }

    // Like llama.cpp, a companion's declared count is only a hint (the engram file declares its model's count).
    // A mmproj's count is its own 334, so it is not compared with the combined model.
    for (size_t i = n_main; i < parsed.size(); ++i) {
        if (mmproj[i] || dfly[i])
            continue;
        auto declared = get_u64(parsed[i].meta, "split.tensors.count");
        if (declared && declared.value() != impl->tensors.size())
            log_info("gguf: {} declares split.tensors.count {}, the model has {} tensors", impl->paths[i],
                     declared.value(), impl->tensors.size());
    }

    size_t arch_file = parsed.size();
    for (size_t i = 0; i < parsed.size(); ++i) {
        const MetaValue* arch_val = find(parsed[i].meta, "general.architecture");
        if (!arch_val)
            continue;
        if (arch_file < parsed.size()) {
            // Secondary split shards from community tools sometimes restate the same general.architecture.
            const MetaValue* first_arch = find(parsed[arch_file].meta, "general.architecture");
            const bool same_split_arch = i < n_main && first_arch != nullptr && !arch_val->is_array &&
                                         !first_arch->is_array && arch_val->type == GgufType::Str &&
                                         first_arch->type == GgufType::Str &&
                                         as_chars(arch_val->raw) == as_chars(first_arch->raw);
            // A PLE-only companion, an MTP pack, a DFly companion or a mmproj may restate the main arch.
            if (same_split_arch || (i >= n_main && (ple_only[i] || pack[i] || mmproj[i] || dfly[i])))
                continue;
            return make_error("both {} and {} define general.architecture", impl->paths[arch_file], impl->paths[i]);
        }
        arch_file = i;
    }
    if (arch_file == parsed.size())
        return make_error("none of the files defines general.architecture (first: {})", impl->paths[0]);
    impl->meta = std::move(parsed[arch_file].meta);
    for (size_t i = n_main; i < parsed.size(); ++i) {
        if (!dfly[i])
            continue;
        for (MetaValue& mv : parsed[i].meta) {
            if (mv.key.starts_with("hy_v4_flash.dfly.") && find(impl->meta, mv.key) == nullptr)
                impl->meta.push_back(std::move(mv));
        }
    }
    if (mmproj_index >= 0) {
        impl->mmproj_file = mmproj_index;
        impl->mmproj_meta = std::move(parsed[size_t(mmproj_index)].meta);
    }
    auto arch = get_str(impl->meta, "general.architecture");
    if (!arch)
        return make_error("{}: {}", impl->paths[arch_file], arch.error().message);
    impl->arch = arch.value();

    log_info("gguf: {} file(s), {} tensors, {}, {:.1f} ms", impl->paths.size(), impl->tensors.size(), impl->arch,
             timer.elapsed_ms());
    return GgufModel(std::move(impl));
}

Result<std::string> GgufModel::peek_arch(const std::string& path) {
    AM_TRY(OpenedFile f, OpenedFile::open(path));
    AM_TRY(ParsedFile parsed, parse_file(f.bytes(), 0, f.fd()));
    if (!find(parsed.meta, "general.architecture"))
        return std::string{};
    AM_TRY(std::string_view arch, get_str(parsed.meta, "general.architecture"));
    return std::string(arch);
}

} // namespace am
