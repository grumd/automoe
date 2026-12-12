// GGUF v3 reader. Format and validation follow ggml's reader (ggml/src/gguf.cpp); split and companion rules
// follow llama.cpp's model loader (src/llama-model-loader.cpp), both at llama.cpp c59af87cb.
#include "gguf/gguf.h"

#include "base/log.h"
#include "base/time.h"

#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <functional>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace am {

static_assert(std::endian::native == std::endian::little, "GGUF data is read in place: little-endian hosts only");

namespace {

constexpr uint32_t kGgufVersion = 3;
constexpr uint64_t kDefaultAlignment = 32;
constexpr std::string_view kPleTensor = "per_layer_token_embd.weight";

template <class T>
T load(const std::byte* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

std::string_view as_chars(std::span<const std::byte> s) {
    return {reinterpret_cast<const char*>(s.data()), s.size()};
}

// A read-only mapping of a whole file.
class MappedFile {
public:
    static Result<MappedFile> open(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            return make_error("cannot open {}: {}", path, std::strerror(errno));
        struct stat st{};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            ::close(fd);
            return make_error("cannot open {}: not a regular file", path);
        }
        const size_t size = size_t(st.st_size);
        void* p = size > 0 ? mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0) : nullptr;
        const int err = errno;
        ::close(fd);
        if (p == MAP_FAILED)
            return make_error("cannot mmap {}: {}", path, std::strerror(err));
        return MappedFile({static_cast<const std::byte*>(p), size});
    }

    MappedFile(MappedFile&& o) noexcept : bytes_(std::exchange(o.bytes_, {})) {}
    MappedFile& operator=(MappedFile&&) = delete;
    ~MappedFile() {
        if (!bytes_.empty())
            munmap(const_cast<std::byte*>(bytes_.data()), bytes_.size());
    }

    std::span<const std::byte> bytes() const { return bytes_; }

private:
    explicit MappedFile(std::span<const std::byte> bytes) : bytes_(bytes) {}
    std::span<const std::byte> bytes_;
};

// Bounds-checked sequential reads over a file's bytes.
class Cursor {
public:
    explicit Cursor(std::span<const std::byte> bytes) : bytes_(bytes) {}

    uint64_t pos() const { return pos_; }
    uint64_t remaining() const { return bytes_.size() - pos_; }
    std::span<const std::byte> since(uint64_t start) const { return bytes_.subspan(start, pos_ - start); }

    Result<std::span<const std::byte>> bytes(uint64_t n, std::string_view what) {
        if (n > remaining())
            return make_error("truncated: {} needs {} bytes at offset {}, the file has {}", what, n, pos_,
                              bytes_.size());
        auto s = bytes_.subspan(pos_, n);
        pos_ += n;
        return s;
    }

    template <class T>
    Result<T> get(std::string_view what) {
        AM_TRY(auto s, bytes(sizeof(T), what));
        return load<T>(s.data());
    }

    Result<std::string_view> str(std::string_view what) {
        AM_TRY(uint64_t n, get<uint64_t>(what));
        AM_TRY(auto s, bytes(n, what));
        return as_chars(s);
    }

private:
    std::span<const std::byte> bytes_;
    uint64_t pos_ = 0;
};

uint64_t scalar_size(GgufType t) {
    switch (t) {
    case GgufType::U8:
    case GgufType::I8:
    case GgufType::Bool:
        return 1;
    case GgufType::U16:
    case GgufType::I16:
        return 2;
    case GgufType::U32:
    case GgufType::I32:
    case GgufType::F32:
        return 4;
    case GgufType::U64:
    case GgufType::I64:
    case GgufType::F64:
        return 8;
    case GgufType::Str:
    case GgufType::Array:
        break;
    }
    return 0;
}

bool is_int(GgufType t) {
    switch (t) {
    case GgufType::U8:
    case GgufType::I8:
    case GgufType::U16:
    case GgufType::I16:
    case GgufType::U32:
    case GgufType::I32:
    case GgufType::U64:
    case GgufType::I64:
        return true;
    default:
        return false;
    }
}

std::string type_str(const MetaValue& v) {
    return v.is_array ? std::format("arr[{}]", gguf_type_name(v.type)) : std::string(gguf_type_name(v.type));
}

Error wrong_type(const MetaValue& v, std::string_view expected) {
    return make_error("metadata key '{}' has type {}, expected {}", v.key, type_str(v), expected);
}

template <class T>
Error does_not_fit(const MetaValue& v, T value, std::string_view target) {
    return make_error("metadata key '{}' ({}) holds {}, which does not fit {}", v.key, type_str(v), value, target);
}

// Element i of an integer value, widened to int64 or uint64; values that don't fit fail.
Result<int64_t> int_at(const MetaValue& v, uint64_t i) {
    const std::byte* p = v.raw.data() + i * scalar_size(v.type);
    switch (v.type) {
    case GgufType::U8:
        return int64_t(load<uint8_t>(p));
    case GgufType::I8:
        return int64_t(load<int8_t>(p));
    case GgufType::U16:
        return int64_t(load<uint16_t>(p));
    case GgufType::I16:
        return int64_t(load<int16_t>(p));
    case GgufType::U32:
        return int64_t(load<uint32_t>(p));
    case GgufType::I32:
        return int64_t(load<int32_t>(p));
    case GgufType::I64:
        return load<int64_t>(p);
    case GgufType::U64: {
        const uint64_t x = load<uint64_t>(p);
        if (x > uint64_t(std::numeric_limits<int64_t>::max()))
            return does_not_fit(v, x, "i64");
        return int64_t(x);
    }
    default:
        return wrong_type(v, "an integer");
    }
}

Result<uint64_t> uint_at(const MetaValue& v, uint64_t i) {
    if (v.type == GgufType::U64)
        return load<uint64_t>(v.raw.data() + i * 8);
    AM_TRY(int64_t x, int_at(v, i));
    if (x < 0)
        return does_not_fit(v, x, "u64");
    return uint64_t(x);
}

const MetaValue* find(std::span<const MetaValue> meta, std::string_view key) {
    for (const MetaValue& v : meta)
        if (v.key == key)
            return &v;
    return nullptr;
}

Result<const MetaValue*> lookup(std::span<const MetaValue> meta, std::string_view key) {
    if (const MetaValue* v = find(meta, key))
        return v;
    return make_error("missing metadata key '{}'", key);
}

Result<uint64_t> get_u64(std::span<const MetaValue> meta, std::string_view key) {
    AM_TRY(const MetaValue* v, lookup(meta, key));
    if (v->is_array || !is_int(v->type))
        return wrong_type(*v, "an integer");
    return uint_at(*v, 0);
}

Result<int64_t> get_i64(std::span<const MetaValue> meta, std::string_view key) {
    AM_TRY(const MetaValue* v, lookup(meta, key));
    if (v->is_array || !is_int(v->type))
        return wrong_type(*v, "an integer");
    return int_at(*v, 0);
}

Result<std::string_view> get_str(std::span<const MetaValue> meta, std::string_view key) {
    AM_TRY(const MetaValue* v, lookup(meta, key));
    if (v->is_array || v->type != GgufType::Str)
        return wrong_type(*v, "str");
    return as_chars(v->raw);
}

Result<MetaValue> read_value(Cursor& c, std::string_view key) {
    MetaValue v;
    v.key = key;
    AM_TRY(uint32_t type, c.get<uint32_t>("metadata type"));
    if (type == uint32_t(GgufType::Array)) {
        v.is_array = true;
        AM_TRY(type, c.get<uint32_t>("array type"));
        if (type == uint32_t(GgufType::Array))
            return make_error("metadata key '{}' is an array of arrays, which is not supported", key);
        AM_TRY(v.count, c.get<uint64_t>("array length"));
    }
    if (type > uint32_t(GgufType::F64))
        return make_error("metadata key '{}' has unknown type id {}", key, type);
    v.type = GgufType(type);

    if (v.type == GgufType::Str) {
        if (!v.is_array) {
            AM_TRY(std::string_view s, c.str("metadata string"));
            v.raw = std::as_bytes(std::span(s));
            return v;
        }
        const uint64_t start = c.pos();
        for (uint64_t i = 0; i < v.count; ++i)
            if (auto s = c.str("metadata string"); !s.ok())
                return s.error();
        v.raw = c.since(start);
        return v;
    }
    const uint64_t size = scalar_size(v.type);
    if (v.count > c.remaining() / size)
        return make_error("truncated: metadata key '{}' has {} elements of {} bytes at offset {}, the file has {} "
                          "bytes left",
                          key, v.count, size, c.pos(), c.remaining());
    AM_TRY(v.raw, c.bytes(v.count * size, "metadata value"));
    return v;
}

struct ParsedFile {
    std::vector<MetaValue> meta;
    std::vector<TensorInfo> tensors;
};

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

Result<TensorInfo> read_tensor_info(Cursor& c, std::string_view name) {
    TensorInfo t;
    t.name = name;
    AM_TRY(uint32_t n_dims, c.get<uint32_t>("tensor n_dims"));
    if (n_dims < 1 || n_dims > 4)
        return make_error("tensor '{}' has {} dimensions, expected 1 to 4", name, n_dims);
    t.n_dims = int(n_dims);
    for (uint32_t j = 0; j < n_dims; ++j) {
        AM_TRY(t.ne[j], c.get<int64_t>("tensor shape"));
        if (t.ne[j] < 0)
            return make_error("tensor '{}' has ne[{}] = {}", name, j, t.ne[j]);
    }
    AM_TRY(uint32_t type, c.get<uint32_t>("tensor type"));
    t.type = QuantType(type);
    const QuantInfo* q = quant_info(t.type);
    if (q == nullptr)
        return make_error("tensor '{}' has unknown type id {}", name, type);
    if (t.ne[0] % q->block_elems != 0)
        return make_error("tensor '{}' ({}) has ne[0] = {}, not a multiple of the block size {}", name, q->name,
                          t.ne[0], q->block_elems);
    int64_t n = t.ne[0];
    for (int j = 1; j < 4; ++j) {
        if (t.ne[j] != 0 && n > std::numeric_limits<int64_t>::max() / t.ne[j])
            return make_error("tensor '{}' has too many elements", name);
        n *= t.ne[j];
    }
    const uint64_t blocks = uint64_t(n) / q->block_elems;
    if (blocks > std::numeric_limits<uint64_t>::max() / q->block_bytes)
        return make_error("tensor '{}' has too many bytes", name);
    t.bytes = blocks * q->block_bytes;
    AM_TRY(t.file_offset, c.get<uint64_t>("tensor offset")); // relative to the data section until parse() ends
    return t;
}

Result<ParsedFile> parse(std::span<const std::byte> file, int file_index) {
    Cursor c(file);
    AM_TRY(auto magic, c.bytes(4, "magic"));
    if (as_chars(magic) != "GGUF")
        return make_error("not a GGUF file (bad magic)");
    AM_TRY(uint32_t version, c.get<uint32_t>("version"));
    if (version != kGgufVersion)
        return make_error("unsupported GGUF version {} (only version {} is supported)", version, kGgufVersion);
    AM_TRY(uint64_t n_tensors, c.get<uint64_t>("tensor count"));
    AM_TRY(uint64_t n_kv, c.get<uint64_t>("metadata count"));

    ParsedFile f;
    std::unordered_set<std::string_view> seen;
    for (uint64_t i = 0; i < n_kv; ++i) {
        AM_TRY(std::string_view key, c.str("metadata key"));
        if (key.empty())
            return make_error("metadata key {} is empty", i);
        if (!seen.insert(key).second)
            return make_error("duplicate metadata key '{}'", key);
        AM_TRY(MetaValue v, read_value(c, key));
        f.meta.push_back(v);
    }

    uint64_t alignment = kDefaultAlignment;
    if (const MetaValue* a = find(f.meta, "general.alignment")) {
        if (a->is_array || a->type != GgufType::U32)
            return wrong_type(*a, "u32");
        alignment = load<uint32_t>(a->raw.data());
        if (!std::has_single_bit(alignment))
            return make_error("general.alignment is {}, not a power of 2", alignment);
    }

    seen.clear();
    for (uint64_t i = 0; i < n_tensors; ++i) {
        AM_TRY(std::string_view name, c.str("tensor name"));
        if (!seen.insert(name).second)
            return make_error("duplicate tensor '{}'", name);
        AM_TRY(TensorInfo t, read_tensor_info(c, name));
        t.file_index = file_index;
        f.tensors.push_back(std::move(t));
    }

    const uint64_t size = file.size();
    const uint64_t data_start = (c.pos() + alignment - 1) / alignment * alignment;
    for (TensorInfo& t : f.tensors) {
        if (t.file_offset % alignment != 0)
            return make_error("tensor '{}' offset {} is not a multiple of the alignment {}", t.name, t.file_offset,
                              alignment);
        if (data_start > size || t.file_offset > size - data_start || t.bytes > size - data_start - t.file_offset)
            return make_error("tensor '{}' ({} bytes at data offset {}) is outside the file ({} bytes, data at {})",
                              t.name, t.bytes, t.file_offset, size, data_start);
        t.file_offset += data_start;
        t.data = file.data() + t.file_offset;
    }
    return f;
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

struct StringHash {
    using is_transparent = void;
    size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
};

} // namespace

std::string_view gguf_type_name(GgufType type) {
    static constexpr std::string_view names[] = {"u8",   "i8",  "u16", "i16", "u32", "i32", "f32",
                                                 "bool", "str", "arr", "u64", "i64", "f64"};
    const auto i = size_t(type);
    return i < std::size(names) ? names[i] : "unknown";
}

struct GgufModel::Impl {
    std::vector<std::string> paths;
    std::vector<MappedFile> maps;
    std::vector<MetaValue> meta; // of the file that defines general.architecture
    std::string_view arch;
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t, StringHash, std::equal_to<>> index;
    std::vector<MetaValue> mmproj_meta; // of the vision projector companion, empty when absent
    int mmproj_file = -1;
};

GgufModel::GgufModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GgufModel::GgufModel(GgufModel&&) noexcept = default;
GgufModel& GgufModel::operator=(GgufModel&&) noexcept = default;
GgufModel::~GgufModel() = default;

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
        auto file = MappedFile::open(main[i]);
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
        impl->maps.push_back(std::move(file).value());
        auto p = parse(impl->maps.back().bytes(), int(impl->paths.size() - 1));
        if (!p)
            return make_error("{}: {}", impl->paths.back(), p.error().message);
        parsed.push_back(std::move(p).value());
    }
    const size_t n_main = impl->paths.size();
    impl->paths.insert(impl->paths.end(), paths.begin() + 1, paths.end());

    for (size_t i = n_main; i < impl->paths.size(); ++i) {
        AM_TRY(MappedFile file, MappedFile::open(impl->paths[i]));
        impl->maps.push_back(std::move(file));
        auto p = parse(impl->maps.back().bytes(), int(i));
        if (!p)
            return make_error("{}: {}", impl->paths[i], p.error().message);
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
    // its .nextn. tensors), and a vision projector (general.type = "mmproj"). The pack's blk tensors replace the
    // main set's and its own token_embd/output replicas are dropped. The projector only adds tensors; its metadata
    // is kept apart from the main file's.
    std::vector<char> ple_only(parsed.size(), 0);
    std::vector<char> pack(parsed.size(), 0);
    std::vector<char> mmproj(parsed.size(), 0);
    int mmproj_index = -1;
    for (size_t i = n_main; i < parsed.size(); ++i) {
        ple_only[i] = parsed[i].tensors.size() == 1 && parsed[i].tensors[0].name == kPleTensor;
        for (const TensorInfo& t : parsed[i].tensors)
            if (t.name.find(".nextn.") != std::string::npos)
                pack[i] = 1;
        if (!general_type_is(parsed[i], "mmproj"))
            continue;
        auto encoder = has_vision_encoder(parsed[i]);
        if (!encoder)
            return make_error("{}: {}", impl->paths[i], encoder.error().message);
        if (!encoder.value())
            return make_error("{}: general.type is mmproj but the file has no vision encoder (clip.has_vision_encoder "
                              "is not true and clip.vision.block_count is not positive)",
                              impl->paths[i]);
        if (pack[i])
            return make_error("{}: is both a vision projector (general.type mmproj) and an MTP pack (.nextn. tensors)",
                              impl->paths[i]);
        if (mmproj_index >= 0)
            return make_error("more than one mmproj companion: {} and {}", impl->paths[size_t(mmproj_index)],
                              impl->paths[i]);
        mmproj_index = int(i);
        mmproj[i] = 1;
    }

    for (size_t i = 0; i < parsed.size(); ++i) {
        for (TensorInfo& t : parsed[i].tensors) {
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
        size_t merged = 0;
        for (const TensorInfo& t : impl->tensors)
            if (int(t.file_index) != mmproj_index)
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
        if (mmproj[i])
            continue;
        auto declared = get_u64(parsed[i].meta, "split.tensors.count");
        if (declared && declared.value() != impl->tensors.size())
            log_info("gguf: {} declares split.tensors.count {}, the model has {} tensors", impl->paths[i],
                     declared.value(), impl->tensors.size());
    }

    size_t arch_file = parsed.size();
    for (size_t i = 0; i < parsed.size(); ++i) {
        if (!find(parsed[i].meta, "general.architecture"))
            continue;
        if (arch_file < parsed.size()) {
            // A PLE-only companion, an MTP pack or a mmproj may restate the main arch; its metadata is ignored.
            if (i >= n_main && (ple_only[i] || pack[i] || mmproj[i]))
                continue;
            return make_error("both {} and {} define general.architecture", impl->paths[arch_file], impl->paths[i]);
        }
        arch_file = i;
    }
    if (arch_file == parsed.size())
        return make_error("none of the files defines general.architecture (first: {})", impl->paths[0]);
    impl->meta = std::move(parsed[arch_file].meta);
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

std::string_view GgufModel::arch() const {
    return impl_->arch;
}

std::span<const std::string> GgufModel::files() const {
    return impl_->paths;
}

bool GgufMeta::has(std::string_view key) const {
    return find(values_, key) != nullptr;
}

Result<uint64_t> GgufMeta::u64(std::string_view key) const {
    return get_u64(values_, key);
}

Result<int64_t> GgufMeta::i64(std::string_view key) const {
    return get_i64(values_, key);
}

Result<double> GgufMeta::f64(std::string_view key) const {
    AM_TRY(const MetaValue* v, lookup(values_, key));
    if (!v->is_array && v->type == GgufType::F32)
        return double(load<float>(v->raw.data()));
    if (!v->is_array && v->type == GgufType::F64)
        return load<double>(v->raw.data());
    return wrong_type(*v, "a float");
}

Result<bool> GgufMeta::boolean(std::string_view key) const {
    AM_TRY(const MetaValue* v, lookup(values_, key));
    if (v->is_array || v->type != GgufType::Bool)
        return wrong_type(*v, "bool");
    return v->raw[0] != std::byte{0};
}

Result<std::string> GgufMeta::str(std::string_view key) const {
    AM_TRY(std::string_view s, get_str(values_, key));
    return std::string(s);
}

Result<std::vector<int64_t>> GgufMeta::ints(std::string_view key) const {
    AM_TRY(const MetaValue* v, lookup(values_, key));
    if (!v->is_array || !is_int(v->type))
        return wrong_type(*v, "an integer array");
    std::vector<int64_t> out(v->count);
    for (uint64_t i = 0; i < v->count; ++i) {
        AM_TRY(out[i], int_at(*v, i));
    }
    return out;
}

Result<std::vector<double>> GgufMeta::floats(std::string_view key) const {
    AM_TRY(const MetaValue* v, lookup(values_, key));
    if (!v->is_array || (v->type != GgufType::F32 && v->type != GgufType::F64))
        return wrong_type(*v, "a float array");
    std::vector<double> out(v->count);
    for (uint64_t i = 0; i < v->count; ++i)
        out[i] =
            v->type == GgufType::F32 ? double(load<float>(v->raw.data() + 4 * i)) : load<double>(v->raw.data() + 8 * i);
    return out;
}

Result<std::vector<bool>> GgufMeta::bools(std::string_view key) const {
    AM_TRY(const MetaValue* v, lookup(values_, key));
    if (!v->is_array || v->type != GgufType::Bool)
        return wrong_type(*v, "a bool array");
    std::vector<bool> out(v->count);
    for (uint64_t i = 0; i < v->count; ++i)
        out[i] = v->raw[i] != std::byte{0};
    return out;
}

Result<std::vector<std::string>> GgufMeta::strs(std::string_view key) const {
    AM_TRY(const MetaValue* v, lookup(values_, key));
    if (!v->is_array || v->type != GgufType::Str)
        return wrong_type(*v, "a string array");
    std::vector<std::string> out;
    out.reserve(v->count);
    Cursor c(v->raw); // already bounds-checked at open
    for (uint64_t i = 0; i < v->count; ++i) {
        AM_TRY(std::string_view s, c.str("metadata string"));
        out.emplace_back(s);
    }
    return out;
}

Result<std::vector<int64_t>> GgufMeta::per_layer_ints(std::string_view key, int n_layers) const {
    if (n_layers < 0)
        return make_error("per_layer_ints('{}'): n_layers is {}", key, n_layers);
    AM_TRY(const MetaValue* v, lookup(values_, key));
    if (!v->is_array) {
        AM_TRY(int64_t x, i64(key));
        return std::vector<int64_t>(size_t(n_layers), x);
    }
    if (v->count != uint64_t(n_layers))
        return make_error("metadata key '{}' has {} elements, expected one per layer ({})", key, v->count, n_layers);
    return ints(key);
}

bool GgufModel::has(std::string_view key) const {
    return GgufMeta(impl_->meta).has(key);
}

Result<uint64_t> GgufModel::u64(std::string_view key) const {
    return GgufMeta(impl_->meta).u64(key);
}

Result<int64_t> GgufModel::i64(std::string_view key) const {
    return GgufMeta(impl_->meta).i64(key);
}

Result<double> GgufModel::f64(std::string_view key) const {
    return GgufMeta(impl_->meta).f64(key);
}

Result<bool> GgufModel::boolean(std::string_view key) const {
    return GgufMeta(impl_->meta).boolean(key);
}

Result<std::string> GgufModel::str(std::string_view key) const {
    return GgufMeta(impl_->meta).str(key);
}

Result<std::vector<int64_t>> GgufModel::ints(std::string_view key) const {
    return GgufMeta(impl_->meta).ints(key);
}

Result<std::vector<double>> GgufModel::floats(std::string_view key) const {
    return GgufMeta(impl_->meta).floats(key);
}

Result<std::vector<bool>> GgufModel::bools(std::string_view key) const {
    return GgufMeta(impl_->meta).bools(key);
}

Result<std::vector<std::string>> GgufModel::strs(std::string_view key) const {
    return GgufMeta(impl_->meta).strs(key);
}

Result<std::vector<int64_t>> GgufModel::per_layer_ints(std::string_view key, int n_layers) const {
    return GgufMeta(impl_->meta).per_layer_ints(key, n_layers);
}

std::span<const MetaValue> GgufModel::metadata() const {
    return impl_->meta;
}

bool GgufModel::has_mmproj() const {
    return impl_->mmproj_file >= 0;
}

GgufMeta GgufModel::mmproj_meta() const {
    return GgufMeta(impl_->mmproj_meta);
}

int GgufModel::mmproj_file() const {
    return impl_->mmproj_file;
}

const TensorInfo* GgufModel::tensor(std::string_view name) const {
    const auto it = impl_->index.find(name);
    return it == impl_->index.end() ? nullptr : &impl_->tensors[it->second];
}

std::span<const TensorInfo> GgufModel::tensors() const {
    return impl_->tensors;
}

} // namespace am
