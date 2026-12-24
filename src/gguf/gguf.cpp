// GGUF v3 reader. Format and validation follow ggml's reader (ggml/src/gguf.cpp); split and companion rules
// follow llama.cpp's model loader (src/llama-model-loader.cpp), both at llama.cpp c59af87cb.
#include "gguf/gguf_internal.h"

#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>
#include <utility>

namespace am {

static_assert(std::endian::native == std::endian::little, "GGUF data is read in place: little-endian hosts only");

namespace {

constexpr uint32_t kGgufVersion = 3;
constexpr uint64_t kDefaultAlignment = 32;

template <class T>
T load(const std::byte* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

std::string_view as_chars(std::span<const std::byte> s) {
    return {reinterpret_cast<const char*>(s.data()), s.size()};
}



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

Result<gguf_detail::ParsedFile> parse_file_impl(std::span<const std::byte> file, int file_index, int read_fd) {
    Cursor c(file);
    AM_TRY(auto magic, c.bytes(4, "magic"));
    if (as_chars(magic) != "GGUF")
        return make_error("not a GGUF file (bad magic)");
    AM_TRY(uint32_t version, c.get<uint32_t>("version"));
    if (version != kGgufVersion)
        return make_error("unsupported GGUF version {} (only version {} is supported)", version, kGgufVersion);
    AM_TRY(uint64_t n_tensors, c.get<uint64_t>("tensor count"));
    AM_TRY(uint64_t n_kv, c.get<uint64_t>("metadata count"));

    gguf_detail::ParsedFile f;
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
        t.data = nullptr;
        t.read_fd = read_fd;
    }
    f.data_start = std::min(data_start, size);
    return f;
}

} // namespace

namespace gguf_detail {

Result<OpenedFile> OpenedFile::open(const std::string& path) {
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
    if (p == MAP_FAILED) {
        const int err = errno;
        ::close(fd);
        return make_error("cannot mmap {}: {}", path, std::strerror(err));
    }
    return OpenedFile({static_cast<const std::byte*>(p), size}, uint64_t(size), fd);
}

void OpenedFile::trim_to_header(uint64_t data_start) {
    data_start_ = std::min(data_start, file_size_);
    if (!bytes_.empty()) {
        const long ps = ::sysconf(_SC_PAGESIZE);
        const size_t page = ps > 0 ? size_t(ps) : 4096;
        const size_t keep = std::min(bytes_.size(), (size_t(data_start_) + page - 1) / page * page);
        if (keep < bytes_.size()) {
            auto* base = const_cast<std::byte*>(bytes_.data());
            ::munmap(base + keep, bytes_.size() - keep);
            bytes_ = bytes_.first(keep);
        }
    }
    if (fd_ >= 0 && file_size_ > data_start_)
        (void)::posix_fadvise(fd_, off_t(data_start_), off_t(file_size_ - data_start_), POSIX_FADV_SEQUENTIAL);
}

void OpenedFile::drop_data_cache() const {
    if (fd_ >= 0 && file_size_ > data_start_)
        (void)::posix_fadvise(fd_, off_t(data_start_), off_t(file_size_ - data_start_), POSIX_FADV_DONTNEED);
}

OpenedFile::~OpenedFile() {
    if (!bytes_.empty())
        munmap(const_cast<std::byte*>(bytes_.data()), bytes_.size());
    if (fd_ >= 0)
        ::close(fd_);
}

std::string_view as_chars(std::span<const std::byte> s) {
    return ::am::as_chars(s);
}
bool is_int(GgufType t) {
    return ::am::is_int(t);
}
Error wrong_type(const MetaValue& v, std::string_view expected) {
    return ::am::wrong_type(v, expected);
}
Result<int64_t> int_at(const MetaValue& v, uint64_t i) {
    return ::am::int_at(v, i);
}
const MetaValue* find(std::span<const MetaValue> meta, std::string_view key) {
    return ::am::find(meta, key);
}
Result<uint64_t> get_u64(std::span<const MetaValue> meta, std::string_view key) {
    return ::am::get_u64(meta, key);
}
Result<std::string_view> get_str(std::span<const MetaValue> meta, std::string_view key) {
    return ::am::get_str(meta, key);
}
Result<ParsedFile> parse_file(std::span<const std::byte> file, int file_index, int read_fd) {
    return ::am::parse_file_impl(file, file_index, read_fd);
}

} // namespace gguf_detail

Status read_tensor_range(const TensorInfo& tensor, uint64_t offset, void* dst, size_t bytes) {
    if (offset > tensor.bytes || bytes > tensor.bytes - offset)
        return make_error("read_tensor_range('{}'): [{}, {}) exceeds tensor size {}", tensor.name, offset,
                          offset + uint64_t(bytes), tensor.bytes);
    if (bytes == 0)
        return {};
    if (dst == nullptr)
        return make_error("read_tensor_range('{}'): null destination for {} bytes", tensor.name, bytes);
    if (tensor.data != nullptr) {
        std::memcpy(dst, tensor.data + offset, bytes);
        return {};
    }
    if (tensor.read_fd < 0)
        return make_error("read_tensor_range('{}'): tensor has no backing data or file descriptor", tensor.name);
    auto* out = static_cast<std::byte*>(dst);
    uint64_t pos = tensor.file_offset + offset;
    size_t done = 0;
    while (done < bytes) {
        const ssize_t got = ::pread(tensor.read_fd, out + done, bytes - done, off_t(pos + done));
        if (got < 0) {
            if (errno == EINTR)
                continue;
            return make_error("read_tensor_range('{}'): pread failed at offset {}: {}", tensor.name, pos + done,
                              std::strerror(errno));
        }
        if (got == 0)
            return make_error("read_tensor_range('{}'): unexpected EOF at offset {}", tensor.name, pos + done);
        done += size_t(got);
    }
    return {};
}

Status read_tensor_range(const TensorInfo& tensor, uint64_t offset, std::span<std::byte> dst) {
    return read_tensor_range(tensor, offset, dst.data(), dst.size());
}

void drop_tensor_cache(const TensorInfo& tensor, uint64_t offset, uint64_t bytes) {
    if (tensor.read_fd < 0 || bytes == 0 || offset >= tensor.bytes)
        return;
    const uint64_t len = std::min(bytes, tensor.bytes - offset);
    (void)::posix_fadvise(tensor.read_fd, off_t(tensor.file_offset + offset), off_t(len), POSIX_FADV_DONTNEED);
}

void drop_tensor_cache(const TensorInfo& tensor) {
    drop_tensor_cache(tensor, 0, tensor.bytes);
}

std::string_view gguf_type_name(GgufType type) {
    static constexpr std::string_view names[] = {"u8",   "i8",  "u16", "i16", "u32", "i32", "f32",
                                                 "bool", "str", "arr", "u64", "i64", "f64"};
    const auto i = size_t(type);
    return i < std::size(names) ? names[i] : "unknown";
}

GgufModel::GgufModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GgufModel::GgufModel(GgufModel&&) noexcept = default;
GgufModel& GgufModel::operator=(GgufModel&&) noexcept = default;
GgufModel::~GgufModel() = default;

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

void GgufModel::drop_page_cache() const {
    for (const gguf_detail::OpenedFile& f : impl_->files)
        f.drop_data_cache();
}

} // namespace am
