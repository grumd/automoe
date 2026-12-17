#include "model/activation_dump.h"

#include "gpu/memory.h"
#include "gpu/stream.h"

#include <filesystem>
#include <system_error>

namespace am {

Result<ActivationDumper> ActivationDumper::open(const char* dir, int64_t n_tokens, std::span<const int32_t> tokens) {
    ActivationDumper d;
    std::error_code ec;
    const std::filesystem::path root(dir);
    std::filesystem::create_directories(root, ec);
    if (ec)
        return make_error("dump_dir '{}': create_directories failed: {}", dir, ec.message());

    d.bin_.open(root / "tensors.bin", std::ios::binary | std::ios::trunc);
    if (!d.bin_)
        return make_error("dump_dir '{}': failed to open tensors.bin", dir);

    d.idx_.open(root / "index.txt", std::ios::trunc);
    if (!d.idx_)
        return make_error("dump_dir '{}': failed to open index.txt", dir);
    d.idx_ << "# name type ne0 ne1 ne2 ne3 offset rows\n";
    d.idx_ << "# n_tokens " << n_tokens << "\n";

    std::ofstream tf(root / "tokens.txt", std::ios::trunc);
    if (!tf)
        return make_error("dump_dir '{}': failed to open tokens.txt", dir);
    for (size_t i = 0; i < tokens.size(); ++i)
        tf << (i ? " " : "") << tokens[i];
    tf << "\n";
    return d;
}

void ActivationDumper::write_f32(std::string_view name, const float* dev_ptr, std::array<int64_t, 4> ne,
                                 cudaStream_t stream) {
    write_impl(name, "f32", dev_ptr, ne, stream);
}

void ActivationDumper::write_i32(std::string_view name, const int32_t* dev_ptr, std::array<int64_t, 4> ne,
                                 cudaStream_t stream) {
    write_impl(name, "i32", dev_ptr, ne, stream);
}

Status ActivationDumper::write_f32_strided(std::string_view name, const float* dev_ptr, int64_t row_stride,
                                           std::array<int64_t, 4> ne, cudaStream_t stream) {
    const int64_t rows = ne[1] * ne[2] * ne[3];
    const size_t row_bytes = size_t(ne[0]) * sizeof(float);
    const size_t nbytes = row_bytes * size_t(rows);
    host_buf_.resize(nbytes);
    if (nbytes > 0) {
        // A failed copy leaves no index entry or binary rows behind: the step fails instead.
        AM_CHECK(gpu::copy_2d_async(host_buf_.data(), row_bytes, dev_ptr, size_t(row_stride) * sizeof(float),
                                    row_bytes, size_t(rows), stream));
        gpu::sync_stream(stream);
    }
    write_host(name, "f32", ne, nbytes);
    return {};
}

void ActivationDumper::write_host(std::string_view name, const char* type_str, std::array<int64_t, 4> ne,
                                  size_t nbytes) {
    if (nbytes > 0)
        bin_.write(reinterpret_cast<const char*>(host_buf_.data()), std::streamsize(nbytes));
    idx_ << name << ' ' << type_str << ' ' << ne[0] << ' ' << ne[1] << ' ' << ne[2] << ' ' << ne[3] << ' ' << offset_
         << " all\n";
    offset_ += nbytes;
}

void ActivationDumper::write_impl(std::string_view name, const char* type_str, const void* dev_ptr,
                                  std::array<int64_t, 4> ne, cudaStream_t stream) {
    const size_t nbytes = size_t(ne[0] * ne[1] * ne[2] * ne[3]) * 4;
    host_buf_.resize(nbytes);
    if (nbytes > 0) {
        gpu::copy_async(host_buf_.data(), dev_ptr, nbytes, stream);
        gpu::sync_stream(stream);
    }
    write_host(name, type_str, ne, nbytes);
}

} // namespace am
