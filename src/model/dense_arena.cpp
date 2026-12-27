#include "model/dense_arena.h"

#include "gpu/device.h"

#include <algorithm>
#include <cstring>

namespace am {

kernels::WeightView DenseWeight::view() const {
    const int64_t in = n_in > 0 ? n_in : tensor->ne[0];
    const int64_t out = n_out > 0 ? n_out : tensor->ne[1];
    return {data, tensor->type, in, out, row_bytes(*quant_info(tensor->type), in), scale, input_scale};
}

DenseArena::Item DenseArena::matrix(QuantType type, int64_t n_in, int64_t n_out) {
    return {.bytes = row_bytes(*quant_info(type), n_in) * uint64_t(n_out), .tail = kernels::matmul_tail_bytes(type, n_in)};
}

DenseArena::Item DenseArena::whole(const DenseWeight& w) {
    if (w.n_in == 0 && w.n_out == 0)
        return {.bytes = w.tensor->bytes, .tail = kernels::matmul_tail_bytes(w.tensor->type, w.tensor->ne[0])};
    const kernels::WeightView v = w.view();
    return matrix(w.tensor->type, v.n_in, v.n_out);
}

DenseArena DenseArena::plan(std::span<const Item> items) {
    DenseArena a;
    a.items_.assign(items.begin(), items.end());
    a.offsets_.reserve(items.size());
    for (const Item& it : items) {
        a.total_ = (a.total_ + kAlign - 1) / kAlign * kAlign;
        a.offsets_.push_back(a.total_);
        a.total_ += it.bytes + it.tail;
    }
    return a;
}

Status DenseArena::allocate(int device) {
    AM_TRY(gpu::DeviceBuffer buf, gpu::DeviceBuffer::create(device, total_));
    buf_.emplace(std::move(buf));
    return {};
}

std::byte* DenseArena::at(size_t i) const {
    return static_cast<std::byte*>(buf_->data()) + offsets_[i];
}

void DenseArena::upload(size_t i, const void* src, cudaStream_t stream) const {
    std::byte* dst = at(i);
    gpu::copy_async(dst, src, items_[i].bytes, stream);
    zero_tail(i, stream);
}

void DenseArena::zero_tail(size_t i, cudaStream_t stream) const {
    if (items_[i].tail > 0)
        gpu::memset_async(at(i) + items_[i].bytes, 0, items_[i].tail, stream);
}

Result<DenseUploader> DenseUploader::create(int device, const DenseArena& arena, cudaStream_t stream) {
    size_t max_item = 0;
    for (size_t i = 0; i < arena.size(); ++i)
        max_item = std::max(max_item, size_t(arena.item_bytes(i)));
    const size_t stage_bytes = std::min(kMaxStageBytes, std::max<size_t>(4096, max_item));
    AM_TRY(gpu::PinnedBuffer b0, gpu::PinnedBuffer::create(stage_bytes));
    AM_TRY(gpu::PinnedBuffer b1, gpu::PinnedBuffer::create(stage_bytes));
    AM_TRY(gpu::Event e0, gpu::Event::create(device, /*timing=*/false));
    AM_TRY(gpu::Event e1, gpu::Event::create(device, /*timing=*/false));
    return DenseUploader(device, stream, stage_bytes, std::move(b0), std::move(b1), std::move(e0), std::move(e1));
}

Status DenseUploader::upload_range(const DenseArena& arena, size_t i, const TensorInfo& tensor, uint64_t offset,
                                   bool drop_cache) {
    const uint64_t total = arena.item_bytes(i);
    std::byte* dst = arena.at(i);
    gpu::set_device(device_);
    uint64_t done_b = 0;
    while (done_b < total) {
        const size_t chunk = size_t(std::min<uint64_t>(stage_bytes_, total - done_b));
        if (in_flight_[size_t(cur_)])
            done_[size_t(cur_)].sync();
        auto* stage = static_cast<std::byte*>(bufs_[size_t(cur_)].host());
        AM_CHECK(read_tensor_range(tensor, offset + done_b, stage, chunk));
        if (drop_cache)
            drop_tensor_cache(tensor, offset + done_b, chunk);
        gpu::copy_async(dst + done_b, stage, chunk, stream_);
        done_[size_t(cur_)].record(stream_);
        in_flight_[size_t(cur_)] = true;
        cur_ ^= 1;
        done_b += chunk;
    }
    arena.zero_tail(i, stream_);
    return {};
}

void DenseUploader::upload_bytes(const DenseArena& arena, size_t i, const void* src) {
    const uint64_t total = arena.item_bytes(i);
    const auto* src_b = static_cast<const std::byte*>(src);
    std::byte* dst = arena.at(i);
    gpu::set_device(device_);
    uint64_t done_b = 0;
    while (done_b < total) {
        const size_t chunk = size_t(std::min<uint64_t>(stage_bytes_, total - done_b));
        if (in_flight_[size_t(cur_)])
            done_[size_t(cur_)].sync();
        auto* stage = static_cast<std::byte*>(bufs_[size_t(cur_)].host());
        std::memcpy(stage, src_b + done_b, chunk);
        gpu::copy_async(dst + done_b, stage, chunk, stream_);
        done_[size_t(cur_)].record(stream_);
        in_flight_[size_t(cur_)] = true;
        cur_ ^= 1;
        done_b += chunk;
    }
    arena.zero_tail(i, stream_);
}

void DenseUploader::finish() {
    gpu::set_device(device_);
    gpu::sync_stream(stream_);
    in_flight_ = {false, false};
}

} // namespace am
