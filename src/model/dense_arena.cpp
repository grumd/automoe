#include "model/dense_arena.h"

namespace am {

kernels::WeightView DenseWeight::view() const {
    const int64_t in = n_in > 0 ? n_in : tensor->ne[0];
    const int64_t out = n_out > 0 ? n_out : tensor->ne[1];
    return {data, tensor->type, in, out, row_bytes(*quant_info(tensor->type), in)};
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
    if (items_[i].tail > 0)
        gpu::memset_async(dst + items_[i].bytes, 0, items_[i].tail, stream);
}

} // namespace am
