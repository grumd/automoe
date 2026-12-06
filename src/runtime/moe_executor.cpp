#include "base/log.h"
#include "gpu/device.h"
#include "gpu/memory.h"
#include "kernels/activations.h"
#include "kernels/kernels.h"
#include "kernels/moe_combine.h"
#include "runtime/moe.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace am {

namespace {

constexpr size_t kAlignBytes = 256;

size_t align_up(size_t n, size_t align) {
    return ((n + align - 1) / align) * align;
}

} // namespace

struct MoeExecutor::Impl {
    const ExpertStore* store = nullptr;
    int device = 0;
    int max_tokens = 0;
    std::optional<gpu::DeviceBuffer> scratch;
    float* gate_buf = nullptr;
    float* up_buf = nullptr; // also serves as the second half of gate_up when fused; gate_buf holds [2 * n_ff]
    float* act_buf = nullptr;
    float* routed_buf = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
};

Result<MoeExecutor> MoeExecutor::create(ExpertStore& store, int device, int max_tokens) {
    if (max_tokens <= 0)
        return make_error("MoeExecutor::create: max_tokens ({}) must be positive", max_tokens);

    gpu::set_device(device);

    size_t max_half_gu_bytes = 0;
    size_t max_act_bytes = 0;
    size_t max_routed_bytes = 0;
    size_t ws_bytes = 0;
    int n_layers = 0;

    for (int l = 0; l < store.layer_end(); ++l) {
        if (!store.has_layer(l))
            continue;
        ++n_layers;
        const ExpertStore::LayerBanks& b = store.host_banks(l);
        const int64_t n_rows = int64_t(max_tokens) * b.top_k;
        const int64_t n_ff = b.down.n_in;
        const int64_t n_embd = b.down.n_out;

        max_half_gu_bytes = std::max(max_half_gu_bytes, align_up(size_t(n_rows * n_ff) * sizeof(float), kAlignBytes));
        max_act_bytes = std::max(max_act_bytes, align_up(size_t(n_rows * n_ff) * sizeof(float), kAlignBytes));
        max_routed_bytes = std::max(max_routed_bytes, align_up(size_t(n_rows * n_embd) * sizeof(float), kAlignBytes));

        if (b.gate_up.data != nullptr) {
            ws_bytes =
                std::max(ws_bytes, kernels::matmul_ids_workspace_bytes(b.gate_up.type, b.gate_up.n_in,
                                                                       b.gate_up.n_matrices, max_tokens, b.top_k));
        } else {
            ws_bytes = std::max(ws_bytes, kernels::matmul_ids_workspace_bytes(b.gate.type, b.gate.n_in,
                                                                              b.gate.n_matrices, max_tokens, b.top_k));
            ws_bytes = std::max(ws_bytes, kernels::matmul_ids_workspace_bytes(b.up.type, b.up.n_in, b.up.n_matrices,
                                                                              max_tokens, b.top_k));
        }
        ws_bytes = std::max(
            ws_bytes, kernels::matmul_ids_workspace_bytes(b.down.type, b.down.n_in, b.down.n_matrices, n_rows, 1));
    }

    if (n_layers == 0)
        return make_error("MoeExecutor::create: ExpertStore has no layers");

    // gate_buf and up_buf are contiguous: fused gate_up writes [n_rows, 2 * n_ff] starting at gate_buf,
    // which fits inside 2 * max_half_gu_bytes. Separate gate/up use gate_buf and up_buf independently.
    const size_t gate_off = 0;
    const size_t up_off = max_half_gu_bytes;
    const size_t act_off = up_off + max_half_gu_bytes;
    const size_t routed_off = act_off + max_act_bytes;
    const size_t ws_off = routed_off + max_routed_bytes;
    const size_t ws_aligned = align_up(std::max(ws_bytes, kAlignBytes), kAlignBytes);
    const size_t total_bytes = ws_off + ws_aligned;

    auto impl = std::make_unique<Impl>();
    impl->store = &store;
    impl->device = device;
    impl->max_tokens = max_tokens;
    impl->ws_bytes = ws_aligned;

    AM_TRY(gpu::DeviceBuffer scratch, gpu::DeviceBuffer::create(device, total_bytes));
    auto* base = static_cast<std::byte*>(scratch.data());
    impl->gate_buf = reinterpret_cast<float*>(base + gate_off);
    impl->up_buf = reinterpret_cast<float*>(base + up_off);
    impl->act_buf = reinterpret_cast<float*>(base + act_off);
    impl->routed_buf = reinterpret_cast<float*>(base + routed_off);
    impl->ws = base + ws_off;
    impl->scratch.emplace(std::move(scratch));
    return MoeExecutor(std::move(impl));
}

MoeExecutor::MoeExecutor(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MoeExecutor::MoeExecutor(MoeExecutor&&) noexcept = default;
MoeExecutor& MoeExecutor::operator=(MoeExecutor&&) noexcept = default;
MoeExecutor::~MoeExecutor() = default;

int MoeExecutor::max_tokens() const {
    return impl_->max_tokens;
}

void MoeExecutor::run(int layer, const float* x, const int32_t* topk_ids, const float* topk_weights, int64_t n_tokens,
                      float* out, cudaStream_t stream, const float* shared_out, const float* shared_gate_logits,
                      int64_t shared_gate_stride) {
    if (n_tokens == 0)
        return;
    if (n_tokens < 0 || n_tokens > impl_->max_tokens)
        fatal("MoeExecutor::run: n_tokens {} out of range [0, {}]", n_tokens, impl_->max_tokens);

    const ExpertStore::LayerBanks& b = impl_->store->host_banks(layer);
    const int top_k = b.top_k;
    const int64_t n_rows = n_tokens * top_k;
    const int64_t n_ff = b.down.n_in;
    const int64_t n_embd = b.down.n_out;
    const kernels::Workspace ws{impl_->ws, impl_->ws_bytes};

    if (b.gate_up.data != nullptr) {
        kernels::matmul_ids(b.gate_up, x, topk_ids, n_tokens, top_k, impl_->gate_buf, ws, stream);
        kernels::swiglu(impl_->gate_buf, impl_->act_buf, n_rows, n_ff, stream);
    } else {
        kernels::matmul_ids(b.gate, x, topk_ids, n_tokens, top_k, impl_->gate_buf, ws, stream);
        kernels::matmul_ids(b.up, x, topk_ids, n_tokens, top_k, impl_->up_buf, ws, stream);
        kernels::swiglu(impl_->gate_buf, impl_->up_buf, impl_->act_buf, n_rows, n_ff, stream);
    }

    kernels::matmul_ids(b.down, impl_->act_buf, topk_ids, n_rows, 1, impl_->routed_buf, ws, stream);
    kernels::moe_combine(impl_->routed_buf, topk_weights, topk_ids, shared_out, shared_gate_logits, shared_gate_stride,
                         out, n_tokens, top_k, n_embd, stream);
}

} // namespace am
