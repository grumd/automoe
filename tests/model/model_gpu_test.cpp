// Dense upload and the expert store on the tiny synthetic model.
#include "../gpu/gpu_test.h"
#include "base/cpu.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "model/qwen4.h"
#include "runtime/moe.h"
#include "tiny_model.h"

#include <cstring>
#include <doctest.h>
#include <string>
#include <vector>

using am::test::must;

namespace {

std::vector<std::byte> read_device(const void* src, size_t bytes, const am::gpu::Stream& stream) {
    std::vector<std::byte> out(bytes);
    am::gpu::copy_async(out.data(), src, bytes, stream);
    stream.sync();
    return out;
}

void check_dense(const am::DenseWeight& w, const am::gpu::Stream& stream) {
    REQUIRE(w.tensor != nullptr);
    CAPTURE(w.tensor->name);
    CHECK(reinterpret_cast<uintptr_t>(w.data) % 256 == 0);
    const std::vector<std::byte> got = read_device(w.data, w.tensor->bytes, stream);
    CHECK(std::memcmp(got.data(), w.tensor->data, w.tensor->bytes) == 0);
}

} // namespace

TEST_CASE("dense weights upload byte for byte and experts are pinned") {
    am::test::TempDir dir;
    am::test::TinyModel tiny;
    tiny.mtp = true;
    std::vector<std::string> paths{tiny.write(dir)};
    const am::GgufModel model = must(am::GgufModel::open(paths));
    const am::Qwen4 q = must(am::Qwen4::load(model, 0));
    const am::Qwen4Weights& w = q.weights();
    const am::gpu::Stream stream = must(am::gpu::Stream::create(0));

    uint64_t tensor_bytes = 0;
    size_t n_dense = 0;
    auto visit = [&](const am::DenseWeight& d) {
        if (d.tensor == nullptr)
            return;
        check_dense(d, stream);
        tensor_bytes += d.tensor->bytes;
        ++n_dense;
    };
    const am::GlobalWeights& g = w.global;
    for (const am::DenseWeight* d : {&g.token_embd, &g.output, &g.output_hc_norm, &g.output_hc_down, &g.output_hc_up})
        visit(*d);
    for (const am::LayerWeights& l : w.layers) {
        for (const am::HcWeights* hc : {&l.hc_attn, &l.hc_ffn})
            for (const am::DenseWeight* d : {&hc->norm, &hc->down_inject, &hc->up})
                visit(*d);
        const am::GdnWeights& gdn = l.gdn;
        for (const am::DenseWeight* d :
             {&gdn.qkv_gate, &gdn.beta_alpha, &gdn.conv1d, &gdn.dt_bias, &gdn.a, &gdn.norm, &gdn.out})
            visit(*d);
        const am::QsaWeights& qsa = l.qsa;
        for (const am::DenseWeight* d : {&qsa.q, &qsa.k, &qsa.v, &qsa.out, &qsa.q_norm, &qsa.k_norm, &qsa.index_q,
                                         &qsa.index_k, &qsa.index_q_norm, &qsa.index_k_norm})
            visit(*d);
        const am::PleWeights& p = l.ple;
        for (const am::DenseWeight* d : {&p.key, &p.value, &p.norm_key, &p.norm_query, &p.norm_conv, &p.conv1d})
            visit(*d);
        const am::FfnWeights& f = l.ffn;
        for (const am::DenseWeight* d : {&f.router, &f.shared_scale, &f.shared_gate, &f.shared_up, &f.shared_down})
            visit(*d);
    }
    CHECK(n_dense == 86);
    CHECK(q.dense_bytes() >= tensor_bytes);
    CHECK(q.dense_bytes() < tensor_bytes + 256 * n_dense);

    const am::ExpertStore store = must(am::ExpertStore::load(q.moe_layers(), am::detect_cpu()));
    uint64_t bank_bytes = 0;
    for (const am::MoeLayerDesc& d : q.moe_layers()) {
        CAPTURE(d.layer);
        const am::ExpertStore::LayerBanks& banks = store.host_banks(d.layer);
        CHECK(banks.gate_up.data == nullptr);
        const std::pair<const am::kernels::BankView*, const am::TensorInfo*> parts[] = {
            {&banks.gate, d.gate}, {&banks.up, d.up}, {&banks.down, d.down}};
        for (const auto& [view, t] : parts) {
            CHECK(view->type == am::QuantType::Q8_0);
            CHECK(view->n_matrices == 8);
            CHECK(view->n_in == t->ne[0]);
            CHECK(view->n_out == t->ne[1]);
            CHECK(view->matrix_bytes * 8 == t->bytes);
            CHECK(reinterpret_cast<uintptr_t>(view->data) % 256 == 0);
            CHECK(std::memcmp(view->data, t->data, t->bytes) == 0);
            bank_bytes += t->bytes;
        }
    }
    CHECK(store.bytes() == bank_bytes);
}
