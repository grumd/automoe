// kernels::attend under CUDA graph capture: one capture per launch shape, replayed while the contexts, cells, page
// tables and Q change, must equal an eager call bit for bit (and the fp64 host reference within f16 error).

#include "attention_test_util.h"
#include "gpu/device.h"
#include "kernels/kernels.h"

#include <cstring>
#include <doctest.h>

using namespace am;
using am::test::as;
using am::test::must;

namespace {

struct GraphCase {
    const char* name;
    int D, n_kv_heads, gqa, window;
    int n_seqs, tokens_per_seq;
    int max_context;
    // Per replay: each sequence's context (its step tokens are the last tokens_per_seq cells).
    std::vector<std::vector<int>> contexts;
    KvType kv_type = KvType::F16;
};

void run_graph_case(const GraphCase& g, const gpu::Stream& stream) {
    const int n_q = g.n_kv_heads * g.gqa;
    const size_t row = size_t(n_q) * size_t(g.D);
    const int n_tokens = g.n_seqs * g.tokens_per_seq;
    const float scale = 1.0f / std::sqrt(float(g.D));
    test::PagedCache cache = test::make_cache(g.D, g.n_kv_heads, std::vector<int>(size_t(g.n_seqs), g.max_context), 5,
                                              stream, 64, 3, g.kv_type);

    gpu::DeviceBuffer qd = must(gpu::DeviceBuffer::create(0, size_t(n_tokens) * row * sizeof(float)));
    gpu::DeviceBuffer od = must(gpu::DeviceBuffer::create(0, size_t(n_tokens) * row * sizeof(float)));
    gpu::DeviceBuffer cd = must(gpu::DeviceBuffer::create(0, size_t(n_tokens) * sizeof(int32_t)));
    gpu::DeviceBuffer sd = must(gpu::DeviceBuffer::create(0, size_t(n_tokens) * sizeof(int32_t)));
    const size_t ws_bytes = kernels::attend_workspace_bytes(n_tokens, n_q, cache.view, g.max_context, g.window);
    gpu::DeviceBuffer ws = must(gpu::DeviceBuffer::create(0, std::max<size_t>(ws_bytes, 256)));
    auto enqueue = [&] {
        kernels::attend(as<float>(qd.data()), int64_t(row), cache.view, as<int32_t>(cd.data()),
                        as<int32_t>(sd.data()), as<float>(od.data()), n_tokens, n_q, g.max_context, g.window, scale,
                        {ws.data(), ws_bytes}, stream.get());
    };
    gpu::Graph::begin_capture(stream);
    enqueue();
    gpu::Graph graph = must(gpu::Graph::end_capture(stream));

    uint64_t seq = 1;
    for (size_t r = 0; r < g.contexts.size(); ++r) {
        const std::vector<int>& ctx = g.contexts[r];
        // A new page assignment per replay, the same page_table buffer.
        test::PagedCache fresh = test::make_cache(g.D, g.n_kv_heads,
                                                  std::vector<int>(size_t(g.n_seqs), g.max_context), 100 + r, stream,
                                                  64, 3, g.kv_type);
        std::vector<int32_t> pt(size_t(g.n_seqs) * size_t(cache.max_pages));
        gpu::copy_async(pt.data(), fresh.page_table.data(), pt.size() * sizeof(int32_t), stream);
        stream.sync();
        gpu::copy_async(cache.page_table.data(), pt.data(), pt.size() * sizeof(int32_t), stream);
        std::vector<test::HostKv> kv;
        for (int s = 0; s < g.n_seqs; ++s) {
            kv.push_back(test::random_kv(ctx[size_t(s)], g.n_kv_heads, g.D, 7 * r + uint64_t(s)));
            test::fill_cache(cache, s, kv.back(), ctx[size_t(s)], stream);
            if (g.kv_type == KvType::Q8_0)
                kv.back() = test::q8_0_host_kv(kv.back(), g.D);
        }
        std::vector<float> q = test::random_floats(size_t(n_tokens) * row, 11 + r);
        std::vector<int32_t> cells(static_cast<size_t>(n_tokens)), seq_ids(static_cast<size_t>(n_tokens));
        for (int t = 0; t < n_tokens; ++t) {
            // Sequences interleaved token by token.
            const int s = t % g.n_seqs;
            seq_ids[size_t(t)] = s;
            cells[size_t(t)] = ctx[size_t(s)] - g.tokens_per_seq + t / g.n_seqs;
        }
        gpu::copy_async(qd.data(), q.data(), q.size() * sizeof(float), stream);
        gpu::copy_async(cd.data(), cells.data(), cells.size() * sizeof(int32_t), stream);
        gpu::copy_async(sd.data(), seq_ids.data(), seq_ids.size() * sizeof(int32_t), stream);

        std::vector<float> replayed(q.size()), eager(q.size());
        gpu::memset_async(od.data(), 0xFF, od.bytes(), stream);
        graph.launch(stream, seq++);
        gpu::copy_async(replayed.data(), od.data(), od.bytes(), stream);
        gpu::memset_async(od.data(), 0xFF, od.bytes(), stream);
        enqueue();
        gpu::copy_async(eager.data(), od.data(), od.bytes(), stream);
        stream.sync();

        CAPTURE(g.name);
        CAPTURE(r);
        CHECK(std::memcmp(replayed.data(), eager.data(), eager.size() * sizeof(float)) == 0);
        for (const int t : {0, n_tokens - 1}) {
            std::vector<double> exact(row);
            test::reference_row(q.data() + size_t(t) * row, kv[size_t(seq_ids[size_t(t)])], n_q, g.n_kv_heads, g.D,
                                cells[size_t(t)], g.window, scale, exact.data());
            const test::ErrMetrics e = test::compare_rows(eager.data() + size_t(t) * row, exact.data(), row);
            CAPTURE(t);
            CHECK(e.rel_rms < 2e-3);
        }
    }
}

} // namespace

TEST_CASE("attend replays from a CUDA graph across contexts and page tables") {
    gpu::set_device(0);
    must(kernels::init());
    must(kernels::attention_init());
    const gpu::Stream stream = must(gpu::Stream::create(0));
    // Decode of three sequences (the context split and combine), global and sliding.
    run_graph_case({"decode", 256, 8, 2, 0, 3, 1, 6000, {{6000, 1, 300}, {64, 5000, 65}, {1025, 1024, 5999}}}, stream);
    run_graph_case({"decode-window", 256, 8, 2, 1024, 3, 1, 6000, {{6000, 2, 1500}, {1024, 1025, 1026}}}, stream);
    run_graph_case({"decode-d512", 512, 2, 8, 0, 3, 1, 6000, {{6000, 1, 300}, {64, 5000, 65}}}, stream);
    // A verify step of 4 tokens per sequence, and a prefill chunk of one sequence.
    run_graph_case({"verify", 128, 4, 2, 0, 2, 4, 3000, {{3000, 4}, {70, 2999}}}, stream);
    run_graph_case({"prefill", 256, 8, 2, 1024, 1, 512, 4096, {{4096}, {512}, {1700}}}, stream);
    // Q8_0 KV: decode split/combine and prefill with the sliding window.
    run_graph_case({"decode-q8", 512, 2, 8, 0, 3, 1, 6000, {{6000, 1, 300}, {64, 5000, 65}}, KvType::Q8_0}, stream);
    run_graph_case({"window-q8", 256, 8, 2, 1024, 1, 512, 4096, {{4096}, {512}, {1700}}, KvType::Q8_0}, stream);
}
