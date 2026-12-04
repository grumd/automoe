#include "ggml_oracle.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>

namespace am::oracle {

namespace {

[[noreturn]] void die(const char* what) {
    std::fprintf(stderr, "oracle: %s\n", what);
    std::abort();
}

ggml_backend_t backend() {
    static ggml_backend_t b = [] {
        ggml_backend_t r = ggml_backend_cuda_init(0);
        if (r == nullptr)
            die("no CUDA backend");
        return r;
    }();
    return b;
}

// The op's inputs and n_ops result tensors, allocated on the backend with the inputs uploaded.
struct Graph {
    ggml_context* ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_cgraph* graph = nullptr;
    ggml_tensor* out = nullptr;

    Graph(std::span<const Input> inputs, const BuildOp& build, int n_ops) {
        const size_t n_tensors = inputs.size() + size_t(n_ops) * 4;
        const ggml_init_params params = {
            n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(size_t(n_ops) * 4, false), nullptr,
            true};
        ctx = ggml_init(params);
        std::vector<ggml_tensor*> in;
        for (const Input& i : inputs)
            in.push_back(ggml_new_tensor_4d(ctx, i.type, i.ne[0], i.ne[1], i.ne[2], i.ne[3]));
        graph = ggml_new_graph_custom(ctx, size_t(n_ops) * 4, false);
        for (int k = 0; k < n_ops; ++k) {
            out = build(ctx, in);
            ggml_build_forward_expand(graph, out);
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend());
        if (buffer == nullptr)
            die("backend allocation failed");
        for (size_t k = 0; k < inputs.size(); ++k)
            ggml_backend_tensor_set(in[k], inputs[k].data, 0, ggml_nbytes(in[k]));
    }
    ~Graph() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    void compute() const {
        if (ggml_backend_graph_compute(backend(), graph) != GGML_STATUS_SUCCESS)
            die("graph compute failed");
        ggml_backend_synchronize(backend());
    }
};

} // namespace

std::vector<float> run(std::span<const Input> inputs, const BuildOp& build) {
    const Graph g(inputs, build, 1);
    if (g.out->type != GGML_TYPE_F32)
        die("op result is not f32");
    g.compute();
    std::vector<float> result(size_t(ggml_nelements(g.out)));
    ggml_backend_tensor_get(g.out, result.data(), 0, ggml_nbytes(g.out));
    return result;
}

double time_op(std::span<const Input> inputs, const BuildOp& build, int n_ops, int reps) {
    const Graph g(inputs, build, n_ops);
    // ggml captures its CUDA graph after a few identical computes; the rest of the warm-up raises the GPU clocks.
    const auto w0 = std::chrono::steady_clock::now();
    for (int k = 0; k < 5 || std::chrono::steady_clock::now() - w0 < std::chrono::milliseconds(300); ++k)
        g.compute();
    std::vector<double> seconds;
    for (int k = 0; k < reps; ++k) {
        const auto t0 = std::chrono::steady_clock::now();
        g.compute();
        seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::nth_element(seconds.begin(), seconds.begin() + reps / 2, seconds.end());
    return seconds[size_t(reps / 2)] / n_ops;
}

std::vector<uint8_t> quantize(ggml_type type, std::span<const float> src, int64_t n_rows, int64_t n_per_row) {
    if (int64_t(src.size()) != n_rows * n_per_row)
        die("quantize: size mismatch");
    const size_t row_size = ggml_row_size(type, n_per_row);
    std::vector<uint8_t> dst(row_size * size_t(n_rows));
    ggml_quantize_init(type);
    const int64_t n_threads = std::max<int64_t>(1, std::min<int64_t>(std::thread::hardware_concurrency(), n_rows));
    std::vector<std::thread> threads;
    for (int64_t t = 0; t < n_threads; ++t) {
        const int64_t r0 = n_rows * t / n_threads;
        const int64_t r1 = n_rows * (t + 1) / n_threads;
        threads.emplace_back([&, r0, r1] {
            ggml_quantize_chunk(type, src.data() + r0 * n_per_row, dst.data() + size_t(r0) * row_size, 0, r1 - r0,
                                n_per_row, nullptr);
        });
    }
    for (std::thread& t : threads)
        t.join();
    return dst;
}

std::vector<uint8_t> random_quantized(ggml_type type, int64_t n_rows, int64_t n_per_row, uint64_t seed) {
    const size_t row_size = ggml_row_size(type, n_per_row);
    std::vector<uint8_t> dst(row_size * size_t(n_rows));
    const int64_t chunk_rows = std::max<int64_t>(1, (int64_t(1) << 24) / n_per_row);
    std::vector<float> src;
    for (int64_t r0 = 0; r0 < n_rows; r0 += chunk_rows) {
        const int64_t rows = std::min(chunk_rows, n_rows - r0);
        src.resize(size_t(rows * n_per_row));
        std::mt19937_64 rng(seed * 1000003 + uint64_t(r0));
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (float& v : src)
            v = dist(rng);
        const std::vector<uint8_t> q = quantize(type, src, rows, n_per_row);
        std::copy(q.begin(), q.end(), dst.begin() + std::ptrdiff_t(size_t(r0) * row_size));
    }
    return dst;
}

} // namespace am::oracle
