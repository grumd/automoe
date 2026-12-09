// Times kernels::sample_tokens / sample_draft / sample_greedy for one sequence at the reference model's vocabulary
// size, over the sampling parameter combinations a server sees, so a change to the sampler has an A/B number.
// Not registered with ctest: run it under flock /tmp/automoe-gpu.lock.
//
// Usage: sampler_bench [--vocab N] [--peak LOGIT] [--json]
//
// The row is LM-shaped: a Gaussian bulk plus a head of 200 tokens well above it, so the truncations cut inside the
// head as they do on a real model. Every case warms the GPU for ~1.5 s first (it idles at its base clock between
// runs, so a one-block kernel would otherwise measure the clock ramp), then times 500 launches against the clock.

#include "gpu/device.h"
#include "gpu/memory.h"
#include "gpu/stream.h"
#include "kernels/kernels.h"
#include "kernels/sampler.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace am;

namespace {

template <class T>
T must(Result<T> r) {
    if (!r.ok()) {
        std::fprintf(stderr, "error: %s\n", r.error().message.c_str());
        std::exit(1);
    }
    return std::move(r).value();
}

inline void must(Status s) {
    if (!s.ok()) {
        std::fprintf(stderr, "error: %s\n", s.error().message.c_str());
        std::exit(1);
    }
}

struct Case {
    const char* name;
    kernels::SamplingParams p;
    bool draft;
};

double time_us(const gpu::Stream& stream, const std::function<void()>& fn) {
    const auto warm_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
    while (std::chrono::steady_clock::now() < warm_until) {
        for (int i = 0; i < 50; ++i)
            fn();
    }
    stream.sync();
    constexpr int kIters = 500;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i)
        fn();
    stream.sync();
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
    return ns / kIters / 1000.0;
}

} // namespace

int main(int argc, char** argv) {
    int64_t n_vocab = 248320; // Qwen4-35B-A3B
    float peak = 12.0f;
    bool json = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--vocab") && i + 1 < argc)
            n_vocab = std::atoll(argv[++i]);
        else if (!std::strcmp(argv[i], "--peak") && i + 1 < argc)
            peak = float(std::atof(argv[++i]));
        else if (!std::strcmp(argv[i], "--json"))
            json = true;
        else {
            std::fprintf(stderr, "usage: %s [--vocab N] [--peak LOGIT] [--json]\n", argv[0]);
            return 2;
        }
    }

    gpu::set_device(0);
    must(kernels::init());
    const gpu::Stream stream = must(gpu::Stream::create(0));

    std::mt19937 rng(2024);
    std::normal_distribution<float> bulk(0.0f, 2.0f);
    std::normal_distribution<float> head(0.0f, 1.5f);
    std::vector<float> logits(static_cast<size_t>(n_vocab));
    for (float& v : logits)
        v = bulk(rng);
    for (int i = 0; i < 200; ++i)
        logits[rng() % n_vocab] = peak + head(rng);

    auto upload = [&](const void* src, size_t bytes) {
        auto buf = must(gpu::DeviceBuffer::create(0, std::max<size_t>(bytes, 1)));
        gpu::copy_async(buf.data(), src, bytes, stream);
        return buf;
    };
    auto d_logits = upload(logits.data(), logits.size() * sizeof(float));
    auto d_out = must(gpu::DeviceBuffer::create(0, sizeof(int32_t)));
    auto d_p = must(gpu::DeviceBuffer::create(0, sizeof(float)));
    auto d_cand_ids = must(gpu::DeviceBuffer::create(0, size_t(kernels::kDraftCandidates) * sizeof(int32_t)));
    auto d_cand_q = must(gpu::DeviceBuffer::create(0, size_t(kernels::kDraftCandidates) * sizeof(float)));
    const size_t ws_bytes = kernels::sample_workspace_bytes(1, n_vocab);
    auto d_ws = must(gpu::DeviceBuffer::create(0, ws_bytes));

    const float* logits_ptr = static_cast<const float*>(d_logits.data());
    auto* out_ptr = static_cast<int32_t*>(d_out.data());
    void* ws_ptr = d_ws.data();

    const std::vector<Case> cases = {
        {"greedy", {.temperature = 0.0f}, false},
        {"temp 1.0", {.temperature = 1.0f}, false},
        {"temp 1.0 + top_k 40", {.temperature = 1.0f, .top_k = 40}, false},
        {"gguf defaults (min_p .05)", {.temperature = 1.0f, .top_k = 40, .top_p = 0.95f, .min_p = 0.05f}, false},
        {"gguf defaults, min_p 0", {.temperature = 1.0f, .top_k = 40, .top_p = 0.95f}, false},
        {"top_p .95 only, min_p 0", {.temperature = 1.0f, .top_p = 0.95f}, false},
        {"draft defaults (min_p .05)", {.temperature = 1.0f, .top_k = 40, .top_p = 0.95f, .min_p = 0.05f}, true},
        {"draft defaults, min_p 0", {.temperature = 1.0f, .top_k = 40, .top_p = 0.95f}, true},
    };

    if (!json)
        std::printf("%-28s %10s %10s\n", "case", "us/sample", "rel greedy");
    double greedy_us = 0.0;
    for (const Case& c : cases) {
        auto d_params = upload(&c.p, sizeof(c.p));
        const auto* params_ptr = static_cast<const kernels::SamplingParams*>(d_params.data());
        const auto fn = [&] {
            if (c.p.temperature <= 0.0f)
                kernels::sample_greedy(logits_ptr, 1, n_vocab, out_ptr, stream.get());
            else if (c.draft)
                kernels::sample_draft(logits_ptr, 1, n_vocab, params_ptr, out_ptr, static_cast<float*>(d_p.data()),
                                      static_cast<int32_t*>(d_cand_ids.data()), static_cast<float*>(d_cand_q.data()),
                                      kernels::kDraftCandidates, ws_ptr, ws_bytes, stream.get());
            else
                kernels::sample_tokens(logits_ptr, 1, n_vocab, params_ptr, out_ptr, ws_ptr, ws_bytes, stream.get());
        };
        const double us = time_us(stream, fn);
        if (greedy_us == 0.0)
            greedy_us = us;
        if (json)
            std::printf("{\"case\": \"%s\", \"us\": %.2f}\n", c.name, us);
        else
            std::printf("%-28s %10.1f %9.2fx\n", c.name, us, us / greedy_us);
    }
    return 0;
}
