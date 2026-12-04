#pragma once

#include <chrono>
#include <cstdint>

namespace am {

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct Stopwatch {
    int64_t start = now_ns();
    double elapsed_ms() const { return double(now_ns() - start) * 1e-6; }
};

} // namespace am
