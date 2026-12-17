#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace am {

// Carves kAlign-aligned pieces out of one allocation (a family's step buffers and staging). With no base it only
// measures; a size that overflows size_t marks the carver failed instead of wrapping.
class Carver {
public:
    static constexpr size_t kAlign = 256;

    explicit Carver(std::byte* base) : base_(base) {}

    template <class T>
    T* take(size_t count) {
        size_t bytes = 0;
        if (__builtin_mul_overflow(count, sizeof(T), &bytes))
            failed_ = true;
        return static_cast<T*>(take_bytes(bytes));
    }

    void* take_bytes(size_t bytes) {
        void* ptr = base_ ? static_cast<void*>(base_ + used_) : nullptr;
        size_t end = 0;
        if (failed_ || __builtin_add_overflow(used_, bytes, &end) || end > SIZE_MAX - kAlign) {
            failed_ = true;
            return nullptr;
        }
        used_ = (std::max(end, used_ + 1) + kAlign - 1) / kAlign * kAlign;
        return ptr;
    }

    size_t used() const { return used_; }
    bool failed() const { return failed_; }

private:
    std::byte* base_;
    size_t used_ = 0;
    bool failed_ = false;
};

} // namespace am
