#pragma once

#include "base/result.h"

#include <doctest.h>
#include <utility>

namespace am::test {

// Unwraps a Result, failing the test with its error message.
template <class T>
T must(Result<T> r) {
    if (!r.ok())
        FAIL(r.error().message);
    return std::move(r).value();
}

inline void must(Status s) {
    if (!s.ok())
        FAIL(s.error().message);
}

template <class T>
T* as(void* p) {
    return static_cast<T*>(p);
}

} // namespace am::test
