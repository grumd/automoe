#pragma once

#include <cstddef>
#include <functional>

namespace am {

// Runs fn(i) for every i in [0, n) on up to n_threads threads, the calling thread included, and returns when
// all are done. Indices are handed out one at a time in order, so uneven items balance themselves. fn must not
// throw. This is the I/O pool of ARCHITECTURE.md section 2 in its simplest form: threads live for one call.
void parallel_for(int n_threads, size_t n, const std::function<void(size_t)>& fn);

} // namespace am
