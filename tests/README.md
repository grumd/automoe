# Tests

Tests live in `tests/<module>/*_test.cpp` and use doctest (`third_party/doctest`). Each module and tier builds one executable, declared in `tests/CMakeLists.txt`:

```cmake
automoe_test(base_unit SOURCES base/result_test.cpp base/cpu_test.cpp DEPS base LABELS unit)
```

It links the listed modules and the shared doctest main, applies the project warnings and registers the executable with ctest under its labels.

`base_unit_taskset` reruns the `base` tests under `taskset -c 0,1`. It is registered only when `taskset` exists and the host has at least 2 logical CPUs, and it assumes CPUs 0 and 1 are in the allowed set.

## Tiers

Tiers are ctest labels.

| Label | Needs | Run |
|---|---|---|
| `unit` | nothing: CPU only, no files outside the repo | `ctest --preset unit` |
| `gpu` | a CUDA device | `ctest --preset release -L gpu` |
| `oracle` | the pinned upstream ggml build | `ctest --preset release -L oracle` |
| `parity` | model files or fixtures in `$AUTOMOE_TEST_DATA` | `ctest --preset release -L parity` |
| `e2e` | the reference model | `ctest --preset release -L e2e` |

`ctest --preset release` runs everything; `ctest --preset debug` runs everything under ASan and UBSan. A test that can't find its resource fails with a message naming what is missing and how to provide it. It never passes silently.
