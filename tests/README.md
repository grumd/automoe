# Tests

Tests live in `tests/<module>/*_test.cpp` and use doctest (`third_party/doctest`). Each module and tier builds one executable, declared in `tests/CMakeLists.txt`:

```cmake
automoe_test(base_unit SOURCES base/result_test.cpp base/cpu_test.cpp DEPS base LABELS unit)
```

It links the listed modules and the shared doctest main, applies the project warnings and registers the executable with ctest under its labels.

Helpers used by more than one module's tests live in `tests/support/` (the synthetic GGUF writer). `model_parity` and `text_parity` read the reference files from `$AUTOMOE_TEST_MODEL_DIR` (the `Qwen4-35B-A3B-GGUF` snapshot directory); the Gemma 4 tests read the GGUF from `$AUTOMOE_TEST_GEMMA4_DIR` and fixtures and goldens from `$AUTOMOE_TEST_DATA` (default `.temp-data/` at the repo root); the NemoChonk tests read the native GGUF (and optional `mmproj-*.gguf`/`mtp-*.gguf` companions) from `$AUTOMOE_TEST_NEMOCHONK_DIR` and fixtures from `$AUTOMOE_TEST_DATA/fixtures/nemochonk-nano`. `text_parity` also reads the Gemma 4 and NemoChonk tokenizer and chat goldens (`tools/fixtures/README.md`).

The inputs come from the environment (see `.env.example`). A test whose required variable is unset prints `[SKIP]` and CTest reports it as skipped; a variable that is set but does not point at the named files fails. Set `AUTOMOE_TEST_REQUIRE_ALL=1` to fail instead of `[SKIP]` when required model or fixture env vars are missing (recommended for strict pre-merge and release verification). `AUTOMOE_TEST_LLAMA_CPP` is only needed to build the oracle tests (otherwise they clone the pinned llama.cpp) and by the tools.

`base_unit_taskset` reruns the `base` tests under `taskset -c 0,1`. It is registered only when `taskset` exists and the host has at least 2 logical CPUs, and it assumes CPUs 0 and 1 are in the allowed set.

## Presets & Labels

All three CTest presets run with parallel jobs; GPU tests serialize via `RESOURCE_LOCK gpu`:

| Preset | What it runs |
|---|---|
| `ctest --preset fast` | All synthetic CPU + GPU tests (excludes `oracle`, `parity`, `e2e`; requires zero external model weights) |
| `ctest --preset release` | Full test suite |
| `ctest --preset debug` | Full test suite under ASan and UBSan |

Labels cover both execution tiers and model families (combine with `-L` or `-R`, e.g. `ctest --preset release -L unit`, `-L nemochonk`, `-R oracle_dsa`):

| Label | Needs | Run |
|---|---|---|
| `unit` | nothing: CPU only, no files outside the repo | `ctest --preset release -L unit` |
| `gpu` | a CUDA device | `ctest --preset release -L gpu` |
| `multigpu` | two or more CUDA devices | `ctest --preset release -L multigpu` |
| `oracle` | the pinned upstream ggml build | `ctest --preset release -L oracle` |
| `parity` | model files or fixtures in `$AUTOMOE_TEST_DATA` | `ctest --preset release -L parity` |
| `e2e` | the reference model | `ctest --preset release -L e2e` |
| `qwen4`, `gemma4`, `nemochonk` | family-scoped tests | `ctest --preset release -L <family>` |

`kernels_oracle` is built as a single executable and registered as per-file CTest entries: `oracle_matmul`, `oracle_ops`, `oracle_attention`, `oracle_qsa`, `oracle_gdn`, `oracle_hc`, `oracle_ihc`, `oracle_engram`, `oracle_mla`, `oracle_dflash`, `oracle_gdp`, `oracle_dsa`, `oracle_vision`, and `oracle_cpu_quant`.

A test whose resource is not configured prints `[SKIP]` and CTest reports it as skipped (unless `AUTOMOE_TEST_REQUIRE_ALL=1` is set); a variable that is set but does not point at the named files fails. It never passes silently.

## The ggml oracle

`AUTOMOE_BUILD_ORACLE` (on in the `release` and `debug` presets) builds unmodified upstream ggml with its CUDA backend at the pinned llama.cpp commit (`cmake/oracle.cmake`) and links it only into oracle-labelled tests and their tools. Configure fails if the source isn't at that commit or has local changes in `ggml/`.

Configure uses `AUTOMOE_TEST_LLAMA_CPP` automatically when it is set (`cmake/oracle.cmake`); otherwise it clones llama.cpp. To point at a checkout another way, add a git-ignored `CMakeUserPresets.json` with presets that set `FETCHCONTENT_SOURCE_DIR_LLAMA_CPP`, and configure with them once; the cache keeps the path for the normal presets:

```json
{
  "version": 6,
  "configurePresets": [
    {"name": "release-local", "inherits": "release", "binaryDir": "${sourceDir}/build/release",
     "cacheVariables": {"FETCHCONTENT_SOURCE_DIR_LLAMA_CPP": "$env{AUTOMOE_TEST_LLAMA_CPP}"}},
    {"name": "debug-local", "inherits": "debug", "binaryDir": "${sourceDir}/build/debug",
     "cacheVariables": {"FETCHCONTENT_SOURCE_DIR_LLAMA_CPP": "$env{AUTOMOE_TEST_LLAMA_CPP}"}}
  ]
}
```

`tests/oracle/ggml_oracle.h` runs one ggml op on the CUDA backend from host arrays and quantizes with ggml's reference code; later kernel tasks reuse it.

`kernels_matmul_bench` (built with the oracle, not registered with ctest) times the matmuls against ggml: `flock /tmp/automoe-gpu.lock build/release/bin/kernels_matmul_bench`.

`sampler_bench` (not registered with ctest) times `sample_tokens` / `sample_draft` / `sample_greedy` for one sequence at the model's vocabulary over the sampling parameter combinations a request uses: `flock /tmp/automoe-gpu.lock build/release/bin/sampler_bench` (`--vocab N`, `--peak LOGIT`, `--json`). It warms the GPU for ~1.5 s per case because it idles at its base clock between runs.

