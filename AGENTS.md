# automoe — Agent & Contributor Guide

`automoe` is a C++20/CUDA inference server for GGUF mixture-of-experts and dense models, with automatic GPU/RAM/CPU split tuning.

## Core Principles

- **Correctness and speed are the hard constraints.** Never regress inference parity, KLD (`<= 1.02x` llama.cpp per part), or `tools/bench/` throughput.
- **Clean boundaries over premature shortcuts.** Keep model-specific logic (Qwen4, Gemma 4, NemoChonk GDP/DSA/wide-residual/Pixtral, GDN, QSA, PLE, HC, MTP, DFlash, vision) inside `src/model/` and `src/kernels/arch/`. `engine`, `runtime`, `gguf`, `text`, and `server` must stay model-agnostic behind clean interfaces.
- **Cohesive files.** Split files when they mix distinct responsibilities (target ~300-600 LOC per translation unit, not 2,000+ LOC god files).
- **No hardware constants in `src/`.** Measure or query hardware properties at startup/runtime (PCIe, GPU count/P2P, VRAM, cores/SMT, CPU ISA, RAM bandwidth). CPU kernels dispatch on ISA at runtime.
- **One implementation per concern.** Delete replaced paths; no legacy fallbacks or compat shims.
- **Enforced module layering.** A module links only modules above it (`cmake/module.cmake`):
  `base -> gguf -> gpu -> kernels -> runtime -> kernels_arch -> model -> engine -> text -> server -> model_<family> -> app`
  (Family targets such as `model_qwen4` are linked only by `app`; `boundary_lint` enforces include boundaries.)
  (`gpu` is the only module calling CUDA runtime/driver APIs, except `<<<>>>` launches and startup `cudaFuncSetAttribute` in `kernels`.)
- **Living docs only.** Update `ARCHITECTURE.md` in place when module boundaries or interfaces change. Do not create decision records, changelogs, or per-task status logs.

## Model support status

See [docs/models/index.md](docs/models/index.md).

## Code Style

- **C++20**, formatted with `.clang-format` (`snake_case` functions/variables, `PascalCase` types).
- **Errors:** no exceptions across module boundaries; return `Result<T>` and fail loudly at startup.
- **Comments:** brief ASCII-only comments (`-`, `->`) explaining non-obvious *why*.
- **Python:** `tools/` only — never at build time or runtime.

## Build, Test & Verification

| Task | Command |
|---|---|
| Configure & build | `cmake --preset release && cmake --build --preset release` (must build with 0 warnings) |
| Fast unit/kernel tests | `ctest --preset fast` (iterate with this; skips slow `engine_test` / `engine_parity`) |
| Full test suite | `ctest --preset release` (run once before finishing a code change) |
| KLD quality gate | `python3 -I tools/kld/kld.py --model <family> fast` then `tools/dev/kld_gate.py <data>/kld-<family>/scores/automoe --parts fast --model <family>` (iterate; full 6-part before release) |
| Benchmarks / timed runs | `tools/bench/` (compare A/B against `main`) |
| Profiling (`nsys`) | `tools/dev/nsys_run.sh` + `tools/dev/nsys_trace.py` (see `docs/profiling.md`) |
| Regenerate code map | `python3 tools/dev/code_map.py --graph-only` (add `--summarize` to run local LLM bottom-up map) |

## Verification Rules

- **Kernel parity:** check per-op against upstream ggml (`rel-RMS` and `max-abs`), never KLD alone.
- **FP32 reassociation:** schedule/tiling changes that only reorder fp32 summation are acceptable if pooled KLD does not increase and every part stays `<= 1.02x` llama.cpp.
- **Honesty:** never report a test or benchmark as run if it wasn't.
- **Commits:** Conventional Commits (`feat(engine): ...`, `refactor(runtime): ...`), imperative, lowercase. Never push unless asked.
