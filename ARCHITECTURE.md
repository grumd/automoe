# Architecture

Living description of `automoe`'s structure, invariants, and module boundaries. Update this file in place when code structure changes.

## 1. Runtime Model

One process, one **engine thread** driving all GPUs:

| Thread pool | Responsibility | Hard rule |
|---|---|---|
| HTTP workers (`cpp-httplib`) | Request parsing, chat template, tokenization, SSE streaming | Never touches GPU |
| Engine thread (single) | Scheduling, step launch on all GPUs, elastic VRAM remaps, online tuning | Never blocks on disk/network I/O |
| CPU expert workers | Compute offloaded MoE expert misses via GPU memop doorbell (short hot spin, then futex sleep) | Never calls CUDA |
| I/O workers | `pread` / async weight & table row reads into pinned buffers | — |

One engine thread avoids multi-rank consensus overhead: decode is graphed (one launch per GPU), and every memory/cache/tuning decision is made once.

## 2. Module Layering

Enforced by CMake (`cmake/module.cmake`): each layer may link only layers above it. The include rules CMake cannot see are enforced by the `boundary_lint` unit test (`tests/lint/`): family headers (`model/<family>/`) are included only inside their family, `kernels/arch/` only from `kernels/arch/` and families, and feature identifiers in generic code are capped per file by `tests/lint/boundary_allowlist.txt`, a ratchet that only goes down.

| Module | Owns |
|---|---|
| `base` | `Result<T>`, logging, timing, CPU topology & ISA detection, host memory queries, parallel-for |
| `gguf` | Pure GGUF v3 mmap reader (`gguf.cpp`), table-driven companion file discovery (`companion.cpp`), `QuantType` geometry table (`quant.h/.cpp` with compile-time `quant_block_elems`/`quant_block_bytes`) |
| `gpu` | Sole CUDA runtime/driver wrapper: `Device`, `Stream`, `Event`, `Graph`, `ChunkPool`, `VirtualBuffer`, `PinnedBuffer`, `Doorbell`, peer copy |
| `kernels` | Generic GPU & CPU compute ops (`quant/` with `quant_blocks.cuh`/`quant_codebooks.cuh`/`quant_traits.cuh`, `float/`, `cpu/` runtime ISA dispatch, `norm`, `activations` (`glu` with `GluAct` Silu/GeluTanh, sigmoid gate, `scale`, `softcap`), `rope` (text with optional frequency factors, and M-RoPE), `sampler`/`sampler_spec`, `router` (softmax top-k with an optional per-expert scale), `moe_combine`, `p2p`, `commit_rows` (`select_commit_rows`: accepted verify entry -> committed slot), `kv_tier` (KV RAM tier block cache over pinned host K/V), `attention` (paged causal attention with an optional sliding window over the page table: `kv_write` through the shared F16/Q8_0 row encoder `kv_encode.cuh`, `attend` = a port of ggml's MMA flash attention, one 64-cell KV tile per page, context split + combine for small steps, launch shape fixed by tokens/heads/visible span so it captures into graphs; `attention_init()` is called by the families that use it)). Never includes `kernels/arch/` |
| `runtime` | Strictly model-agnostic execution services (cannot link `kernels_arch`): `HostTier` (pinned host RAM slabs), spec-driven paged `KvPool` (one page table over `KvGeometry::groups` of layers with different shapes, optional F16 side-row slabs), opaque region-based `StateSlots` + `VerifyScratch`, generic disk `RowStore`, `ExpertStore` + `MoeExecutor` (`moe_planner`, `moe_cache`, `moe_stream`, `moe_executor`; each layer's GLU activation is `MoeLayerDesc::act`, applied the same way on the cache, stream and CPU paths), `Tuner`, P2P transport (`TpComm`: all-reduce, logits gather, a generic rank 0 -> rank 1 `broadcast` slot, sized by the drafters' `peer_broadcast_bytes`) |
| `kernels_arch` | Model-architecture kernels under `kernels/arch/` (`qsa`, `gdn`, `hc`, `ple`, `dflash`, `vision`) in their own target, linkable only by model families and the tests/tools that drive them directly. `arch_init()` (`arch/arch.h`) does their one-time setup; the family calls it from its loader on the device it loads on |
| `model` | The family-neutral model API: `Model`, `ModelSpec`, `StepPlan` / `SeqSlice` with its `SequenceView`, `ModelLoader` / `LoadRequest` / `LoadedModel` (`loader.h`: one load call returns every TP rank's shard and the family's drafters), the `Drafter` seam (`drafter.h`: `DraftConfig` per `--spec` kind, `DraftRequirements` read after load, `reserve_fixed` / `bind` / `warm_up`, `on_admit` / `on_target_step` / `propose` / `on_finish` over a draft slot, `DraftStaging` with `stage_draft` / `stage_one_hot`), `VisionEncoder`, image decoding |
| `engine` | Model-agnostic orchestration split into `engine.cpp` (facade/loop), `engine_init.cpp` (budgeting & startup), `memory_planner.cpp` (elastic VRAM policy), `sequence_manager.cpp` (admission & radix `PrefixCache`), `step_runner.cpp` (prefill/decode plans, CUDA graphs, sampling), `spec_controller.cpp` (generic draft verify/commit), `spec.{h,cpp}` (the engine's own `NgramDrafter` over `SuffixDrafter` prompt lookup and the `DraftPolicy` cost model), `draft_arbiter.{h,cpp}` (`DraftArbiter`: the cascade, n-gram first and then the family's drafters, shared draft slots, verify width/mode, logit rows and broadcast bytes from `DraftRequirements`, per-drafter stats and the startup line), `spec_stats.{h,cpp}` (per-drafter `SpecStats` behind the per-request and session speculate log lines). `Engine::create` takes the `ModelLoader` that loads every rank's shard; `EngineOptions::drafts` lists the `--spec` drafters, the engine keeping `ngram` and passing the family's kinds on in `LoadRequest::drafts`. The engine neither includes nor links a family |
| `text` | BPE `Tokenizer`, `PreTokenizer`, Jinja `ChatTemplate`, `OutputParser` interface, and `TextPipeline` bundle. Family text behaviour (pre-tokenizer split, extra end-of-generation token texts, output parser) lives in `text/families/<family>/` and is listed only in `text/families/registry.cpp`; the generic files resolve through it |
| `server` | OpenAI-compatible HTTP + SSE endpoints driven by `Engine` + `TextPipeline` |
| `model_qwen4` | The Qwen4 family (`model/qwen4/`: MoE & dense FFN, the PLE rows on disk (`PleIo`: a `RowStore`, its doorbell and the prefill read-ahead, owned by rank 0; the loader points rank 1 at rank 0's buffers), the drafters `MtpDraft` (the MTP block's per-slot residual chain) and `DflashDrafter` (over `DflashDraft` / `DflashModel`), `qwen4/vision/`) and its `ModelLoader` (`qwen4_loader()` in `qwen4_loader.h`, which validates the family's `--spec` kinds and builds their drafters); it sits after `server`, so only `app` (and the tests and tools that drive the family directly) link it |
| `app` | Grouped CLI configuration (`cli.cpp`), the model family registry (`registry.cpp`: `find_model_loader` matches `general.architecture` against each family's loader; the one generic file that includes family headers), and startup wiring (`main.cpp`) |

## 3. Core Invariants

### Elastic VRAM & CUDA Graphs
- Elastic regions (expert cache, KV pages, recurrent state slots, prefill scratch) use fixed virtual address ranges (`gpu::VirtualBuffer`) backed by 2 MiB `gpu::ChunkPool` physical chunks. Fixed VAs allow remapping without re-capturing decode graphs.
- **Fenced remaps only:** all `cuMemUnmap` / resize operations run on the engine thread *between steps*, after synchronizing events on every stream of every GPU.
- **Zero-on-recycle:** recycled chunks are zeroed before reuse.
- **Zero tail:** a quantized matmul whose `n_in` is not a multiple of 256 reads up to `kernels::matmul_tail_bytes()` past each matrix (MMQ steps 256 values at a time; `kernels.h`). Every buffer of weight matrices (the `ExpertStore` banks, expert slot arrays, the streaming double buffer, the dense and vision arenas) keeps that many zeroed bytes after its last matrix; a slot array only ever holds experts of its own type, and a streamed run of experts is copied on over the tail, so the bytes after every matrix decode to finite values.
- **Fixed peer buffers:** buffers accessed over P2P live in fixed allocations outside the elastic pool.

### Step Execution
- Steps are either **decode** (all running sequences, 1 or `W` tokens each, graphed) or **prefill** (one sequence, chunked to memory + latency cap). No mixed prefill/decode steps.
- **MoE decode:** router/top-k -> GPU classify (hit / PCIe fetch / CPU miss with fractional fetch credit) -> GPU doorbell wakes CPU workers -> side stream fetches misses while main stream computes shared + hits + fetched -> doorbell wait + fp32 merge. A plain arm (no doorbell, fetch all misses) is also graphed and selected online by the tuner.
- **MoE prefill:** chooses on-demand, routed (unique set + CPU split), or streamed (double-buffered layer N+1 prefetch) by token count and online cutoff tuner.
- **Sequence history:** every `SeqSlice` points at a read-only `SequenceView` of its sequence (tokens and position map, `model/sequence_view.h`), rebuilt each step and valid only for that step. The engine stages tokens, cells and positions; inputs a model derives from earlier cells (Qwen4's PLE n-gram predecessors, the indexer's block-first positions) come from the view.
- **Step inputs and doorbells:** every step has a monotonic `ModelRuntime::step_seq`. `Graph::launch` patches captured memop waits to it and the MoE step uses it, so a model's async host reads started in `prepare()` ring a doorbell with the same value, which the stream waits on right before the first consumer (Qwen4: the PLE rows, read on rank 0 while the layers before the first PLE layer run). The engine calls `Model::await_io` on every rank before a step's timed region (so tuners never time a drain) and again after enqueue, before it waits on the GPU. `step_seq == 0` (warm-up verify, drafter runtimes, direct callers) means the model finishes its inputs inside `prepare()`.
- **Prefill read-ahead:** after a prefill chunk is enqueued and its reads awaited, the engine hints `Model::prefetch` with the chunk the scheduler would pick next (`StepLookahead`: sequence view, first cell, length). A model may start reading that chunk's inputs while the GPU finishes; the chunk's `prepare()` consumes them only on an exact match and reports another `StepShape::staging_set`. Captured graphs read set 0, so a step on another set runs eagerly. Decode and verify cannot read ahead: their tokens do not exist before the previous step samples.
- **Speculative verify:** verify steps (`W` tokens) write into non-mutating `VerifyScratch`; `commit(L)` applies accepted tokens on-device so one graph handles any accepted count `L`.

### Auto-Tuning
- Startup `HostProfile` measures per-GPU H2D bandwidth (alone and simultaneous), CPU expert throughput vs threads, and combined CPU+H2D throughput after weight upload warms PCIe.
- Online A/B tuners (`Tuner`) adjust decode fetch share / plain arm (per batch bucket & verify width) and routed-vs-streamed prefill cutoff using whole-step GPU events.

## 4. Extension Boundaries

Adding a new model family or quantization format touches only well-defined seams:

- **Model (`src/model/`):** implement `Model` (reporting `ModelSpec` with `KvGeometry`, opaque `StateLayout` regions, optional `moe_layers`, and `SamplingDefaults`) provide a `ModelLoader` for its `general.architecture`, and add it to the list in `app/registry.cpp`. Dense models leave `moe_layers` empty and `Engine` skips all MoE services automatically. Inputs a family reads on the host each step (Qwen4's PLE rows) stay inside the family behind `await_io` / `prefetch`, with the fixed VRAM they add to prefill chunks reported by `prefill_fixed_bytes`; a multi-rank family wires its ranks together in its loader (Qwen4: `read_step_inputs_from`). The engine owns no feature state for them.
- **Drafters (`src/model/drafter.h`):** a family's speculative drafter implements `Drafter` and is returned in `LoadedModel::drafters` for the `--spec` kinds it accepts (its loader validates them). It states what it needs in `DraftRequirements` (drafts per round, chain or block verify, LM-head rows, rank 0 -> rank 1 broadcast bytes), sizes its fixed VRAM in `reserve_fixed`, takes streams in `bind`, follows the target through `on_target_step` and stages rows in `propose`. `DraftArbiter` asks the drafters in cascade order each round; the engine never names a drafter.
- **Architecture Kernels (`src/kernels/arch/`):** place model-specific CUDA kernels here (target `kernels_arch`) rather than in generic `src/kernels/`; generic layers must not include or link them.
- **Quantization (`src/gguf/quant.h`, `src/kernels/quant/`):** `AM_QUANT_TYPES` is the single source of truth for block geometry; `quant_blocks.cuh` and `quant_traits.cuh` enforce compile-time `static_assert`s verifying every block struct size and every `AM_GPU_*_TYPES` dispatch entry has a matching `QuantTraits` specialization.
- **Text & Server (`src/text/`):** add a `text/families/<family>/` directory (pre-tokenizer split, end-of-generation token texts, `OutputParser`) and one entry in `text/families/registry.cpp`; `server` and `engine` remain completely model-agnostic.
