# automoe

A C++20/CUDA inference server for GGUF mixture-of-experts and dense models on consumer GPUs. It measures PCIe, RAM, and CPU speed at startup and splits weights, expert caches, and KV across 1 or 2 GPUs and host RAM without manual layer tuning.

Currently supports the Qwen4 family (`qwen4exp`, MoE and dense), external engram PLE tables, Qwen3-VL vision projectors (`mmproj`), and speculative decoding (MTP, n-gram, DFlash2) behind an OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/models`, `/health`).

## Build

Requires Linux, CMake 3.28+, Ninja, a C++20 compiler, and CUDA Toolkit 13+.

With the included preset (uses `ccache` and targets SM86 by default):

```bash
cmake --preset release
cmake --build --preset release
```

Or directly (set `CMAKE_CUDA_ARCHITECTURES` for your GPU, e.g. `native`, `86`, `89`, `120`):

```bash
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DAUTOMOE_BUILD_TESTS=OFF
cmake --build build
```

The server binary is built at `build/release/bin/automoe` (or `build/bin/automoe`).

## Options

| Flag | Default | Description |
|---|---|---|
| `--model PATH` | *(required)* | GGUF model path. Repeat to add split parts, an engram PLE file, or a vision `mmproj`. Numbered splits (`-00001-of-0000N.gguf`) are discovered automatically. |
| `--host HOST` | `127.0.0.1` | Listen address. |
| `--port N` | `8080` | Listen port. |
| `--gpus LIST` | `0` | Comma-separated CUDA device ordinals (1 or 2 GPUs; 2 GPUs run tensor-parallel). |
| `--max-context N\|auto` | `auto` | Maximum context length in tokens (`auto` picks the largest that fits VRAM and, with KV offload, RAM). |
| `--kv-ram-offload MODE` | `auto` | Offload KV cache to system RAM behind a VRAM cache (`auto`, `on`, or `off`). |
| `--keep-free-vram-mib N` | `0` | VRAM headroom to leave free on each GPU (MiB). |
| `--keep-free-ram-mib N` | `2048` | System RAM headroom to leave free (MiB). |
| `--prefix-cache-ram-mib N\|auto` | `8192` | System RAM cap for cached past sessions and rewind points in MiB (`0` = VRAM-only, `auto` = use remaining RAM). |
| `--spec LIST` | `off` | Speculative decoding: `off`, `mtp`, `ngram`, `mtp,ngram`, or `dflash`. |
| `--spec-mtp-n-max N` | `2` | MTP drafts per round (`1..8`). |
| `--spec-mtp-p-min P` | `0.5` | Drop MTP drafts with probability below `P` (`0` = off). |
| `--spec-ngram-n-max N` | `8` | N-gram drafts per round (`1..16`). |
| `--draft-model PATH` | — | DFlash2 draft GGUF (required with `--spec dflash`). |
| `--spec-dflash-n-max N` | `7` | DFlash2 drafts per round (`1..7`). |
| `--spec-dflash-p-min P` | `0` | Drop DFlash2 drafts with probability below `P` (`0` = off). |

### Memory & Tuning

Most setups work out of the box with just `--model` (and `--gpus 0,1` for two GPUs). At startup, `automoe` measures your GPUs, RAM, and CPU and configures placement automatically:

- **Expert cache:** When all routed experts fit in VRAM alongside the KV cache, they load directly into VRAM without keeping a duplicate copy in RAM. Otherwise, `automoe` caches the hottest experts in VRAM and runs cache misses on the CPU.
- **KV cache (`--kv-ram-offload auto`):** Uses FP16 KV. Stays fully in VRAM when all experts and the target context fit; otherwise offloads the KV cache to RAM behind a VRAM block cache so long context doesn't evict experts from VRAM.
- **Context length (`--max-context auto`):** Picks the largest context up to the model's limit that fits available VRAM (and RAM when KV offload is active).
- **Session prefix cache (`--prefix-cache-ram-mib`):** Keeps the active session's state in VRAM and spills older rewind points and inactive sessions to RAM up to the cap (default `8192` MiB), so switching back to earlier chats avoids re-prefilling.

**Common adjustments:**

- **Keep everything in VRAM at a shorter context:** Set `--max-context` (e.g. `131072` or `262144`) if you don't need the full context window and want `auto` to keep KV purely in VRAM.
- **Leave memory for other apps:** Set `--keep-free-vram-mib` or `--keep-free-ram-mib`.
- **Cache more (or fewer) past sessions:** Raise `--prefix-cache-ram-mib` (or pass `auto`) when juggling multiple long agent sessions, or lower it / set `0` to save RAM. It never affects the active session.

### Examples

Single GPU:

```bash
./build/release/bin/automoe \
  --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

Two GPUs (tensor-parallel) with external engram PLE table and MTP speculation:

```bash
./build/release/bin/automoe \
  --gpus 0,1 \
  --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --model Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --spec mtp \
  --host 0.0.0.0 --port 8080
```

With vision projector:

```bash
./build/release/bin/automoe \
  --gpus 0,1 \
  --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --model Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --model mmproj-BF16.gguf \
  --spec mtp
```

With DFlash2 draft model:

```bash
./build/release/bin/automoe \
  --gpus 0,1 \
  --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --model Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --spec dflash \
  --draft-model dflash-Qwen4-35B-A3B-Q8_0.gguf
```

## KLD vs llama.cpp

Teacher-forced KL divergence against the `Qwen4-35B-A3B` BF16 top-2048 log-probability reference, pooled across 604,604 tokens in 5 domains (`wiki`, `code`, `text`, `chat`, and 128k `long`), using the same Unsloth GGUFs and BF16 engram table in both engines (`llama.cpp` commit `c59af87cb`).

| Quant | automoe KLD | llama.cpp KLD | Ratio |
|---|---:|---:|---:|
| `UD-Q8_K_XL` | 0.0379 | 0.0380 | 0.996x |
| `Q8_0` | 0.0536 | 0.0540 | 0.994x |
| `UD-Q6_K_XL` | 0.0583 | 0.0581 | 1.004x |
| `UD-Q6_K` | 0.0603 | 0.0605 | 0.998x |
| `UD-Q5_K_XL` | 0.0685 | 0.0683 | 1.004x |
| `UD-Q5_K_M` | 0.0722 | 0.0723 | 0.999x |
| `UD-Q5_K_S` | 0.0765 | 0.0759 | 1.008x |
| `UD-Q4_K_XL` | 0.0815 | 0.0814 | 1.002x |
| `UD-Q4_K_M` | 0.1046 | 0.1046 | 0.999x |
| `UD-IQ4_NL` | 0.1212 | 0.1215 | 0.997x |
| `UD-Q3_K_XL` | 0.1352 | 0.1358 | 0.995x |
| `UD-IQ4_XS` | 0.1394 | 0.1395 | 1.000x |
| `UD-IQ3_S` | 0.1548 | 0.1548 | 1.000x |
| `UD-IQ3_XXS` | 0.1760 | 0.1756 | 1.002x |
| `UD-Q2_K_XL` | 0.2284 | 0.2281 | 1.002x |
| `UD-IQ2_M` | 0.2515 | 0.2512 | 1.001x |
| `UD-IQ2_S` | 0.2987 | 0.2986 | 1.000x |
| `UD-IQ2_XS` | 0.3454 | 0.3453 | 1.000x |
| `UD-IQ2_XXS` | 0.3960 | 0.3962 | 0.999x |
| `UD-IQ1_M` | 0.4584 | 0.4584 | 1.000x |
| `UD-IQ1_S` | 0.5356 | 0.5355 | 1.000x |

Vision KLD (`UD-Q4_K_XL` + `engram-Q8_0` + `mmproj-BF16.gguf`, 20 image prompts / 2,140 scored positions): **0.0438** vs `llama.cpp` **0.0445** (**0.983x**).

## Speed vs Strata & llama.cpp

Measured on 2x RTX 3080 20 GB (PCIe 4.0 x8 P2P), Ryzen 7 9800X3D, 96 GB DDR5, with fp16 KV cache on all three engines (`Strata 0.1.79`, `llama.cpp c59af87cb`). Median of 3 runs after warmup, temperature 0, thinking off, streaming `/v1/chat/completions`.

### Decode — 2 GPUs, All Weights in VRAM (tok/s)

`UD-Q4_K_XL` + `engram-Q8_0` across 2x RTX 3080 20 GB. 512 generated tokens per run on prose and C++ code prompts at `<1k` (~120 prompt tokens) and `128k` (~120k–128k prompt tokens). MTP uses the same settings on all three engines (`n-max=3` drafts, `p-min=0.5`, suffix/n-gram drafting off).

| Workload | Depth | automoe (plain) | automoe (MTP) | Strata (plain) | Strata (MTP) | llama.cpp (plain) | llama.cpp (MTP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | <1k | **180.6** | **217.9** | 166.1 | 187.9 | 117.9 | 114.4 |
| Code | <1k | **181.4** | **336.3** | 166.2 | 286.3 | 117.9 | 187.4 |
| Prose | 128k | **142.1** | **198.5** | 137.5 | 156.7 | 98.5 | 96.6 |
| Code | 128k | **143.9** | **243.5** | 139.9 | 218.7 | 99.3 | 140.2 |

### Decode — 1 GPU + CPU Split (tok/s)

`UD-Q6_K_XL` + `engram-Q8_0` on 1x RTX 3080 20 GB + Ryzen 7 9800X3D (AVX-512), fp16 KV, same prompts and MTP settings (`n-max=3`, `p-min=0.5`, suffix/n-gram off). `automoe` holds ~57–62% of routed experts in VRAM and runs cache misses on 7 CPU workers; `Strata` holds ~55–59% in VRAM with 7 CPU workers; `llama.cpp` uses `-fit on`.

| Workload | Depth | automoe (plain) | automoe (MTP) | Strata (plain) | Strata (MTP) | llama.cpp (plain) | llama.cpp (MTP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | <1k | 125.1 | 144.2 | **137.5** | **156.9** | 55.3 | 44.2 |
| Code | <1k | 123.9 | 199.8 | **134.7** | **213.3** | 55.4 | 65.0 |
| Prose | 128k | 105.1 | 122.6 | **117.2** | **131.4** | 50.8 | 42.4 |
| Code | 128k | 104.5 | 142.1 | **115.6** | **167.9** | 51.0 | 56.1 |

### Prefill (tok/s)

Cold prefill, 2 GPUs (`UD-Q4_K_XL` + `engram-Q8_0`, fp16 KV):

| Prompt Size | automoe (plain) | automoe (MTP) | Strata (MTP) | llama.cpp |
|---:|---:|---:|---:|---:|
| 1k | **4,454** | 4,184 | 3,170 | 3,470 |
| 4k | **5,899** | 5,422 | 3,518 | 4,259 |
| 16k | **6,239** | 5,801 | 5,070 | 5,457 |

Cold prefill, 1 GPU + CPU split (`UD-Q6_K_XL` + `engram-Q8_0`, fp16 KV):

| Prompt Size | automoe (plain) | automoe (MTP) | Strata (MTP) | llama.cpp |
|---:|---:|---:|---:|---:|
| 1k | **2,043** | 1,953 | 1,752 | 951 |
| 4k | 2,242 | 2,000 | **2,515** | 1,351 |
| 16k | **3,269** | 3,011 | 2,074 | 1,522 |

On a 20-turn cached agent session (2 GPUs, 22.7k final context), mean time-to-first-token for turns 2–20 is **0.26 s** (`automoe` plain) / **0.27 s** (`automoe` MTP) vs **0.42 s** (`Strata`, fp16 KV).

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module layout and internal design.
