# automoe

A C++20/CUDA inference server for GGUF models on consumer systems. It measures PCIe, RAM, and CPU speed at startup and splits weights, expert caches, and KV across the GPUs and host RAM without manual tuning.

Currently supports:
- **Qwen4-35B**: MTP, DFlash2 external engram (PLE), vision mmproj GGUF,.

## Build

Requires Linux, CMake 3.28+, Ninja, a C++20 compiler, and CUDA Toolkit 13+.

With the included preset (uses `ccache` and `CMAKE_CUDA_ARCHITECTURES=native`):

```bash
cmake --preset release
cmake --build --preset release
```

Or directly:

```bash
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=native \
  -DAUTOMOE_BUILD_TESTS=OFF
cmake --build build
```

Pass `-DCMAKE_CUDA_ARCHITECTURES=<arch>` (e.g. `86`, `89`, `120`) to target a specific GPU architecture.

The server binary is built at `build/release/bin/automoe` (or `build/bin/automoe`).

## Options

| Flag | Default | Description |
|---|---|---|
| `--model PATH` | *(required)* | GGUF model path. Can be used multiple times to add an engram PLE file, or a vision `mmproj`. Splits (`-0000X-of-0000Y.gguf`) are discovered automatically. |
| `--gpus LIST` | `0` | Comma-separated CUDA device ordinals (1 or 2 GPUs; 2 GPUs run tensor-parallel). |
| `--max-context N\|auto` | `auto` | Maximum context length in tokens (`auto` picks the largest that fits). |
| `--kv-cache-type TYPE` | `f16` | KV cache type: `f16` or `q8_0`. |
| `--kv-ram-offload MODE` | `auto` | Offload KV cache to system RAM behind a VRAM cache (`auto`, `on`, or `off`). |
| `--keep-free-vram-mib N` | `512` | VRAM headroom to leave free on each GPU (MiB). |
| `--keep-free-ram-mib N` | `2048` | System RAM headroom to leave free (MiB). |
| `--prefix-cache-ram-mib N\|auto` | `8192` | System RAM cap for cached past sessions and rewind points in MiB (`0` = VRAM-only, `auto` = follow `--keep-free-ram-mib`). |
| `--spec LIST` | `off` | Speculative decoding: `off`, `mtp`, `ngram`, `mtp,ngram`, or `dflash`. |
| `--spec-mtp-n-max N` | `2` | MTP drafts per round (`1..8`). |
| `--spec-mtp-p-min P` | `0.5` | Drop MTP drafts with probability below `P` (`0` = off). |
| `--spec-ngram-n-max N` | `8` | N-gram drafts per round (`1..16`). |
| `--draft-model PATH` | — | DFlash2 draft GGUF (required with `--spec dflash`). |
| `--spec-dflash-n-max N` | `7` | DFlash2 drafts per round (`1..7`). |
| `--spec-dflash-p-min P` | `0` | Drop DFlash2 drafts with probability below `P` (`0` = off). |
| `--host HOST` | `127.0.0.1` | Listen address. |
| `--port N` | `8080` | Listen port. |

### Memory & Tuning

Most setups work out of the box with just `--model` (and `--gpus 0,1` for two GPUs). At startup, `automoe` measures your GPUs, RAM, and CPU and configures placement automatically:

- **Expert cache:** When all routed experts fit in VRAM alongside the KV cache, they load directly into VRAM without keeping a duplicate copy in RAM. Otherwise, `automoe` caches the hottest experts in VRAM and runs cache misses on the CPU.
- **KV cache offload (`--kv-ram-offload auto`):** With `--kv-ram-offload auto` KV stays fully in VRAM when all experts and the target context fit; otherwise offloads the KV cache to RAM behind a VRAM block cache so long context doesn't evict experts from VRAM. No effect on quality, saves VRAM for more expert cache, costs ~1% decode speed at short context for a much faster decode at long context.
- **KV cache quantization (`--kv-cache-type q8_0`):** Use `--kv-cache-type q8_0` to reduce context storage footprint by ~45%. KLD between q8_0 and f16 at 256k of context: Mean 0.004-0.009, p99 0.067-0.085. That's like going from UD-Q5_K_XL to UD-Q5_K_S.
- **Context length (`--max-context auto`):** Picks the largest context up to the model's limit that fits available VRAM (and RAM when KV offload is active).
- **Session prefix cache (`--prefix-cache-ram-mib`):** Keeps the active session's state in VRAM and spills older rewind points and inactive sessions to RAM up to the cap (default `8192` MiB), so switching back to earlier chats avoids re-prefilling.

### Examples

Single GPU:

```bash
./build/release/bin/automoe \
  --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
```

Two GPUs (tensor-parallel) with external engram, MTP and vision:

```bash
./build/release/bin/automoe \
  --gpus 0,1 \
  --model Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --model Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --model mmproj-BF16.gguf \
  --spec mtp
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

## Speed vs Strata & Basalt-Ampere

2x RTX 3080 20 GB; `Qwen4-35B-A3B UD-Q6_K_XL + engram-Q8_0`, 512k context. Strata v0.2.30 (engine 0.1.79). Basalt-Ampere v0.7.2-ampere.1 runs a `.basalt` pack converted from the same UD-Q6_K_XL.

### Decode

Plain (no MTP), 1024 generated tokens per run, temperature 0, median of 3 timed runs after warm-up. Config 1 is 1 GPU + CPU split with f16 KV (automoe ~14.4 GiB expert cache, Strata ~13.8 GiB); config 2 keeps all experts in VRAM across 2 GPUs with q8_0 / int8 KV.

| Depth | 1 GPU automoe | 1 GPU Strata | 1 GPU Basalt | 2 GPUs automoe | 2 GPUs Strata | 2 GPUs Basalt |
|---:|---:|---:|---:|---:|---:|---:|
| <1k | 123.9 | 136.6 | 121.6 | 173.6 | 152.4 | 124.7 |
| 4k | 120.1 | 132.3 | 118.5 | 162.5 | 146.3 | 122.7 |
| 16k | 118.8 | 130.1 | 116.6 | 161.9 | 144.6 | 121.2 |
| 32k | 117.7 | 128.7 | 115.4 | 161.0 | 142.2 | 119.2 |
| 64k | 114.8 | 122.4 | 111.2 | 155.0 | 135.0 | 116.3 |
| 128k | 111.8 | 114.7 | 107.5 | 151.5 | 126.3 | 110.5 |
| 256k | 106.4 | 103.3 | 103.3 | 145.7 | 113.9 | 101.2 |

### Prefill

**1 GPU + CPU split (f16 KV)**

| Prompt tokens | automoe | Strata | Basalt |
|---:|---:|---:|---:|
| 512 | 0.38 s (1,513) | 0.60 s (957) | 0.49 s (1,180) |
| 4k | 1.30 s (3,205) | 1.73 s (2,404) | 1.03 s (4,058) |
| 32k | 10.19 s (3,222) | 15.51 s (2,116) | 5.81 s (5,651) |

**2 GPUs, all experts in VRAM (q8_0 / int8 KV)**

| Prompt tokens | automoe | Strata | Basalt |
|---:|---:|---:|---:|
| 512 | 0.16 s (3,550) | 0.21 s (2,680) | 0.26 s (2,234) |
| 4k | 0.73 s (5,680) | 0.87 s (4,761) | 0.82 s (5,046) |
| 32k | 5.54 s (5,928) | 3.96 s (8,289) | 6.20 s (5,296) |

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module layout and internal design.
