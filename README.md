# automoe

A C++20/CUDA inference server for GGUF models on consumer systems. It measures PCIe, RAM, and CPU speed at startup and splits weights, expert caches, and KV across the GPUs and host RAM without manual tuning.

Currently supports:
- **[Qwen4-35B-A3B](docs/models/qwen4.md)** + MTP, DFlash2, external engram, vision.
- **[Agnes 3.1 (Flash / Pro)](docs/models/agnes31.md)** + external engram, vision, YaRN up to 1M context.
- **[NemoChonk Nano 95B-A7B](docs/models/nemochonk.md)** + MTP, vision.
- **[Hy4.1-flash](docs/models/hy_v4_flash.md)** + DFly2.1, engram, vision.

## Build

Requires Linux, CMake 3.28+, Ninja, a C++20 compiler, and CUDA Toolkit 12.6+ (12.8+ for Blackwell / `sm_120`).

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

Pass `-DCMAKE_CUDA_ARCHITECTURES=<arch>` to target a specific GPU architecture.

The server binary is built at `build/release/bin/automoe` (or `build/bin/automoe`).

## Options

| Flag | Default | Description |
|---|---|---|
| `--model` | *(required)* | GGUF paths, including MTP, engram, mmproj |
| `--gpus` | `0` | CUDA devices, comma separated (e.g. `--gpus 0,1`) |
| `--max-seqs` | `4` | Max parallel requests (`1..64`) |
| `--max-context` | `auto` | Max context in tokens |
| `--kv-cache-type` | `f16` | KV cache type: `f16`, `q8_0` |
| `--kv-ram-offload` | `auto` | Offload KV cache to RAM: `auto`, `on`, `off` |
| `--keep-free-vram-mib` | `512` | Free VRAM headroom in MiB: one value for all GPUs, or a list matching `--gpus` (e.g. `1024,512`) |
| `--keep-free-ram-mib` | `4096` | Free system RAM headroom (MiB) |
| `--prefix-cache-ram-mib` | `8192` | RAM cap for cached sessions in MiB |
| `--spec` | `off` | Speculative decoding: `off`, `mtp`, `ngram`, `mtp,ngram`, `dflash`, `dfly`, `dfly,ngram` |
| `--help` | - | Full list of options, including `--spec-*` tuning flags |

### Memory & Tuning

Most setups work out of the box with just `--model` (and `--gpus 0,1` for two GPUs). At startup, `automoe` measures your GPUs, RAM, and CPU and configures placement automatically:

- **Expert cache:** When all routed experts fit in VRAM alongside the KV cache, they load directly into VRAM without keeping a copy in RAM. Otherwise, `automoe` caches the hottest experts in VRAM and runs cache misses on the CPU.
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

## Models, KLD & Speed

Per-model support details, KLD vs `llama.cpp`, and speed benchmarks:

- [Qwen4-35B-A3B](docs/models/qwen4.md)
- [NemoChonk Nano 95B-A7B](docs/models/nemochonk.md)
- [Hy4.1-flash](docs/models/hy_v4_flash.md)

## GGUF tensor quant support

Individual tensor quant type support table.

For example, Unsloth's Qwen4-35B UD-Q4_K_XL uses a mix of Q8_0, Q6_K, Q5_K, Q4_K tensor quants, with some tensors using F32/F16/BF16, and PLE at IQ4_NL, and is fully supported. 

| Quant type | 1-token decode | Batch decode | Prefill | Engram / PLE | CPU | CPU VNNI |
|---|---|---|---|---|---|---|
| `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `IQ4_XS`, `Q3_K`, `IQ3_S`, `Q2_K` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S` | ✅ | ✅ | ✅ | ❌ | ✅ | ✅ |
| `Q5_1`, `Q5_0`, `Q4_1`, `Q4_0`, `IQ4_NL`, `Q2_0`, `Q1_0` | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |
| `NVFP4` | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |
| `MXFP4` | ✅ | ✅ | ✅ | ❌ | ✅ | ❌ |
| `BF16` | ✅ | ✅ | ✅ | ✅ | ✅ | ❌ |
| `F32`, `F16` | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ |
| `F8_E4M3` | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ |
| `I64`, `F64`, `I32`, `I16`, `Q8_K`, `Q8_1`, `I8`, `TQ2_0`, `TQ1_0` | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ |

Single-token decode uses MMVQ, batched decode uses few-row MMQ, prefill uses MMQ for quantized weights. `F32`/`F16`/`BF16` use the float matmul paths (`mmvf`/`mmf`/tiled GEMM). `CPU VNNI` marks types with a dedicated AVX-512 VNNI kernel, otherwise falls back to AVX-512/AVX2/scalar.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module layout and internal design.
