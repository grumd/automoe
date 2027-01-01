# automoe

**Zero-config, fast CUDA inference server for your home PC.**

Runs standard GGUF quants out of the box, doesn't need a custom format.  
Automatically splits the model across GPUs and RAM, and tunes the inference parameters based on your hardware.  
Doesn't cut corners to get higher speeds: runs the exact GGUF you provide, with no runtime requantization and no lossy options enabled by default.

Supported models:
- **[Qwen4-35B-A3B](docs/models/qwen4.md)** + MTP, DFlash2, external engram, vision.
- **[Agnes 3.1 (Flash / Pro)](docs/models/agnes31.md)** + external engram, vision, YaRN up to 1M context.
- **[NemoChonk Nano 95B-A7B](docs/models/nemochonk.md)** + MTP, vision.
- **[Hy4.1-flash](docs/models/hy_v4_flash.md)** + DFly2.1, engram, vision.

## Quick start

```bash
automoe --model Qwen4-35B-A3B-UD-Q4_K_XL.gguf
```

Or for two GPUs with MTP and vision:

```bash
automoe \
  --gpus 0,1 \
  --model Qwen4-35B-A3B-UD-Q4_K_XL.gguf \
  --model mmproj-BF16.gguf \
  --spec mtp
```

## Build

Requires Linux, CMake 3.28+, Ninja, a C++20 compiler, and CUDA Toolkit 12.6+ (12.8+ for Blackwell / `sm_120`).

With the included preset:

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

The binary is built at `build/release/bin/automoe` (or `build/bin/automoe`).

## Options

| Flag | Default | Description |
|---|---|---|
| `--model` | *(required)* | GGUF paths, including MTP, engram, mmproj |
| `--gpus` | `0` | CUDA devices, comma separated (e.g. `--gpus 0,1`) |
| `--spec` | `off` | Speculative decoding: `off`, `mtp`, `ngram`, `mtp,ngram`, `dflash`, `dfly`, `dfly,ngram` |
| `--max-seqs` | `4` | Max parallel requests (`1..64`) |
| `--max-context` | `auto` | Max context in tokens |
| `--kv-cache-type` | `f16` | KV cache type: `f16`, `q8_0` |
| `--kv-ram-offload` | `auto` | Offload KV cache to RAM: `auto`, `on`, `off` |
| `--keep-free-vram-mib` | `512` | Free VRAM headroom in MiB: one value for all GPUs, or a list matching `--gpus` (e.g. `1024,512`) |
| `--keep-free-ram-mib` | `4096` | Free system RAM headroom (MiB) |
| `--prefix-cache-ram-mib` | `8192` | RAM cap for cached sessions in MiB |
| `--help` | - | Full list of options, including `--spec-*` tuning flags |

### What it does automatically

At startup, `automoe` measures your GPUs, PCIe, RAM, and CPU and configures placement automatically:

- **Expert cache:** When all routed experts fit in VRAM alongside the KV cache, they load directly into VRAM without keeping a copy in RAM. Otherwise, `automoe` caches the hottest experts in VRAM and runs cache misses on the CPU.
- **KV cache offload (`--kv-ram-offload auto`):** Keeps KV fully in VRAM when all experts and the target context fit; otherwise offloads the KV cache to RAM behind a VRAM block cache so long context doesn't evict experts from VRAM. No effect on quality, saves VRAM for more expert cache, costs ~1% decode speed at short context for much faster decode at long context.
- **Context length (`--max-context auto`):** Picks the largest context up to the model's limit that fits available VRAM/RAM.

### What you might want to set manually

- **Multiple GPUs (`--gpus 0,1`):** Run tensor-parallel across two GPUs. For now the engine only supports tensor parallelism and only with two GPUs. Layer parallel or more GPUs are planned for a future release.
- **KV cache quantization (`--kv-cache-type q8_0`):** Disabled by default (`f16`). Reduces context storage footprint by ~45%. KLD between `q8_0` and `f16` at 256k context: mean 0.004-0.009, p99 0.067-0.085 (roughly like going from UD-Q5_K_XL to UD-Q5_K_S).
- **Speculative decoding (`--spec`):** Enable MTP, ngram, DFlash, or DFly when your model supports it (e.g. `--spec mtp`).
- **Memory headroom (`--keep-free-vram-mib`, `--keep-free-ram-mib`):** Reserve extra VRAM or RAM to keep free for other apps. The rest is assumed available and will be used. Please do not resist.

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

Most kernels were ported from ggml. Single-token decode uses MMVQ, batched decode uses few-row MMQ, prefill uses MMQ for quantized weights. `F32`/`F16`/`BF16` use the float matmul paths (`mmvf`/`mmf`/tiled GEMM). `CPU VNNI` marks types with a dedicated AVX-512 VNNI kernel, otherwise falls back to AVX-512/AVX2/scalar.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module layout and internal design.
