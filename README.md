# automoe

A C++20/CUDA inference server for GGUF models on consumer systems. It measures PCIe, RAM, and CPU speed at startup and splits weights, expert caches, and KV across the GPUs and host RAM without manual tuning.

Currently supports:
- **[Qwen4-35B-A3B](docs/models/qwen4.md)** + MTP, DFlash2, external engram, vision.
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

Pass `-DCMAKE_CUDA_ARCHITECTURES=<arch>` (e.g. `86`, `89`, `120`) to target a specific GPU architecture.

The server binary is built at `build/release/bin/automoe` (or `build/bin/automoe`).

## Options

| Flag | Default | Description |
|---|---|---|
| `--model PATH` | *(required)* | GGUF model path. Repeat to add companion files (engram PLE, MTP, DFlash2, DFly2.1, or vision `mmproj`). Splits (`-0000X-of-0000Y.gguf`) are discovered automatically. |
| `--gpus LIST` | `0` | Comma-separated CUDA device ordinals (1 or 2 GPUs; 2 GPUs run tensor-parallel). |
| `--max-seqs N` | `4` | Maximum parallel sequences (`1..64`, no auto-adjustment; also sets the speculative verify batch size). |
| `--max-context N\|auto` | `auto` | Maximum context length in tokens (`auto` picks the largest that fits). |
| `--kv-cache-type TYPE` | `f16` | KV cache type: `f16` or `q8_0`. |
| `--kv-ram-offload MODE` | `auto` | Offload KV cache to system RAM behind a VRAM cache (`auto`, `on`, or `off`). |
| `--keep-free-vram-mib N` | `512` | VRAM headroom to leave free on each GPU (MiB). |
| `--keep-free-ram-mib N` | `4096` | System RAM headroom to leave free (MiB). |
| `--prefix-cache-ram-mib N\|auto` | `8192` | System RAM cap for cached past sessions and rewind points in MiB (`0` = VRAM-only, `auto` = follow `--keep-free-ram-mib`). |
| `--spec LIST` | `off` | Speculative decoding: `off`, `mtp`, `ngram`, `mtp,ngram`, `dflash`, `dfly`, or `dfly,ngram`. |
| `--spec-mtp-n-max N` | `2` | MTP drafts per round (`1..8`). |
| `--spec-mtp-p-min P` | `0.5` | Drop MTP drafts with probability below `P` (`0` = off). |
| `--spec-ngram-n-max N` | `8` | N-gram drafts per round (`1..16`). |
| `--spec-dflash-n-max N` | `7` | DFlash2 drafts per round (`1..7`). |
| `--spec-dflash-p-min P` | `0` | Drop DFlash2 drafts with probability below `P` (`0` = off). |
| `--spec-dfly-n-max N` | `7` | DFly2.1 drafts per round (`1..7`). |
| `--spec-dfly-p-min P` | `0` | Drop DFly2.1 drafts with confidence below `P` (`0` = off). |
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

## Models, KLD & Speed

Per-model support details, KLD vs `llama.cpp`, and speed benchmarks:

- [Qwen4-35B-A3B](docs/models/qwen4.md)
- [NemoChonk Nano 95B-A7B](docs/models/nemochonk.md)
- [Hy4.1-flash](docs/models/hy_v4_flash.md)

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module layout and internal design.
