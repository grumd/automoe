# Agnes 3.1 (Flash / Pro)

- **Architecture:** `qwen4exp` (`Agnes-AI/Agnes-3.1-Flash`, `Agnes-AI/Agnes-3.1-Pro`)
- **Status:** Supported
- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, F16/Q8_0 KV cache + KV RAM offload, external engram PLE, vision (`mmproj`), YaRN RoPE scaling (up to 1M context on Pro), reasoning (`<think>`), tool calls, n-gram speculation.

## KLD

Measured with `automoe` vs `llama.cpp b13527` against `Agnes-3.1-Flash` BF16 (F32 KV, F32 activations, Flash Attention off).

Corpus: [`fast-v4`](../kld-corpus/fast-v4.md).

| Quant | automoe | llama.cpp | Ratio |
|---|---:|---:|---:|
| `Q4_K_M` | 0.0607 | 0.0608 | 0.998x |

- Uses `engram-Q8_0` against the BF16 model with BF16 engram.

## Speed

Measured on 2x RTX 3080 20 GB + Ryzen 7 9800X3D with `Agnes-3.1-Flash` `Q4_K_M` + `engram-Q8_0` (F16 KV, no speculation).

| Metric | automoe |
|---|---:|
| Decode @ 4k | 154.8 tok/s |
| Decode @ 64k | 140.8 tok/s |
| Prefill 64 (warm) | 0.07 s (1,755 tok/s) |
| Prefill 512 (warm) | 0.17 s (3,392 tok/s) |
| Prefill 4k | 0.89 s (4,961 tok/s) |
| Prefill 16k | 3.17 s (5,258 tok/s) |

- **automoe:** `--gpus 0,1` defaults.
