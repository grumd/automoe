# Agnes 3.1 (Flash / Pro)

- **Architecture:** `qwen4exp` (`Agnes-AI/Agnes-3.1-Flash`, `Agnes-AI/Agnes-3.1-Pro`)
- **Status:** Supported
- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, F16/Q8_0 KV cache + KV RAM offload, external engram PLE, vision (`mmproj`), YaRN RoPE scaling (up to 1M context on Pro), reasoning (`<think>`), tool calls, n-gram speculation.

## KLD

Measured with `automoe` vs `llama.cpp` (`055a5ff6d`) on `Agnes-3.1-Flash` (`Q4_K_M` + `engram-Q8_0`) against `llama.cpp`'s unfused `Q4_K_M` reference (`GGML_CUDA_DISABLE_FUSION=1`).

Corpus: [`fast-v4`](../kld-corpus/fast-v4.md).

| Comparison | KLD mean | KLD p99 | Same top | PPL |
|---|---:|---:|---:|---:|
| `automoe` vs `llama.cpp` (unfused) | 0.00781 | 0.0776 | 95.96% | 6.502 |
| `llama.cpp` (fused) vs `llama.cpp` (unfused) | 0.00738 | 0.0723 | 96.01% | 6.505 |
| `automoe` vs `llama.cpp` (fused) | 0.00773 | 0.0782 | 96.04% | 6.502 |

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
