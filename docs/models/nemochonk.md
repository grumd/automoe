# NemoChonk Nano 95B-A7B

- **Architecture:** `nemochonk` (`NemoChonk-Nano-95B-A7B-Preview`)
- **Status:** Supported
- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, F16/Q8_0 KV cache + KV RAM offload, vision (`mmproj`), MTP speculation (inline or companion `--model`, depth 1–3), n-gram speculation, context up to 1M.
- **Limitations:** Flash 422B-A24B is not supported; no DFlash2 (`mtp` / `ngram` only); no `response_format` JSON schema enforcement.

## KLD

Measured with `automoe 0.5.0` vs `llama.cpp b13527` against llama.cpp's precise F32-activation / F32-KV reference using UD-Q8_K_XL (which is a lossless original precision GGUF conversion).

Corpora: [`fast-v4`](../kld-corpus/fast-v4.md) + [`long-v4`](../kld-corpus/long-v4.md) (pooled).

| Quant | automoe | llama.cpp | Ratio |
|---|---:|---:|---:|
| `UD-Q8_K_XL` | 0.00092 | 0.00099 | 0.931x |
| `UD-IQ3_XXS` | 0.03184 | 0.03178 | 1.002x |

## Speed

Measured on 2x RTX 3080 20 GB + Ryzen 7 9800X3D with `Unsloth UD-Q8_K_XL` (F16 KV, no speculation).

| Metric | automoe `0.5.0` | llama.cpp `b13527` |
|---|---:|---:|
| Decode @ 4k | 96.1 tok/s | 49.9 tok/s |
| Decode @ 64k | 93.9 tok/s | 50.0 tok/s |
| Prefill 64 (warm) | 0.13 s (978 tok/s) | 1.11 s (67 tok/s) |
| Prefill 512 (warm) | 0.39 s (1,466 tok/s) | 2.32 s (227 tok/s) |
| Prefill 4k | 1.90 s (2,178 tok/s) | 4.91 s (843 tok/s) |
| Prefill 16k | 5.15 s (3,190 tok/s) | 13.49 s (1,218 tok/s) |

- **automoe:** `--gpus 0,1` defaults.
- **llama.cpp:** `-ngl 99 --moe-cache-fit --moe-cache-cpu-share 0.9 -fa on -c 131072 -lm dio -ub 8192 -b 8192 -t 8 -tb 8` (resolved to `-cmoe --moe-cache-mib 12760`).
