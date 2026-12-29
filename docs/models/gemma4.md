# Gemma 4 26B-A4B

- **Architecture:** `gemma4`
- **Status:** Experimental
- **Features:** 1 GPU, F16/Q8_0 KV cache, n-gram speculation, sliding-window (1024) + global attention, GeGLU dense MLP + routed experts, tied LM head, final logit softcap.
- **Limitations:** Single GPU only (no TP=2), text-only (no vision/`mmproj`), no MTP or DFlash2.

## KLD

Measured with `automoe 0.1.0` vs `llama.cpp` against `gemma-4-26B-A4B-it` BF16.

Corpora: legacy text corpus (pooled; not yet migrated to `v4`).

| Quant | automoe | llama.cpp | Ratio |
|---|---:|---:|---:|
| `UD-Q4_K_XL` | 0.5477 | 0.5520 | 0.992x |

- `q8_0` KV: `0.5579` (`0.977x` vs llama.cpp `q8_0`).

## Speed

Measured on 1 GPU with `Unsloth UD-Q4_K_XL` (F16 KV, context `132096`, no speculation).

| Metric | automoe `0.1.0` | llama.cpp |
|---|---:|---:|
| Decode @ 4k | 138.5 tok/s | 99.5 tok/s |
| Decode @ 64k | 107.9 tok/s | 88.8 tok/s |
| Decode @ 128k | 105.5 tok/s | 74.9 tok/s |
| Prefill 1k | 0.20 s (5,334 tok/s) | 0.55 s (1,946 tok/s) |
| Prefill 4k | 0.71 s (5,845 tok/s) | 1.64 s (2,531 tok/s) |
| Prefill 16k | 3.08 s (5,335 tok/s) | 6.22 s (2,642 tok/s) |

- **llama.cpp:** `-fa on` with default auto-fit (`-ngl 99` OOMs on 1 GPU at 128k context).
