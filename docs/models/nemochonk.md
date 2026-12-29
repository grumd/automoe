# NemoChonk Nano 95B-A7B

Supports Mistral's `NemoChonk-Nano-95B-A7B-Preview` (`nemochonk` architecture; Flash 422B-A24B is not supported).

- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, F16/Q8_0 KV cache + KV RAM offload, vision (`mmproj`), MTP speculation (inline or companion `--model`, depth 1–3), n-gram speculation, context up to 1M.
- **Limitations:** No DFlash2 (`mtp` / `ngram` only). No `response_format` JSON schema enforcement.

## KLD vs llama.cpp

Measured at automoe `0.4.0` (`UD-Q8_K_XL`) and `0.3.3` (`UD-IQ3_XXS`) vs llama.cpp `b13527`, against the original `mistralai/NemoChonk-Nano-95B-A7B-Preview` MXFP8/MXFP4 safetensors checkpoint (Mistral's vLLM fork on 1xH100), using the same Unsloth GGUFs in both engines.

| Quant | automoe KLD | llama.cpp KLD | Ratio |
|---|---:|---:|---:|
| `UD-Q8_K_XL` | 0.0091 | 0.0088 | 1.037x |
| `UD-IQ3_XXS` | 0.1355 | 0.1362 | 0.995x |

## Speed

Measured on 2x RTX 3080 20 GB + Ryzen 7 9800X3D with `Unsloth UD-Q8_K_XL`.

| Metric | automoe `0.4.0` | llama.cpp `b13527` |
|---|---:|---:|
| Decode @ 4k | 97.2 tok/s | 49.9 tok/s |
| Decode @ 64k | 94.4 tok/s | 50.0 tok/s |
| Prefill 64 (warm) | 0.13 s (955 tok/s) | 1.11 s (67 tok/s) |
| Prefill 512 (warm) | 0.43 s (1,408 tok/s) | 2.32 s (227 tok/s) |
| Prefill 4k | 2.07 s (2,000 tok/s) | 4.91 s (843 tok/s) |
| Prefill 16k | 5.14 s (3,195 tok/s) | 13.49 s (1,218 tok/s) |

- **automoe `0.4.0`**: `--gpus 0,1` defaults, F16 KV, no speculation.
- **llama.cpp `b13527`**: `-ngl 99 --moe-cache-fit --moe-cache-cpu-share 0.9 -fa on -c 131072 -lm dio -ub 8192 -b 8192 -t 8 -tb 8`; all experts in host RAM, resolved to `-cmoe --moe-cache-mib 12760 --moe-cache-cpu-share 0.9 -lm dio -t 8 -tb 8 -ub 8192 -b 8192`; default F16 KV, no speculation.
