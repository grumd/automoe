# Hy4.1-flash

Supports Tencent's `tencent/Hy4.1-flash` (`hy_v4_flash` architecture, 220B total / 12B active MoE).

- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, F16/Q8_0 KV cache + KV RAM offload, engram PLE, vision (`mmproj`), DFly2.1 speculation (inline or companion `--model`, `--spec dfly` / `dfly,ngram`), n-gram speculation, reasoning (`high` / `no_think`) and tool calls, context up to 1M.

## KLD vs llama.cpp

KL divergence against `Serveurperso/Hy4.1-flash-GGUF` BF16, using the same GGUF (`Serveurperso IQ3_XXS_XXL`, embedded Q8_0 engram) in automoe `0.4.0` and llama.cpp `b13527`.

| Corpus | automoe KLD | llama.cpp KLD | Ratio |
|---|---:|---:|---:|
| [`fast-v4`](../kld-corpus/fast-v4.md) | 0.2414 | 0.2392 | 1.009x |
| [`long-v4`](../kld-corpus/long-v4.md) | 0.5964 | 0.6010 | 0.992x |

## Quantization KLD comparison

Corpus: [fast-v4](../kld-corpus/fast-v4.md).

KLD against `Serveurperso/Hy4.1-flash-GGUF` BF16 GGUF. `BF16` engram uses `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF` BF16 PLE.

| Repo | Quant | Engram | KLD | Same top | PPL | Size without PLE/MTP |
|---|---|---|---:|---:|---:|---:|
| `jesdga/Hy4.1-flash-Basalt` | `NVFP4` | included (F8_E4M3) | 0.2070 | 87.96% | 18.41 | **92.62 GB** |
| `Serveurperso/Hy4.1-flash-GGUF` | `Q3_K_XL` | BF16 | 0.2229 | 87.24% | 18.24 | 76.48 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `Q3_K_XL` | included (Q8_0) | 0.2303 | 87.25% | 18.10 | 76.48 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `Q3_K_M` | BF16 | 0.2343 | 87.58% | 19.24 | 78.57 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `Q3_K_M` | included (IQ4_NL) | 0.2375 | 87.63% | 19.07 | 78.57 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `IQ3_XXS_XXL` | BF16 | 0.2413 | 86.60% | 18.76 | 72.23 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `IQ3_XXS_XXL` | included (Q8_0) | 0.2414 | 86.68% | 19.03 | 72.23 GB |
| `peasantsmith/Hy4.1-Flash-Maya-GGUF` | `Maya-M-IQ3_XXS` | BF16 | 0.2859 | 84.25% | 18.55 | 68.39 GB |
| `AtomicChat/Hy4.1-flash-GGUF` | `GSQ-RCO-Q3_K_M` | BF16 | 0.3081 | 84.19% | 19.77 | 72.21 GB |
| `AtomicChat/Hy4.1-flash-GGUF` | `GSQ-RCO-Q3_K_M` | included (IQ4_NL) | 0.3174 | 83.95% | 20.35 | 72.21 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `Q2_K_XL` | included (Q8_0) | 0.3336 | 82.37% | 19.64 | 59.82 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `Q2_K_XL` | BF16 | 0.3370 | 82.40% | 19.73 | 59.82 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ3_S` | BF16 | 0.3503 | 84.46% | 22.32 | 72.23 GB |
| `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF` | `GSQ-RCO-Q3_K_S` | BF16 | 0.3723 | 81.87% | 21.56 | 68.66 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ3_S` | included (IQ4_NL) | 0.3906 | 83.70% | 23.47 | 72.23 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ3_XXS` | BF16 | 0.4000 | 82.50% | 23.81 | 64.88 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ3_XXS` | included (IQ4_NL) | 0.4071 | 82.55% | 23.69 | 64.88 GB |
| `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF` | `GSQ-RCO-Q2_K_XL` | BF16 | 0.5001 | 75.66% | 23.12 | 58.92 GB |
| `AngelSlim/Hy4.1-flash-GGUF` | `IQ2_AH` | BF16 | 0.5526 | 76.60% | 16.13 | 64.14 GB |
| `AngelSlim/Hy4.1-flash-GGUF` | `IQ2_AH` | included (F8_E4M3) | 0.5563 | 76.59% | 15.99 | 64.14 GB |
| `AngelSlim/Hy4.1-flash-GGUF` | `IQ2_CH` | BF16 | 0.5783 | 75.75% | 16.09 | 55.24 GB |
| `AngelSlim/Hy4.1-flash-GGUF` | `IQ2_CH` | included (F8_E4M3) | 0.5787 | 75.78% | 16.24 | 55.24 GB |

`jesdga/Hy4.1-flash-Basalt` was measured using `Basalt-Ampere 0.11.0-ampere.2`. The rest were measured using `automoe 0.3.4`.

## Speed

Measured on 2x RTX 3080 20 GB + Ryzen 7 9800X3D with `Serveurperso/Hy4.1-flash-Q3_K_XL`.

| Metric | automoe `0.4.0` | llama.cpp `b13527` |
|---|---:|---:|
| Decode @ 4k | 51.5 tok/s | 27.1 tok/s |
| Decode @ 64k | 44.6 tok/s | 20.2 tok/s |
| Prefill 64 (warm) | 0.46 s (269 tok/s) | 2.90 s (27 tok/s) |
| Prefill 512 (warm) | 1.73 s (348 tok/s) | 6.28 s (84 tok/s) |
| Prefill 4k | 2.80 s (1,484 tok/s) | 9.60 s (433 tok/s) |
| Prefill 16k | 11.20 s (1,467 tok/s) | 35.72 s (462 tok/s) |

- **automoe `0.4.0`**: `--gpus 0,1` defaults, F16 KV, no spec decode.
- **llama.cpp `b13527`**: `-ngl 99 --moe-cache-fit --moe-cache-cpu-share 0.95 -fa on -c 131072 -lm dio -ub 8192 -b 8192 -t 8 -tb 8`; all experts in host RAM, resolved to `-cmoe --moe-cache-mib 12758 --moe-cache-cpu-share 0.95 -lm dio -t 8 -tb 8 -ub 8192`; default F16 KV, no spec decode.
