# Hy4.1-flash

- **Architecture:** `hy_v4_flash` (`tencent/Hy4.1-flash`, 220B total / 12B active MoE)
- **Status:** Supported
- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, F16/Q8_0 KV cache + KV RAM offload, engram PLE, vision (`mmproj`), DFly2.1 speculation (inline or companion `--model`, `--spec dfly` / `dfly,ngram`), n-gram speculation, reasoning (`high` / `no_think`), tool calls, context up to 1M.

## KLD

Measured with `automoe 0.4.0` vs `llama.cpp b13527` against `Serveurperso/Hy4.1-flash-GGUF` BF16.

Corpora: [`fast-v4`](../kld-corpus/fast-v4.md) + [`long-v4`](../kld-corpus/long-v4.md) (pooled).

| Quant | automoe | llama.cpp | Ratio |
|---|---:|---:|---:|
| `IQ3_XXS_XXL` | 0.5254 | 0.5286 | 0.994x |

- Uses the GGUF's embedded `Q8_0` engram.

## Speed

Measured on 2x RTX 3080 20 GB + Ryzen 7 9800X3D with `Serveurperso/Hy4.1-flash-Q3_K_XL` (F16 KV, no speculation).

| Metric | automoe `0.4.0` | llama.cpp `b13527` |
|---|---:|---:|
| Decode @ 4k | 51.5 tok/s | 27.1 tok/s |
| Decode @ 64k | 44.6 tok/s | 20.2 tok/s |
| Prefill 64 (warm) | 0.46 s (269 tok/s) | 2.90 s (27 tok/s) |
| Prefill 512 (warm) | 1.73 s (348 tok/s) | 6.28 s (84 tok/s) |
| Prefill 4k | 2.80 s (1,484 tok/s) | 9.60 s (433 tok/s) |
| Prefill 16k | 11.20 s (1,467 tok/s) | 35.72 s (462 tok/s) |

- **automoe:** `--gpus 0,1` defaults.
- **llama.cpp:** `-ngl 99 --moe-cache-fit --moe-cache-cpu-share 0.95 -fa on -c 131072 -lm dio -ub 8192 -b 8192 -t 8 -tb 8` (resolved to `-cmoe --moe-cache-mib 12758`).

## Quant comparison

Measured on [`fast-v4`](../kld-corpus/fast-v4.md) against `Serveurperso/Hy4.1-flash-GGUF` BF16. `BF16` engram uses `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF` BF16 PLE; `jesdga/Hy4.1-flash-Basalt` ran on `Basalt-Ampere 0.11.0-ampere.2`, all others on `automoe`.

| Repo | Quant | Engram | KLD | Same top | PPL | Size without PLE/MTP |
|---|---|---|---:|---:|---:|---:|
| `peasantsmith/Hy4.1-Flash-Maya-GGUF` | `Maya-L-IQ4_XS` | BF16 | 0.1699 | 89.28% | 18.09 | 89.51 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `IQ4_XS_XL` | BF16 | 0.1757 | 89.37% | 18.51 | 86.94 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ4_XS` | BF16 | 0.1768 | 89.19% | 18.67 | 86.94 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `IQ4_XS_XL` | included (Q8_0) | 0.1775 | 89.37% | 18.31 | 86.94 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ4_XS` | BF16 | 0.2030 | 88.42% | 17.88 | 87.46 GB |
| `jesdga/Hy4.1-flash-Basalt` | `NVFP4` | included (F8_E4M3) | 0.2070 | 87.96% | 18.41 | **92.62 GB** |
| `bartowski/Hy4.1-flash-GGUF` | `IQ4_XS` | included (Q4_0) | 0.2152 | 88.14% | 18.08 | 87.46 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `Q3_K_XL` | BF16 | 0.2229 | 87.24% | 18.24 | 76.48 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `Q3_K_XL` | included (Q8_0) | 0.2303 | 87.25% | 18.10 | 76.48 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `Q3_K_M` | BF16 | 0.2343 | 87.58% | 19.24 | 78.57 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `Q3_K_M` | included (IQ4_NL) | 0.2375 | 87.63% | 19.07 | 78.57 GB |
| `AngelSlim/Hy4.1-flash-GGUF` | `Q3_K` | BF16 | 0.2406 | 86.13% | 18.94 | 84.52 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `IQ3_XXS_XXL` | BF16 | 0.2413 | 86.60% | 18.76 | 72.23 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `IQ3_XXS_XXL` | included (Q8_0) | 0.2414 | 86.68% | 19.03 | 72.23 GB |
| `Me-Daniel/Hy4.1-flash-GGUF` | `86G-IQ4_XS` | BF16 | 0.2598 | 87.10% | 20.11 | 86.82 GB |
| `Me-Daniel/Hy4.1-flash-GGUF` | `72G-IQ3_S` | BF16 | 0.2731 | 85.05% | 18.88 | 72.23 GB |
| `peasantsmith/Hy4.1-Flash-Maya-GGUF` | `Maya-M-IQ3_XXS` | BF16 | 0.2859 | 84.25% | 18.55 | 68.39 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `IQ3_XXS_XL` | included (Q8_0) | 0.2888 | 84.50% | 19.10 | 64.88 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `IQ3_XXS_XL` | BF16 | 0.2903 | 84.54% | 19.10 | 64.88 GB |
| `bartowski/Hy4.1-flash-GGUF` | `Q3_K_L` | BF16 | 0.2923 | 84.87% | 17.68 | 76.24 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ3_M` | BF16 | 0.2958 | 84.54% | 19.42 | 75.19 GB |
| `bartowski/Hy4.1-flash-GGUF` | `Q3_K_L` | included (Q4_0) | 0.2997 | 84.89% | 17.89 | 76.24 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ3_M` | included (Q4_0) | 0.3045 | 84.34% | 19.49 | 75.19 GB |
| `AtomicChat/Hy4.1-flash-GGUF` | `GSQ-RCO-Q3_K_M` | BF16 | 0.3081 | 84.19% | 19.77 | 72.21 GB |
| `AtomicChat/Hy4.1-flash-GGUF` | `GSQ-RCO-Q3_K_M` | included (IQ4_NL) | 0.3174 | 83.95% | 20.35 | 72.21 GB |
| `Me-Daniel/Hy4.1-flash-GGUF` | `64.5G-IQ3_XXS` | BF16 | 0.3317 | 82.93% | 20.39 | 64.88 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `Q2_K_XL` | included (Q8_0) | 0.3336 | 82.37% | 19.64 | 59.82 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `Q2_K_XL` | BF16 | 0.3370 | 82.40% | 19.73 | 59.82 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ3_XXS` | BF16 | 0.3460 | 82.45% | 19.31 | 66.61 GB |
| `V3sr/Hy4.1-flash-chonk-GGUF` | `IQ3_XS-Q6p` | BF16 | 0.3475 | 82.41% | 17.49 | 65.68 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ3_S` | BF16 | 0.3503 | 84.46% | 22.32 | 72.23 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ3_XXS` | included (Q4_0) | 0.3537 | 82.29% | 19.36 | 66.61 GB |
| `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF` | `GSQ-RCO-Q3_K_S` | BF16 | 0.3723 | 81.87% | 21.56 | 68.66 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ3_S` | included (IQ4_NL) | 0.3906 | 83.70% | 23.47 | 72.23 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ3_XXS` | BF16 | 0.4000 | 82.50% | 23.81 | 64.88 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ3_XXS` | included (IQ4_NL) | 0.4071 | 82.55% | 23.69 | 64.88 GB |
| `kataguru/Hy4.1-Flash-QuantWise-v4.1-GGUF` | `QuantWise-Medium` | BF16 | 0.4570 | 79.22% | 18.20 | 58.93 GB |
| `kataguru/Hy4.1-Flash-QuantWise-v4.1-GGUF` | `QuantWise-Medium` | included (IQ4_NL) | 0.4632 | 79.12% | 18.34 | 58.93 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ2_M` | BF16 | 0.4741 | 79.27% | 16.81 | 56.49 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ2_M` | included (Q4_0) | 0.4815 | 79.30% | 16.44 | 56.49 GB |
| `V3sr/Hy4.1-flash-chonk-GGUF` | `IQ2_M-Q6p` | BF16 | 0.4950 | 78.84% | 14.92 | 57.17 GB |
| `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF` | `GSQ-RCO-Q2_K_XL` | BF16 | 0.5001 | 75.66% | 23.12 | 58.92 GB |
| `peasantsmith/Hy4.1-Flash-Maya-GGUF` | `Maya-S-IQ2_S` | BF16 | 0.5023 | 80.12% | 15.60 | 52.97 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ2_M` | BF16 | 0.5247 | 78.98% | 23.82 | 56.26 GB |
| `AngelSlim/Hy4.1-flash-GGUF` | `IQ2_AH` | BF16 | 0.5526 | 76.60% | 16.13 | 64.14 GB |
| `AngelSlim/Hy4.1-flash-GGUF` | `IQ2_AH` | included (F8_E4M3) | 0.5563 | 76.59% | 15.99 | 64.14 GB |
| `AngelSlim/Hy4.1-flash-GGUF` | `IQ2_CH` | BF16 | 0.5783 | 75.75% | 16.09 | 55.24 GB |
| `AngelSlim/Hy4.1-flash-GGUF` | `IQ2_CH` | included (F8_E4M3) | 0.5787 | 75.78% | 16.24 | 55.24 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ2_S` | BF16 | 0.5829 | 76.87% | 15.72 | 51.09 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ2_S` | included (Q4_0) | 0.5839 | 76.92% | 15.81 | 51.09 GB |
| `Me-Daniel/Hy4.1-flash-GGUF` | `51G-IQ2_S` | BF16 | 0.6027 | 76.35% | 26.00 | 51.53 GB |
| `peasantsmith/Hy4.1-Flash-Maya-GGUF` | `Maya-XS-IQ2_XXS` | BF16 | 0.6176 | 76.03% | 15.73 | 44.78 GB |
| `AtomicChat/Hy4.1-flash-GGUF` | `GSQ-RCO-IQ2_XXS` | BF16 | 0.6575 | 74.38% | 22.77 | 49.27 GB |
| `AtomicChat/Hy4.1-flash-GGUF` | `GSQ-RCO-IQ1_S` | BF16 | 0.8695 | 70.21% | 19.07 | 39.32 GB |
