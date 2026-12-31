# Hy4.1-flash

- **Architecture:** `hy_v4_flash` (`tencent/Hy4.1-flash`, 220B total / 12B active MoE)
- **Status:** Supported
- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, F16/Q8_0 KV cache + KV RAM offload, engram PLE, vision (`mmproj`), DFly2.1 speculation (inline or companion `--model`, `--spec dfly` / `dfly,ngram`), n-gram speculation, reasoning (`high` / `no_think`), tool calls, context up to 1M.

## KLD

Measured with `automoe 0.4.0` vs `llama.cpp b13527` against `Serveurperso/Hy4.1-flash-GGUF` BF16.

Corpus: [`chat-hy4-1-flash-128k`](../kld-corpus/chat-hy4-1-flash-128k.md).

| Quant | automoe | llama.cpp | Ratio |
|---|---:|---:|---:|
| `IQ3_XXS_XXL` | 0.0234 | 0.0236 | 0.992x |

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

Measured on [`chat-hy4-1-flash-128k`](../kld-corpus/chat-hy4-1-flash-128k.md) against `Serveurperso/Hy4.1-flash-GGUF` BF16. The category columns are KLD.

- `BF16` engram uses `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF` BF16 PLE.
- All ran on `automoe`, except `jesdga/Hy4.1-flash-Basalt` (`Basalt-Ampere 0.11.0-ampere.2`) and `florian862-art/Hy4.1-flash-STQ-Basalt` (`Basalt-Ampere 0.12.0`).

| Repo | Quant | Engram | KLD | Same top | Code | Science | Agentic | Multilingual | Size without PLE/MTP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `florian862-art/Hy4.1-flash-STQ-Basalt` | `STQ 4.0 bpw` | included (F8_E4M3) | 0.0113 | 96.85% | 0.0074 | 0.0105 | 0.0110 | 0.0162 | 82.68 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `IQ4_XS_XL` | BF16 | 0.0121 | 96.82% | 0.0082 | 0.0104 | 0.0115 | 0.0183 | 86.94 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ4_XS` | BF16 | 0.0126 | 96.75% | 0.0089 | 0.0112 | 0.0123 | 0.0182 | 86.94 GB |
| `peasantsmith/Hy4.1-Flash-Maya-GGUF` | `Maya-L-IQ4_XS` | BF16 | 0.0127 | 96.64% | 0.0088 | 0.0113 | 0.0124 | 0.0182 | 89.51 GB |
| `Me-Daniel/Hy4.1-flash-GGUF` | `86G-IQ4_XS` | BF16 | 0.0139 | 96.49% | 0.0103 | 0.0129 | 0.0139 | 0.0185 | 86.82 GB |
| `florian862-art/Hy4.1-flash-STQ-Basalt` | `STQ 3.5 bpw` | included (F8_E4M3) | 0.0141 | 96.55% | 0.0087 | 0.0136 | 0.0127 | 0.0214 | 73.39 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `Q3_K_M` | BF16 | 0.0157 | 96.33% | 0.0110 | 0.0142 | 0.0150 | 0.0225 | 78.57 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `Q3_K_M` | included (IQ4_NL) | 0.0160 | 96.32% | 0.0112 | 0.0145 | 0.0153 | 0.0230 | 78.57 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ4_XS` | BF16 | 0.0170 | 96.07% | 0.0118 | 0.0149 | 0.0168 | 0.0243 | 87.46 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ4_XS` | included (Q4_0) | 0.0174 | 96.08% | 0.0122 | 0.0153 | 0.0170 | 0.0251 | 87.46 GB |
| `jesdga/Hy4.1-flash-Basalt` | `NVFP4` | included (F8_E4M3) | 0.0179 | 96.07% | 0.0122 | 0.0156 | 0.0174 | 0.0264 | 91.58 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `Q3_K_XL` | BF16 | 0.0192 | 95.83% | 0.0133 | 0.0166 | 0.0178 | 0.0294 | 76.48 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ3_S` | BF16 | 0.0219 | 95.71% | 0.0156 | 0.0195 | 0.0207 | 0.0317 | 72.23 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ3_S` | included (IQ4_NL) | 0.0221 | 95.65% | 0.0159 | 0.0199 | 0.0207 | 0.0319 | 72.23 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `IQ3_XXS_XXL` | included (Q8_0) | 0.0234 | 95.57% | 0.0152 | 0.0201 | 0.0208 | 0.0376 | 72.23 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `IQ3_XXS_XXL` | BF16 | 0.0235 | 95.56% | 0.0153 | 0.0201 | 0.0210 | 0.0375 | 72.23 GB |
| `AngelSlim/Hy4.1-flash-GGUF` | `Q3_K` | BF16 | 0.0304 | 94.86% | 0.0200 | 0.0261 | 0.0282 | 0.0474 | 84.52 GB |
| `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF` | `GSQ-RCO-Q3_K_S` | BF16 | 0.0317 | 94.41% | 0.0208 | 0.0269 | 0.0311 | 0.0482 | 68.66 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ3_XXS` | BF16 | 0.0351 | 94.70% | 0.0237 | 0.0321 | 0.0317 | 0.0528 | 64.88 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ3_XXS` | included (IQ4_NL) | 0.0352 | 94.69% | 0.0239 | 0.0317 | 0.0320 | 0.0533 | 64.88 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `IQ3_XXS_XL` | BF16 | 0.0362 | 94.53% | 0.0239 | 0.0311 | 0.0321 | 0.0575 | 64.88 GB |
| `Me-Daniel/Hy4.1-flash-GGUF` | `72G-IQ3_S` | BF16 | 0.0387 | 94.50% | 0.0234 | 0.0333 | 0.0357 | 0.0626 | 72.23 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ3_M` | BF16 | 0.0406 | 94.23% | 0.0283 | 0.0343 | 0.0394 | 0.0602 | 75.19 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ3_M` | included (Q4_0) | 0.0412 | 94.18% | 0.0286 | 0.0348 | 0.0397 | 0.0615 | 75.19 GB |
| `AtomicChat/Hy4.1-flash-GGUF` | `GSQ-RCO-Q3_K_M` | BF16 | 0.0416 | 94.09% | 0.0265 | 0.0357 | 0.0398 | 0.0644 | 72.21 GB |
| `AtomicChat/Hy4.1-flash-GGUF` | `GSQ-RCO-Q3_K_M` | included (IQ4_NL) | 0.0417 | 94.05% | 0.0267 | 0.0363 | 0.0396 | 0.0644 | 72.21 GB |
| `bartowski/Hy4.1-flash-GGUF` | `Q3_K_L` | BF16 | 0.0418 | 93.95% | 0.0278 | 0.0364 | 0.0404 | 0.0627 | 76.24 GB |
| `bartowski/Hy4.1-flash-GGUF` | `Q3_K_L` | included (Q4_0) | 0.0421 | 93.94% | 0.0282 | 0.0365 | 0.0407 | 0.0631 | 76.24 GB |
| `peasantsmith/Hy4.1-Flash-Maya-GGUF` | `Maya-M-IQ3_XXS` | BF16 | 0.0466 | 93.90% | 0.0313 | 0.0419 | 0.0437 | 0.0695 | 68.39 GB |
| `Serveurperso/Hy4.1-flash-GGUF` | `Q2_K_XL` | BF16 | 0.0475 | 93.56% | 0.0323 | 0.0411 | 0.0417 | 0.0747 | 59.82 GB |
| `Me-Daniel/Hy4.1-flash-GGUF` | `64.5G-IQ3_XXS` | BF16 | 0.0531 | 93.64% | 0.0341 | 0.0452 | 0.0488 | 0.0841 | 64.88 GB |
| `V3sr/Hy4.1-flash-chonk-GGUF` | `IQ3_XS-Q6p` | BF16 | 0.0595 | 92.92% | 0.0398 | 0.0508 | 0.0555 | 0.0920 | 65.68 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ3_XXS` | BF16 | 0.0637 | 92.91% | 0.0429 | 0.0555 | 0.0595 | 0.0967 | 66.61 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ3_XXS` | included (Q4_0) | 0.0640 | 92.92% | 0.0432 | 0.0560 | 0.0599 | 0.0970 | 66.61 GB |
| `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF` | `GSQ-RCO-IQ2_S` | BF16 | 0.0683 | 92.32% | 0.0412 | 0.0572 | 0.0631 | 0.1118 | 54.10 GB |
| `peasantsmith/Hy4.1-Flash-Maya-GGUF` | `Maya-S-IQ2_S` | BF16 | 0.0748 | 92.22% | 0.0508 | 0.0685 | 0.0679 | 0.1122 | 52.97 GB |
| `Xylolabs/Hy4.1-flash-GGUF` | `IQ2_M` | BF16 | 0.0779 | 92.24% | 0.0496 | 0.0707 | 0.0694 | 0.1221 | 56.26 GB |
| `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF` | `GSQ-RCO-Q2_K_XL` | BF16 | 0.0816 | 91.28% | 0.0532 | 0.0705 | 0.0769 | 0.1258 | 58.92 GB |
| `V3sr/Hy4.1-flash-chonk-GGUF` | `IQ2_M-Q6p` | BF16 | 0.0999 | 91.13% | 0.0687 | 0.0849 | 0.0917 | 0.1542 | 57.17 GB |
| `kataguru/Hy4.1-Flash-QuantWise-v4.1-GGUF` | `QuantWise-Medium` | included (IQ4_NL) | 0.1002 | 91.00% | 0.0672 | 0.0853 | 0.0935 | 0.1546 | 58.93 GB |
| `kataguru/Hy4.1-Flash-QuantWise-v4.1-GGUF` | `QuantWise-Medium` | BF16 | 0.1003 | 90.98% | 0.0671 | 0.0857 | 0.0936 | 0.1550 | 58.93 GB |
| `Me-Daniel/Hy4.1-flash-GGUF` | `51G-IQ2_S` | BF16 | 0.1043 | 91.01% | 0.0724 | 0.0953 | 0.0902 | 0.1593 | 51.53 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ2_M` | included (Q4_0) | 0.1131 | 90.60% | 0.0778 | 0.0977 | 0.1019 | 0.1749 | 56.49 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ2_M` | BF16 | 0.1132 | 90.57% | 0.0783 | 0.0969 | 0.1022 | 0.1754 | 56.49 GB |
| `ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF` | `GSQ-RCO-IQ2_XXS` | BF16 | 0.1467 | 88.92% | 0.0908 | 0.1213 | 0.1407 | 0.2340 | 44.40 GB |
| `AngelSlim/Hy4.1-flash-GGUF` | `IQ2_AH` | BF16 | 0.1472 | 89.21% | 0.0961 | 0.1260 | 0.1325 | 0.2343 | 64.14 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ2_S` | BF16 | 0.1572 | 88.92% | 0.1052 | 0.1363 | 0.1421 | 0.2451 | 51.09 GB |
| `bartowski/Hy4.1-flash-GGUF` | `IQ2_S` | included (Q4_0) | 0.1573 | 88.94% | 0.1049 | 0.1363 | 0.1425 | 0.2453 | 51.09 GB |
| `peasantsmith/Hy4.1-Flash-Maya-GGUF` | `Maya-XS-IQ2_XXS` | BF16 | 0.1576 | 88.89% | 0.1047 | 0.1387 | 0.1415 | 0.2456 | 44.78 GB |
| `AngelSlim/Hy4.1-flash-GGUF` | `IQ2_CH` | BF16 | 0.1601 | 88.69% | 0.1053 | 0.1377 | 0.1439 | 0.2535 | 55.24 GB |
| `AtomicChat/Hy4.1-flash-GGUF` | `GSQ-RCO-IQ2_XXS` | BF16 | 0.1668 | 88.34% | 0.1089 | 0.1427 | 0.1484 | 0.2674 | 49.27 GB |
| `AtomicChat/Hy4.1-flash-GGUF` | `GSQ-RCO-IQ1_S` | BF16 | 0.3120 | 83.88% | 0.2101 | 0.2730 | 0.2789 | 0.4860 | 39.32 GB |
