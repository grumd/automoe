# Qwen4-35B-A3B

Supports `Qwen4-35B-A3B` (`qwen4exp` architecture).

- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, external engram PLE, vision (`mmproj`), MTP, DFlash2, n-gram speculation, F16/Q8_0 KV cache + KV RAM offload.

## KLD vs llama.cpp

### Release check (automoe `0.2.0`, `93a3b83` vs llama.cpp `b13527`)

KL divergence against `Qwen4-35B-A3B` BF16 (with `engram-Q8_0`), using the same Unsloth GGUFs in both engines.

| Quant | automoe KLD | llama.cpp KLD | Ratio |
|---|---:|---:|---:|
| `UD-Q6_K_XL` | 0.1026 | 0.1021 | 1.005x |
| `UD-Q4_K_XL` | 0.1461 | 0.1459 | 1.002x |

**This uses an updated text corpus for KLD, so NOT comparable to the table below.**

### All quants (automoe `0.1.0`, `67b5494`)

KL divergence against `Qwen4-35B-A3B` BF16, using the same Unsloth GGUFs and BF16 engram table in both engines.

| Quant | automoe KLD | llama.cpp KLD | Ratio |
|---|---:|---:|---:|
| `UD-Q8_K_XL` | 0.0379 | 0.0380 | 0.996x |
| `Q8_0` | 0.0536 | 0.0540 | 0.994x |
| `UD-Q6_K_XL` | 0.0583 | 0.0581 | 1.004x |
| `UD-Q6_K` | 0.0603 | 0.0605 | 0.998x |
| `UD-Q5_K_XL` | 0.0685 | 0.0683 | 1.004x |
| `UD-Q5_K_M` | 0.0722 | 0.0723 | 0.999x |
| `UD-Q5_K_S` | 0.0765 | 0.0759 | 1.008x |
| `UD-Q4_K_XL` | 0.0815 | 0.0814 | 1.002x |
| `UD-Q4_K_M` | 0.1046 | 0.1046 | 0.999x |
| `UD-IQ4_NL` | 0.1212 | 0.1215 | 0.997x |
| `UD-Q3_K_XL` | 0.1352 | 0.1358 | 0.995x |
| `UD-IQ4_XS` | 0.1394 | 0.1395 | 1.000x |
| `UD-IQ3_S` | 0.1548 | 0.1548 | 1.000x |
| `UD-IQ3_XXS` | 0.1760 | 0.1756 | 1.002x |
| `UD-Q2_K_XL` | 0.2284 | 0.2281 | 1.002x |
| `UD-IQ2_M` | 0.2515 | 0.2512 | 1.001x |
| `UD-IQ2_S` | 0.2987 | 0.2986 | 1.000x |
| `UD-IQ2_XS` | 0.3454 | 0.3453 | 1.000x |
| `UD-IQ2_XXS` | 0.3960 | 0.3962 | 0.999x |
| `UD-IQ1_M` | 0.4584 | 0.4584 | 1.000x |
| `UD-IQ1_S` | 0.5356 | 0.5355 | 1.000x |

## Speed

Measured at automoe `0.3.1` on 2x RTX 3080 20 GB + Ryzen 7 9800X3D, `UD-Q4_K_XL` + `engram-Q8_0`, plain decode (no MTP/DFlash2):

| Metric | Median |
|---|---:|
| Decode @ 0 | 178.7 tok/s |
| Decode @ 16k | 166.3 tok/s |
| Prefill 64 (warm) | 0.06 s (1,824 tok/s) |
| Prefill 512 (warm) | 0.14 s (4,108 tok/s) |
| Prefill 4k | 0.66 s (6,268 tok/s) |
| Prefill 16k | 2.56 s (6,419 tok/s) |

### Concurrent MTP (`0.3.3`)

Measured at automoe `0.3.3` on 2x RTX 3080 20 GB + Ryzen 7 9800X3D, `UD-Q4_K_XL` + `engram-BF16`, `--spec mtp --spec-mtp-n-max 3` (with `--max-seqs 4` default; aggregate tok/s over the overlapping decode window):

| Workload | N=1 | N=2 aggregate |
|---|---:|---:|
| Code / repo prompt (~2k prompt, 2 GPUs, VRAM-resident) | 276.5 tok/s | **339.5 tok/s** |
| Long context (~16k prompt, 2 GPUs, VRAM-resident) | 251.8 tok/s | **308.0 tok/s** |
| Short prose (1 GPU + CPU expert split, 75% residency) | 131.4 tok/s | **229.7 tok/s** |

## Speed vs Strata & Basalt-Ampere

Measured at automoe `0.1.0` (`67b5494`) on 2x RTX 3080 20 GB; `Qwen4-35B-A3B UD-Q6_K_XL + engram-Q8_0`, 512k context. Strata v0.2.30 (engine 0.1.79). Basalt-Ampere v0.7.2-ampere.1 runs a `.basalt` pack converted from the same `UD-Q6_K_XL`.

### Decode

Plain (no MTP), 1024 generated tokens per run, temperature 0, median of 3 timed runs after warm-up. Config 1 is 1 GPU + CPU split with f16 KV (automoe ~14.4 GiB expert cache, Strata ~13.8 GiB); config 2 keeps all experts in VRAM across 2 GPUs with q8_0 / int8 KV.

| Depth | 1 GPU automoe | 1 GPU Strata | 1 GPU Basalt | 2 GPUs automoe | 2 GPUs Strata | 2 GPUs Basalt |
|---:|---:|---:|---:|---:|---:|---:|
| <1k | 123.9 | 136.6 | 121.6 | 173.6 | 152.4 | 124.7 |
| 4k | 120.1 | 132.3 | 118.5 | 162.5 | 146.3 | 122.7 |
| 16k | 118.8 | 130.1 | 116.6 | 161.9 | 144.6 | 121.2 |
| 32k | 117.7 | 128.7 | 115.4 | 161.0 | 142.2 | 119.2 |
| 64k | 114.8 | 122.4 | 111.2 | 155.0 | 135.0 | 116.3 |
| 128k | 111.8 | 114.7 | 107.5 | 151.5 | 126.3 | 110.5 |
| 256k | 106.4 | 103.3 | 103.3 | 145.7 | 113.9 | 101.2 |

### Prefill

**1 GPU + CPU split (f16 KV)**

| Prompt tokens | automoe | Strata | Basalt |
|---:|---:|---:|---:|
| 512 | 0.44 s (1,325 tok/s) | 0.60 s (957 tok/s) | 0.49 s (1,180 tok/s) |
| 4k | 1.21 s (3,434 tok/s) | 1.73 s (2,404 tok/s) | 1.03 s (4,058 tok/s) |
| 32k | 6.96 s (4,719 tok/s) | 15.51 s (2,116 tok/s) | 5.81 s (5,651 tok/s) |

**2 GPUs, all experts in VRAM (q8_0 / int8 KV)**

| Prompt tokens | automoe | Strata | Basalt |
|---:|---:|---:|---:|
| 512 | 0.15 s (3,958 tok/s) | 0.21 s (2,680 tok/s) | 0.26 s (2,234 tok/s) |
| 4k | 0.70 s (5,908 tok/s) | 0.87 s (4,761 tok/s) | 0.82 s (5,046 tok/s) |
| 32k | 5.19 s (6,324 tok/s) | 3.96 s (8,289 tok/s) | 6.20 s (5,296 tok/s) |
