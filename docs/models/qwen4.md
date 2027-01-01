# Qwen4-35B-A3B

- **Architecture:** `qwen4exp`
- **Status:** Supported
- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, F16/Q8_0 KV cache + KV RAM offload, external engram PLE, vision (`mmproj`), MTP, DFlash2, n-gram speculation.

## KLD

Measured with `automoe 0.5.0` vs `llama.cpp b13527` against `Qwen4-35B-A3B` BF16.

Corpora: [`fast-v4`](../kld-corpus/fast-v4.md) + [`long-v4`](../kld-corpus/long-v4.md) (pooled).

| Quant | automoe | llama.cpp | Ratio | Basalt-Ampere |
|---|---:|---:|---:|---:|
| `UD-Q6_K_XL` | 0.0209 | 0.0211 | 0.993x | - |
| `UD-Q4_K_XL` | 0.0289 | 0.0288 | 1.003x | - |
| `Basalt NVFP4` | 0.0448 | 0.0450 | 0.995x | 0.0468 |

- Unsloth quants use `engram-Q8_0`.
- `Basalt NVFP4` is `jesdga/Qwen4-35B-A3B-Basalt` converted to GGUF with its embedded engram; `Basalt-Ampere 0.11.0-ampere.2` runs the original `.basalt` pack.

## Speed

Measured on 2x RTX 3080 20 GB + Ryzen 7 9800X3D with `Unsloth UD-Q4_K_XL` + `engram-Q8_0` (F16 KV, no speculation).

| Metric | automoe `0.5.0` | llama.cpp `b13527` | Strata `0.2.44` (`0.1.96`) | Basalt-Ampere `0.11.0-ampere.2` |
|---|---:|---:|---:|---:|
| Decode @ 4k | 165.7 tok/s | 117.7 tok/s | 138.6 tok/s | 141.8 tok/s |
| Decode @ 64k | 156.7 tok/s | 111.1 tok/s | 139.1 tok/s | 131.1 tok/s |
| Prefill 64 (warm) | 0.07 s (2,144 tok/s) | 0.11 s (765 tok/s) | 0.11 s (768 tok/s) | 0.15 s (577 tok/s) |
| Prefill 512 (warm) | 0.14 s (3,985 tok/s) | 0.21 s (2,547 tok/s) | 0.25 s (2,162 tok/s) | 0.25 s (2,168 tok/s) |
| Prefill 4k | 0.71 s (5,840 tok/s) | 0.87 s (4,776 tok/s) | 1.06 s (3,943 tok/s) | 0.80 s (5,195 tok/s) |
| Prefill 16k | 2.65 s (6,214 tok/s) | 3.34 s (4,925 tok/s) | 2.82 s (5,833 tok/s) | 2.80 s (5,871 tok/s) |

- **automoe:** `--gpus 0,1` defaults.
- **llama.cpp:** `-ngl 99 -fa on -c 131072 -b 8192 -ub 8192 -t 8 -tb 8 --ple engram-Q8_0`.
- **Strata:** split GGUF + `engram-Q8_0`, 2-GPU layer split, 5120 expert slots/GPU, `--kv fp16 --max-context 131072`, exact kernels (`STRATA_RTX30_Q4_EXACT=1`, `STRATA_KQP_CUDA_EXACT=1`, `STRATA_Q4_OPT=0`).
- **Basalt-Ampere:** `.basalt` pack from `UD-Q4_K_XL` + Q8_0 PLE, `--gpu 0,1 --gpu-mode split --kv fp16 --ple-io ram --max-context 131072 --spec 0`.

## Quant comparison

Unsloth GGUF quants with BF16 engram against `Qwen4-35B-A3B` BF16 (measured on the earlier text corpus).

| Quant | automoe | llama.cpp | Ratio |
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
