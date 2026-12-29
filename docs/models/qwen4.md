# Qwen4-35B-A3B

Supports `Qwen4-35B-A3B` (`qwen4exp` architecture).

- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, external engram PLE, vision (`mmproj`), MTP, DFlash2, n-gram speculation, F16/Q8_0 KV cache + KV RAM offload.

## KLD vs llama.cpp

### Release check (automoe `0.4.0` vs llama.cpp `b13527`)

KL divergence against `Qwen4-35B-A3B` BF16, using the same GGUFs in both engines. Corpora: [`fast-v4`](../kld-corpus/fast-v4.md) and [`long-v4`](../kld-corpus/long-v4.md).

| Quant | Corpus | automoe KLD | llama.cpp KLD | Ratio | Basalt-Ampere KLD |
|---|---|---:|---:|---:|---:|
| `UD-Q6_K_XL` | `fast-v4` | 0.0192 | 0.0193 | 0.991x | - |
| `UD-Q6_K_XL` | `long-v4` | 0.0213 | 0.0215 | 0.993x | - |
| `UD-Q4_K_XL` | `fast-v4` | 0.0269 | 0.0266 | 1.011x | - |
| `UD-Q4_K_XL` | `long-v4` | 0.0294 | 0.0293 | 1.002x | - |
| `Basalt NVFP4` | `fast-v4` | 0.0450 | 0.0458 | 0.981x | 0.0474 |
| `Basalt NVFP4` | `long-v4` | 0.0448 | 0.0448 | 0.999x | 0.0467 |

The Unsloth quants use `engram-Q8_0`. `Basalt NVFP4` is `jesdga/Qwen4-35B-A3B-Basalt` converted to GGUF, with its embedded engram; Basalt-Ampere `0.11.0-ampere.2` runs the original `.basalt` pack. Ratio is automoe / llama.cpp.

### All quants, older corpus (automoe `0.1.0`, `67b5494`)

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

Measured on 2x RTX 3080 20 GB + Ryzen 7 9800X3D with `Unsloth UD-Q4_K_XL` + `engram-Q8_0`.

| Metric | automoe `0.4.0` | llama.cpp `b13527` | Strata `0.2.44` (engine `0.1.96`) | Basalt-Ampere `0.11.0-ampere.2` |
|---|---:|---:|---:|---:|
| Decode @ 4k | 168.0 tok/s | 117.7 tok/s | 138.6 tok/s | 141.8 tok/s |
| Decode @ 64k | 158.5 tok/s | 111.1 tok/s | 139.1 tok/s | 131.1 tok/s |
| Prefill 64 (warm) | 0.06 s (1,804 tok/s) | 0.11 s (765 tok/s) | 0.11 s (768 tok/s) | 0.15 s (577 tok/s) |
| Prefill 512 (warm) | 0.14 s (4,050 tok/s) | 0.21 s (2,547 tok/s) | 0.25 s (2,162 tok/s) | 0.25 s (2,168 tok/s) |
| Prefill 4k | 0.69 s (6,062 tok/s) | 0.87 s (4,776 tok/s) | 1.06 s (3,943 tok/s) | 0.80 s (5,195 tok/s) |
| Prefill 16k | 2.57 s (6,405 tok/s) | 3.34 s (4,925 tok/s) | 2.82 s (5,833 tok/s) | 2.80 s (5,871 tok/s) |

- **automoe `0.4.0`**: `--gpus 0,1` defaults, F16 KV, no speculation.
- **llama.cpp `b13527`**: `-ngl 99 -fa on -c 131072 -b 8192 -ub 8192 -t 8 -tb 8` + `--ple engram-Q8_0`; all layers on the GPUs, default F16 KV, no speculation.
- **Strata `0.2.44` (`0.1.96`)**: GGUF build from the same shard 1 + `engram-Q8_0` (`qwen4_split_gguf.py`, `iq_pack.py --compat-bf16`); 2-GPU layer split, all experts resident (5120 slots per GPU), `--kv fp16 --max-context 131072`, drafting off, exact kernels (`STRATA_RTX30_Q4_EXACT=1`, `STRATA_KQP_CUDA_EXACT=1`), `STRATA_Q4_OPT=0`, CPU prefill share off.
- **Basalt-Ampere `0.11.0-ampere.2`**: `.basalt` pack converted from the same `UD-Q4_K_XL` trunk + Q8_0 PLE (`convert.py --gguf ... --compat-bf16 --no-vision`; experts and quantized projections kept as stored); `--gpu 0,1 --gpu-mode split --kv fp16 --ple-io ram --max-context 131072 --spec 0`.
