# Hy4.1-flash

Supports Tencent's `tencent/Hy4.1-flash` (`hy_v4_flash` architecture, 220B total / 12B active MoE).

- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, F16/Q8_0 KV cache + KV RAM offload, engram PLE, vision (`mmproj`), DFly2.1 speculation (inline or companion `--model`, `--spec dfly` / `dfly,ngram`), n-gram speculation, reasoning (`high` / `no_think`) and tool calls, context up to 1M.

## KLD vs llama.cpp

Measured at automoe `0.3.0` against unfused `Xylolabs/Hy4.1-flash-Q8_0` + `bartowski/Hy4.1-flash-Q8_0` PLE (pooled `fast` + 64k `long64k`, 80,770 positions, TP=2, vs unfused `llama.cpp`):

| Quant | automoe KLD | llama.cpp KLD | Ratio |
|---|---:|---:|---:|
| `Xylolabs IQ3_S` (+ `Q8_0` PLE) | 0.1163 | 0.1148 | 1.013x |
| `Xylolabs IQ3_S` | 0.1318 | 0.1308 | 1.008x |
| `AngelSlim IQ2_AH` (+ `Q8_0` PLE) | 0.2286 | 0.2301 | 0.993x |

## Speed

Measured at automoe `0.3.3` on 2x RTX 3080 20 GB + Ryzen 7 9800X3D, `Xylolabs/Hy4.1-flash-IQ3_S`, plain decode (no DFly2.1):

| Metric | Median |
|---|---:|
| Decode @ 0 | 53.3 tok/s |
| Decode @ 16k | 49.2 tok/s |
| Prefill 64 (warm) | 0.48 s (260 tok/s) |
| Prefill 512 (warm) | 1.88 s (303 tok/s) |
| Prefill 4k | 2.76 s (1,506 tok/s) |
| Prefill 16k | 9.91 s (1,658 tok/s) |

## Speed vs llama.cpp

Measured at automoe `0.3.1` vs llama.cpp `b13527` (`--moe-cache-fit --moe-cache-cpu-share 0.95 -fa on -c 32768`, tuned with `scripts/moe-cache-tune.py`: `-cmoe --moe-cache-mib 19104 -lm dio -ub 8192 -b 8192`) on 2x RTX 3080 20 GB + Ryzen 7 9800X3D, `Xylolabs/Hy4.1-flash-IQ3_S`, plain decode (no DFly2.1):

| Metric | automoe | llama.cpp |
|---|---:|---:|
| Decode @ 0 | 53.0 tok/s | 33.4 tok/s |
| Decode @ 16k | 49.3 tok/s | 28.5 tok/s |
| Prefill 64 (warm) | 0.49 s (260 tok/s) | 2.29 s (35 tok/s) |
| Prefill 512 (warm) | 1.60 s (358 tok/s) | 4.90 s (108 tok/s) |
| Prefill 4k | 2.75 s (1,508 tok/s) | 8.56 s (486 tok/s) |
| Prefill 16k | 9.90 s (1,660 tok/s) | 28.03 s (586 tok/s) |
