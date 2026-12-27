# Hy4.1-flash

Supports Tencent's `tencent/Hy4.1-flash` (`hy_v4_flash` architecture, 220B total / 12B active MoE).

- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, F16/Q8_0 KV cache + KV RAM offload, engram PLE, vision (`mmproj`), DFly2.1 speculation (inline or companion `--model`, `--spec dfly` / `dfly,ngram`), n-gram speculation, reasoning (`high` / `no_think`) and tool calls, context up to 1M.

## KLD vs llama.cpp

Measured at automoe `0.3.3` against `Serveurperso/Hy4.1-flash-GGUF` BF16 vs `llama.cpp` at `055a5ff6d`:

| Quant | automoe KLD | llama.cpp KLD | Ratio |
|---|---:|---:|---:|
| `Serveurperso Q3_K_XL` | 0.0323 | 0.0317 | 1.019x |

## Speed

Measured at automoe `0.3.4` vs llama.cpp `055a5ff6d` (`--moe-cache-fit --moe-cache-cpu-share 0.95 -fa on -c 32768 -lm dio -ub 8192 -b 8192`, resolved to `-cmoe --moe-cache-mib 21310 -t 8 -tb 8`) on 2x RTX 3080 20 GB + Ryzen 7 9800X3D, `Serveurperso/Hy4.1-flash-Q3_K_XL`, plain decode (no DFly2.1):

| Metric | automoe | llama.cpp |
|---|---:|---:|
| Decode @ 0 | 54.3 tok/s | 32.2 tok/s |
| Decode @ 16k | 48.9 tok/s | 28.3 tok/s |
| Prefill 64 (warm) | 0.56 s (221 tok/s) | 2.52 s (31 tok/s) |
| Prefill 512 (warm) | 1.69 s (355 tok/s) | 5.70 s (93 tok/s) |
| Prefill 4k | 2.82 s (1,470 tok/s) | 9.25 s (449 tok/s) |
| Prefill 16k | 11.94 s (1,377 tok/s) | 31.30 s (525 tok/s) |
