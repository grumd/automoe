# NemoChonk Nano 95B-A7B

Supports Mistral's `NemoChonk-Nano-95B-A7B-Preview` (`nemochonk` architecture; Flash 422B-A24B is not supported).

- **Features:** 1–2 GPUs (TP), VRAM or CPU/RAM split auto-tuning, F16/Q8_0 KV cache + KV RAM offload, vision (`mmproj`), MTP speculation (inline or companion `--model`, depth 1–3), n-gram speculation, context up to 1M.
- **Limitations:** No DFlash2 (`mtp` / `ngram` only). No `response_format` JSON schema enforcement.

## KLD vs llama.cpp

Measured at automoe `0.2.0` (`93a3b83`) vs llama.cpp `b13527`, against the original `mistralai/NemoChonk-Nano-95B-A7B-Preview` MXFP8/MXFP4 safetensors checkpoint (Mistral's vLLM fork), using the same Unsloth GGUFs in both engines.

| Quant | automoe KLD | llama.cpp KLD | Ratio |
|---|---:|---:|---:|
| `UD-Q8_K_XL` | 0.0089 | 0.0087 | 1.013x |
| `UD-IQ3_XXS` | 0.1349 | 0.1357 | 0.994x |

## Speed

Measured at automoe `0.3.3` on 2x RTX 3080 20 GB + Ryzen 7 9800X3D, `UD-Q8_K_XL`, plain decode (no MTP):

| Metric | Median |
|---|---:|
| Decode @ 0 | 99.8 tok/s |
| Decode @ 16k | 96.3 tok/s |
| Prefill 64 (warm) | 0.15 s (791 tok/s) |
| Prefill 512 (warm) | 0.46 s (1,299 tok/s) |
| Prefill 4k | 1.95 s (2,121 tok/s) |
| Prefill 16k | 5.21 s (3,152 tok/s) |
