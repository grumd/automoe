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

Measured at automoe `0.2.0` (`93a3b83`) on 2x RTX 3080 20 GB, `UD-Q8_K_XL`, plain decode (no MTP):

| Metric | Median |
|---|---:|
| Decode @ 0 | 101.2 tok/s |
| Decode @ 16k | 99.1 tok/s |
| Prefill 4k | 2,083 tok/s |
| Prefill 16k | 3,151 tok/s |
| Agent turns (10 turns, ~9.4k final depth) | 100.4 tok/s (0.53 s mean TTFT) |
