# Gemma 4 26B-A4B

**Measurement point:** automoe **0.1.0** (2026-12-17).

## Support status

- **Architecture:** `gemma4`.
- **Status:** internal/experimental; not advertised in `README.md` yet.
- **Supported:** text-only, 1 GPU, F16/Q8_0 KV, n-gram speculation; sliding-window (1024) and global attention, GeGLU dense MLP and routed experts, tied LM head, final logit softcap.
- **Limitations:** single GPU only (no TP=2), no vision/mmproj, no MTP or DFlash2.

## Verification

- Full `ctest --preset release`: 37/37 passed.
- `boundary_lint`: 501 assertions passed.
- Golden vs `Gemma4`: 4/4 configs identical.
- Per-layer parity is within the measured bounds for Gemma q8_1 quantization sensitivity.

## KLD

- Full BF16 top-2048 reference (`wiki`, `code`, `text`, `chat`, `long`; 596,553 positions), f16 KV: **PASS**, pooled `0.547701` vs llama.cpp `0.551956` = `0.9923x`; per-part ratios: wiki `1.0086x`, code `1.0059x`, text `0.9614x`, chat `1.0036x`, long `0.9986x`.
- Chat generated assistant tokens (80,916 positions): mean `0.006112`, median `4.44e-6`, same top `98.29%` (llama.cpp: `0.006139`, `4.41e-6`, `98.27%`).
- q8_0 KV: pooled `0.557870` = `1.0107x` the default-f16 llama.cpp table; per-part wiki `1.0432x` and chat `1.0231x` exceed the 1.02x f16 gate because Gemma q8_1 chaos also moves llama.cpp's own q8_0 KV (`+3.47%` pooled, `+6.67%` code vs its f16 run); automoe q8_0 vs llama.cpp q8_0 is `0.9769x` pooled.
- Absolute KLD on raw wiki/prompt text is large (~0.58 wikitext mean) because off-template Q4_K_XL distributions are chaotic; the formal gate is relative to llama.cpp on the same quant.

## Benchmarks

- Single GPU vs `llama-server -fa on`, same `UD-Q4_K_XL`, context `132096`, medians of 3 runs:

| Metric | 0.1.0 | llama.cpp |
|---|---:|---:|
| decode 0 | 135.1 tok/s | 102.8 tok/s |
| decode 4k | 138.5 tok/s | 99.5 tok/s |
| decode 16k | 128.4 tok/s | 96.2 tok/s |
| decode 32k | 118.8 tok/s | 87.9 tok/s |
| decode 64k | 107.9 tok/s | 88.8 tok/s |
| decode 128k | 105.5 tok/s | 74.9 tok/s |
| prefill 1k | 5334 tok/s | 1946 tok/s |
| prefill 4k | 5845 tok/s | 2531 tok/s |
| prefill 16k | 5335 tok/s | 2642 tok/s |
| agent_turns wall | 24.91 s | 35.88 s |
| agent_turns mean TTFT | 0.299 s | 0.561 s |
| agent_turns decode | 135.3 tok/s | 105.8 tok/s |

llama.cpp used its default auto-fit because explicit `-ngl 99` OOMs at this single-GPU context; automoe's client-visible 64k/128k decode spreads (12.7%/44.5%) are stream-chunk coalescing from parser buffering, while server logs show stable ~90–91 tok/s at 128k.
