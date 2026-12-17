# Qwen4-35B-A3B

**Measurement point:** automoe **0.1.0** (2026-12-17).

## Support status

- **Architecture:** `qwen4exp`.
- **Status:** supported; production/default target, listed in `README.md`.
- **Supported:** 1–2 GPUs (TP), external engram PLE, MTP, DFlash2, n-gram speculation, vision mmproj, F16/Q8_0 KV, KV RAM tier.
- **Limitations:** none for the current target.

## Verification

- Full `ctest --preset release`: 37/37 passed.
- `boundary_lint`: 501 assertions passed.
- Golden vs `G4m`: 15/15 configs identical (outputs, logits, spec stats, startup lines).
- KLD gate: at most 1.02x llama.cpp per part; full multi-quant table in `README.md`.

## KLD

- Smoke subset, 511 wiki positions vs the BF16 top-2048 reference: mean `0.028693`, median `0.005629`, same top `94.52%`, PPL `4.3497`. Identical to the main build `84e755b`.

## Benchmarks

- Quick A/B vs main build `84e755b`, medians of 3 runs, `UD-Q4_K_XL`:

| Config | Metric | 0.1.0 | main `84e755b` | Ratio |
|---|---|---:|---:|---:|
| base | decode 0 | 128.4 tok/s | 129.0 tok/s | 0.995x |
| base | decode 16k | 125.5 tok/s | 123.0 tok/s | 1.020x |
| base | prefill 4k | 4351 tok/s | 4457 tok/s | 0.976x |
| base | prefill 16k | 4774 tok/s | 4763 tok/s | 1.002x |
| TP=2 | decode 0 | 181.2 tok/s | 181.0 tok/s | 1.001x |
| TP=2 | decode 16k | 168.3 tok/s | 169.2 tok/s | 0.995x |
| TP=2 | prefill 4k | 5951 tok/s | 6019 tok/s | 0.989x |
| TP=2 | prefill 16k | 6410 tok/s | 6441 tok/s | 0.995x |

Base prefill 4k had 22–24% within-run spread on both builds; all medians are within 1-GPU A/B noise (TP=2 within ~1%).
