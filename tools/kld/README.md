# KLD quality gates (daily part + `long-v4`)

Teacher-forced KL divergence against an unfused top-2048 reference recorded with llama.cpp (`kld.cpp`). Every candidate is recorded as a compact top-K `.bin` extraction (`automoe-kld 1`) and scored offline by `kld compare`.

## Corpus & tiers

- **[`fast-v4`](../../docs/kld-corpus/fast-v4.md) (~65.5k positions, 16 sequences):** the daily tier, `kld.py fast`, for every family except Hy4.1-flash.
- **[`chat-hy4-1-flash-128k`](../../docs/kld-corpus/chat-hy4-1-flash-128k.md) (131,048 positions, 55 sequences):** the daily tier for Hy4.1-flash: its own chat replies, only reply tokens scored. `fast-v4` can still be named explicitly.
- **[`long-v4`](../../docs/kld-corpus/long-v4.md) (262,143 positions, one sequence):** long-context attention, tiered-KV paging, and recurrent state depth up to 256k.
- **`release`:** the daily part and `long-v4`. Pooled KLD gates against llama.cpp (`<= max(1.02 * ref, ref + 0.0005)`), while each part ratchets against `automoe`'s recorded baseline (mean, p99, same-top, PPL). For Hy4.1-flash, `long-v4` gates separately instead of being pooled.
- **`vision` (Qwen4 only, K=2048):** 12 image prompts from `vision_prompts.json`. NemoChonk vision is covered by `nemochonk_vision_parity` and `nemochonk_server_e2e`.

## Usage

```bash
# Daily gate (fast-v4, chat-hy4-1-flash-128k for hy_v4_flash)
python3 -I tools/kld/kld.py --model <family> fast [--gpus 0,1] [--kv-cache-type f16|q8_0]

# Release gate (daily part + long-v4)
python3 -I tools/kld/kld.py --model <family> release [--gpus 0,1] [--kv-cache-type f16|q8_0] [--record] [--update-baseline]

# Compare an alternate GGUF against llama.cpp on the same file (default: both parts)
python3 -I tools/kld/kld.py --model <family> compare --gguf PATH [--ple PATH | --no-ple] [--parts PART,...] [--gpus ...]

# Gate an existing score directory against tools/kld/baselines/<family>.json
python3 -I tools/kld/kld.py --model <family> gate [SCORES_DIR] [--parts PART,...] [--record] [--update-baseline]
```

## Layout

All generated data lives under `$AUTOMOE_TEST_DATA` (default `.temp-data/`) in a single `kld/` root:
- `kld/<family>/` (`qwen4`, `gemma4`, `nemochonk`, `hy_v4_flash`): model-specific `corpus/`, `scores/`, `ref/`, and Qwen4's `vision-prompts/`. Each candidate run keeps its reusable top-K extraction as `<part>.extract.{txt,bin}` beside the offline `<part>.json` score.
  - `ref` is a symlink to the durable reference directory (`<durable root>/<family>/`), holding the saved `fast-v4.{txt,bin}` (Hy4.1-flash also `chat-hy4-1-flash-128k.{txt,bin}`) and `long-v4.{txt,bin}` references (plus Qwen4 `vision.{txt,bin}`) and their synchronized `corpus/`.
  - `corpus` is a symlink to `<durable root>/<family>/corpus/`. Source slices and corpus builders live in `<durable root>/_corpora/<part>/`.
- Baselines live in `tools/kld/baselines/<family>.json`; the recorded position count (`n`) rejects scores from another corpus.
- Every step skips already-finished outputs; delete an output file to redo it.

## Top-K records and offline comparison

`kld record` (llama.cpp) and `automoe_kld --corpus` (automoe) write the same compact `automoe-kld 1` format: for each sequence, token ids followed by one record per scored position (`int32 next_token`, `int32 ids[k]` sorted by logit with ties to the lower id, `float logp[k]`, `float log_rest`, and `float target_logp` — `12 + 8*k` bytes, `target_lp 1`). Legacy `8 + 8*k` records without `target_logp` (used by Qwen4's `vision` reference) remain readable.

`kld compare --ref REF --cand CAND --out FILE.json` compares two records offline. Reference ids missing from the candidate top-K use the candidate's rest mass spread uniformly over its tail (`compare_method: topk-uniform-rest`).

## Model notes

- **Qwen4:** BF16 unfused reference; default candidate `UD-Q4_K_XL` + `engram-Q8_0` (`q4-fused` llama.cpp baseline). `vision` keeps its own reference/corpus.
- **Gemma 4:** BF16 unfused reference; default candidate `UD-Q4_K_XL` (`q4-fused` llama.cpp baseline).
- **NemoChonk:** `UD-Q8_K_XL` reference recorded on llama.cpp's precise F32-activation / F32-KV path; default candidate `UD-Q8_K_XL` (`native-fused` llama.cpp baseline).
- **Hy4.1-flash:** Serveurperso `BF16` unfused reference (4-part GGUF, embedded Q8_0 engram); candidate `IQ3_XXS_XXL` (single GGUF, embedded Q8_0 engram). The `chat-hy4-1-flash-128k` reference was recorded with F32 activations and F32 KV on a patched llama.cpp.
