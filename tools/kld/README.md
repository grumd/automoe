# KLD quality gates (`fast` + `long64k`)

Teacher-forced KL divergence against an unfused reference recorded with llama.cpp (`kld.cpp`). Every model/quant is first recorded as a compact top-K `.bin` extraction (`automoe-kld 1`) and all scores are then computed offline by `kld compare`.

## Corpus & tiers

- **New balanced `fast` (Qwen4, Hy4.1-flash, and future models; ~23.7k positions, K=2048):** 31 deterministic sequences: long English prose, multilingual prose (Chinese, Japanese, Russian, Hebrew, French, German, Spanish), an English long-context slice, technical/math prose (Faraday), varied code (Rust, Go, TypeScript, SQL), and 14 selected chat/tool prompts rendered with the model's template without answer generation. The tokenized `.ids` and raw source slices/manifest live authoritatively in `kld-references/<family>/corpus/` and are reused as-is; the legacy `sources.json` recipe is not used to regenerate them.
- **Legacy `fast` (NemoChonk frozen; Gemma 4 until migrated; ~15k positions, K=2048 for new runs):** 2x2048 WikiText-2, 2x2048 code (C++ and Python), 2x1024 math/Chinese text, 8 chat prompts (<=512 tokens), and 4096 long prose, assembled from `sources.json` and `prompts/*.json`. NemoChonk's legacy corpus and reference are frozen and never regenerated.
- **`long64k` (65,536 tokens, K=2048):** single Moby-Dick prose sequence crossing 16k/32k prefill chunks, tiered-KV paging, sparse top-k eviction, and long recurrent state depth (shared raw text; tokenized per family).
- **`release` (`fast` + `long64k`, ~80k):** standard release gate. Pooled `fast + long64k` gates against llama.cpp (`<= 1.02x`, or the family's `absolute_floor` for native-vs-native runs), while each part ratchets against `automoe`'s recorded baseline.
- **`vision` (Qwen4 only, K=2048):** 12 image prompts from `vision_prompts.json`. NemoChonk vision is covered by `nemochonk_vision_parity` and `nemochonk_server_e2e`.

## Usage

```bash
# Daily fast gate
python3 -I tools/kld/kld.py --model <qwen4|gemma4|nemochonk> fast [--gpus 0,1] [--kv-cache-type f16|q8_0]

# Release gate (fast + 64k long64k)
python3 -I tools/kld/kld.py --model <qwen4|gemma4|nemochonk> release [--gpus 0,1] [--kv-cache-type f16|q8_0] [--record] [--update-baseline]

# Compare an alternate GGUF against llama.cpp on the same file (default: --parts release)
python3 -I tools/kld/kld.py --model <family> compare --gguf PATH [--ple PATH] [--parts release|fast|long64k] [--gpus ...]

# Gate an existing score directory against tools/kld/baselines/<family>.json
python3 -I tools/kld/kld.py --model <family> gate [SCORES_DIR] [--parts fast,long64k] [--record] [--update-baseline]
```

## Layout

All generated data lives under `$AUTOMOE_TEST_DATA` (default `.temp-data/`) in a single `kld/` root:
- `kld/downloads/`: shared legacy source archives (SHA-256 checked from `sources.json`, used only by Gemma 4's legacy corpus recipe).
- `kld/<family>/` (`qwen4`, `gemma4`, `nemochonk`, `hy_v4_flash`): model-specific `corpus/`, `scores/`, `ref/`, and other helper data such as Qwen4's `vision-prompts/`. Every candidate run directory keeps its reusable top-K extraction as `<part>.extract.{txt,bin}` beside the offline `<part>.json` score.
  - `ref` is a symlink to the durable reference directory on the 2TB disk (`<durable root>/<family>/`), which holds the saved reference files (`fast`, `long64k`, plus Qwen4 `vision`) and the `corpus/` used to generate them.
  - `corpus` is a symlink to that same durable `<family>/corpus/`, so the tokenized corpus and its saved `.bin` reference stay synchronized. New-corpus families also keep their raw slices, manifest, chat cache, and builder under `corpus/sources/<family>/`.
- Baselines live in `tools/kld/baselines/<family>.json`; the baseline position counts (`n`) reject accidental mixing of old-corpus and new-corpus scores.
- Every step skips already-finished outputs; delete an output file to redo it. To update a family's corpus/reference, update the files in its durable `<family>/` folder; future runs reuse them. `nemochonk` has a SHA-256 guard on its frozen legacy reference/corpus and must never be regenerated.

## Top-K records and offline comparison

`kld record` (llama.cpp), `automoe_kld --corpus` (automoe), and Basalt's `tools/record_topk.py` all write the same compact `automoe-kld 1` format: for each sequence, tokens followed by one record per scored position: `int32 next_token`, `int32 ids[k]` (sorted by logit, ties to the lower id), `float logp[k]`, `float log_rest`, and (new records) `float target_logp`. Old `8 + 8*k` records without `target_logp` remain readable; new records are `12 + 8*k` (`target_lp 1`) so PPL stays exact.

`kld compare --ref REF --cand CAND --out FILE.json` compares two records offline. Reference ids missing from the candidate top-K use the candidate's rest mass spread uniformly over its tail (`compare_method: topk-uniform-rest`); mixed K sizes are supported. On the legacy `fast` corpus, a hybrid K=512 reference and K=2048 candidate extraction gives KLD mean 0.150970 vs live full-logit 0.149187 (+1.2%); PPL matches exactly. K=1024 gives +2.4% and K=4096 gives +0.8%.

## Model notes

- **Qwen4:** BF16 unfused reference; default candidate `UD-Q4_K_XL` + `engram-Q8_0` (`q4-fused` llama.cpp baseline). Uses the new balanced corpus (`kld-references/qwen4/corpus/`); `vision` keeps its own reference/corpus.
- **Gemma 4:** BF16 unfused reference; default candidate `UD-Q4_K_XL` (`q4-fused` llama.cpp baseline). Still on the legacy corpus until explicitly migrated.
- **NemoChonk:** frozen legacy K=512 reference extracted from the official `mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoint with Mistral's vLLM engine on H100 (old record format, `fast` + `long64k`, 15,070 + 65,535 positions). Its corpus lives at `kld-references/nemochonk/corpus/`; all future NemoChonk KLD comparisons must reuse these files and must not regenerate them from the new corpus. `tools/kld/baselines/nemochonk.json` keeps the official-reference numbers and sets `absolute_floor: 0.01`.
- **Hy4.1-flash:** Serveurperso `BF16` unfused reference (4-part GGUF, embedded Q8_0 engram); candidate `Q3_K_XL` (single GGUF, embedded Q8_0 engram). Uses the new balanced corpus (`kld-references/hy_v4_flash/corpus/`).
