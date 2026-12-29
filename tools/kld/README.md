# KLD quality gates (`fast-v4` + `long-v4`)

Teacher-forced KL divergence against an unfused reference recorded with llama.cpp (`kld.cpp`). Every model/quant is first recorded as a compact top-K `.bin` extraction (`automoe-kld 1`) and all scores are then computed offline by `kld compare`.

## Corpus & tiers

- **[`fast-v4`](../../docs/kld-corpus/fast-v4.md) (65,520 positions, 16 sequences):** the daily tier, `kld.py fast`.
- **[`long-v4`](../../docs/kld-corpus/long-v4.md) (262,143 positions, one sequence):** long-context attention, tiered-KV paging and recurrent state depth.
- **`release`:** both parts. The pooled KLD gates against llama.cpp (`<= 1.02x`, or the family's `absolute_floor` for native-vs-native runs), while each part ratchets against `automoe`'s recorded baseline.
- **NemoChonk only: `fast` + `long64k`** (15,070 + 65,535 positions), the frozen corpus of its H100 reference. It takes the place of the two parts above in every command.
- **`vision` (Qwen4 only, K=2048):** 12 image prompts from `vision_prompts.json`. NemoChonk vision is covered by `nemochonk_vision_parity` and `nemochonk_server_e2e`.

## Usage

```bash
# Daily gate (fast part)
python3 -I tools/kld/kld.py --model <family> fast [--gpus 0,1] [--kv-cache-type f16|q8_0]

# Release gate (both parts)
python3 -I tools/kld/kld.py --model <family> release [--gpus 0,1] [--kv-cache-type f16|q8_0] [--record] [--update-baseline]

# Compare an alternate GGUF against llama.cpp on the same file (default: both parts)
python3 -I tools/kld/kld.py --model <family> compare --gguf PATH [--ple PATH | --no-ple] [--parts fast-v4] [--gpus ...]

# Gate an existing score directory against tools/kld/baselines/<family>.json
python3 -I tools/kld/kld.py --model <family> gate [SCORES_DIR] [--parts fast-v4,long-v4] [--record] [--update-baseline]
```

## Layout

All generated data lives under `$AUTOMOE_TEST_DATA` (default `.temp-data/`) in a single `kld/` root:
- `kld/<family>/` (`qwen4`, `gemma4`, `nemochonk`, `hy_v4_flash`): model-specific `corpus/`, `scores/`, `ref/`, and other helper data such as Qwen4's `vision-prompts/`. Every candidate run directory keeps its reusable top-K extraction as `<part>.extract.{txt,bin}` beside the offline `<part>.json` score.
  - `ref` is a symlink to the durable reference directory on the 2TB disk (`<durable root>/<family>/`), which holds the saved reference files (one per part, plus Qwen4 `vision`) and the `corpus/` used to generate them.
  - `corpus` is a symlink to that same durable `<family>/corpus/`, so the tokenized corpus and its saved `.bin` reference stay synchronized. The text slices and the builder that tokenizes them for a family live in `<durable root>/_corpora/<part>/`.
- Baselines live in `tools/kld/baselines/<family>.json`; the baseline position counts (`n`) reject scores of another corpus.
- Every step skips already-finished outputs; delete an output file to redo it. To update a family's corpus/reference, update the files in its durable `<family>/` folder; future runs reuse them. `nemochonk` has a SHA-256 guard on its frozen legacy reference/corpus and must never be regenerated.

## Top-K records and offline comparison

`kld record` (llama.cpp), `automoe_kld --corpus` (automoe), and Basalt's `tools/record_topk.py` all write the same compact `automoe-kld 1` format: for each sequence, tokens followed by one record per scored position: `int32 next_token`, `int32 ids[k]` (sorted by logit, ties to the lower id), `float logp[k]`, `float log_rest`, and (new records) `float target_logp`. Old `8 + 8*k` records without `target_logp` remain readable; new records are `12 + 8*k` (`target_lp 1`) so PPL stays exact.

`kld compare --ref REF --cand CAND --out FILE.json` compares two records offline. Reference ids missing from the candidate top-K use the candidate's rest mass spread uniformly over its tail (`compare_method: topk-uniform-rest`); mixed K sizes are supported. A K=512 reference against a K=2048 candidate reads about 1.2% high; PPL matches exactly. K=1024 gives +2.4% and K=4096 gives +0.8%.

## Model notes

- **Qwen4:** BF16 unfused reference; default candidate `UD-Q4_K_XL` + `engram-Q8_0` (`q4-fused` llama.cpp baseline). `vision` keeps its own reference/corpus.
- **Gemma 4:** BF16 unfused reference; default candidate `UD-Q4_K_XL` (`q4-fused` llama.cpp baseline). Not tokenized or recorded on the v4 corpora yet.
- **NemoChonk:** frozen K=512 reference extracted from the official `mistralai/NemoChonk-Nano-95B-A7B-Preview` checkpoint with Mistral's vLLM engine on H100 (old record format, `fast` + `long64k`, 15,070 + 65,535 positions). Its corpus lives at `kld-references/nemochonk/corpus/`; all future NemoChonk KLD comparisons must reuse these files and must not regenerate them. `tools/kld/baselines/nemochonk.json` keeps the official-reference numbers and sets `absolute_floor: 0.01`.
- **Hy4.1-flash:** Serveurperso `BF16` unfused reference (4-part GGUF, embedded Q8_0 engram); candidate `IQ3_XXS_XXL` (single GGUF, embedded Q8_0 engram).
