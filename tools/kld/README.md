# KLD quality gates (`fast` + `long64k`)

Teacher-forced KL divergence against an unfused reference recorded with llama.cpp (`kld.cpp`), scored in `automoe` through `automoe_kld` (`Engine::prefill_logits` + fp64 `kld_score.cu`).

## Corpus & tiers

- **`fast` (~15k tokens, K=512):** stratified daily gate across 5 domains from `sources.json` and `prompts/*.json`: 2x2048 wiki, 2x2048 code (C++ and Python), 2x1024 text (math and Chinese prose), 8 chat prompts (<=512 tokens, rendered by the model's template without answer generation), and 4096 long (past NemoChonk's `index_topk=2048`).
- **`long64k` (65,536 tokens, K=512):** single prose sequence crossing 16k/32k prefill chunks, tiered-KV paging, sparse top-k eviction, and long recurrent state depth.
- **`release` (`fast` + `long64k`, ~80k tokens total):** standard release gate. Pooled `fast + long64k` gates against llama.cpp (`<= 1.02x`, or the family's `absolute_floor` for native-vs-native runs), while each part ratchets against `automoe`'s recorded baseline.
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

All generated data lives under `$AUTOMOE_TEST_DATA` (default `.temp-data/`):
- `kld/` (Qwen4), `kld-gemma4/` (Gemma 4), `kld-nemochonk/` (NemoChonk): `corpus/`, `ref/`, `scores/`.
- Baselines live in `tools/kld/baselines/{qwen4,gemma4,nemochonk}.json`.
- Every step skips already-finished outputs; delete an output file to redo it.

## Model notes

- **Qwen4:** BF16 unfused reference; default candidate `UD-Q4_K_XL` + `engram-Q8_0` (`q4-fused` llama.cpp baseline).
- **Gemma 4:** BF16 unfused reference; default candidate `UD-Q4_K_XL` (`q4-fused` llama.cpp baseline).
- **NemoChonk:** Unsloth `UD-Q8_K_XL` unfused reference (`native-fused` llama.cpp baseline, `-ot exps=CPU`, `-b 2048 -ub 2048`). Because self-KLD is near zero (~0.002–0.005), `tools/kld/baselines/nemochonk.json` sets `absolute_floor: 0.01`.
