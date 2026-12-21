# NemoChonk Nano 95B-A7B

**Measurement point:** automoe **0.1.0** (`main` `42ebd6b`, 2026-12-18). Verification numbers below are from that commit.

## Support status

- **Architecture:** `nemochonk` (Mistral 5 NemoChonk Nano 95B-A7B; Flash 422B-A24B unsupported).
- **Status:** internal/experimental; not advertised in `README.md` yet. Full release KLD, golden and benchmark runs are not recorded (see below).
- **Supported:** 40 decoder blocks: 32 GDP linear-attention + 8 sparse-MQA/DSA (4-head indexer, top-2048); FFNs: 4 dense, 28 latent-shortcut MoE (512 experts, top-10, latent 768, shared expert 1, score-space bias, routed scale 3.16), 8 FFN-none; 3-stream wide residual, clamped squared-ReLU, FP32 unembedded logits, 262,144 vocab, context up to the 1,048,576 training length. Native MXFP4 packed routed experts on GPU and CPU paths, without requantization.
- **Limitations:** Nano only. No FP8 KV/indexer cache (`dsa.fp8_kv_cache`, `dsa.fp8_indexer`); F16/Q8_0 KV and F16 indexer keys only. No structured JSON output / `response_format` schema or `[MODEL_SETTINGS]` handling. Vision KLD is not in the KLD runner (text parts only); `automoe_kld` is single-GPU, so no TP=2 KLD.

## Run modes

| Mode | Supported |
|---|---|
| TP=1/2 (text, vision and MTP) | Yes |
| Expert placement: VRAM-resident or pinned-RAM + CPU workers, auto-tuned | Yes |
| Prefix cache: snapshot/restore of GDP state and conv history | Yes |
| Speculation: `mtp` depth 1-3, inline MTP block or separate `--draft-model` (not both) | Yes |
| Speculation: `dflash` | No (loader accepts `mtp` only) |
| Vision: mmproj companion, single or multiple images, TP=1/2 | Yes |
| `reasoning_effort`: `low` / `high` / `max` (default `high`) | Yes |

## Verification

- Full `ctest --preset release`: 49/49 passed (19 external-model/fixture cases skipped with env vars unset).
- Per-layer parity vs llama.cpp `dump/short`, all 40 layers: worst `l_out` rel-RMS `4.261e-3` (L37); head readout/norm/LM-head exact.
- End-to-end logits/greedy: rel-RMS up to `6.4e-2`, KLD mean at most `0.0049`, worst top-1 63/64 (7977-token long case, past top-2048); prefix-cache reproduction passed.
- Vision parity (30-block real mmproj, 3 images): final `image_embd` rel-RMS `9.44e-2`-`1.21e-1`; bounds are arithmetic-class, not exact - llama.cpp's tower amplifies BF16/F16 rounding ~100x (residual rms 3049 at L29), attention is bit-identical on the same F16 q/k/v, and our patch conv is exact F32.
- Server/text: `nemochonk_server_e2e` (reasoning/tool round trip, single/two-image expansion, TP=2 vision); `text_parity` (tokenizer corpus, chat goldens, parser prefix cases). Synthetic GPU/engine coverage: `nemochonk_gpu`, `nemochonk_engine`, `nemochonk_mtp`, `nemochonk_tp`, `nemochonk_vision_unit`, `nemochonk_vision_gpu`, plus MXFP4/GDP/DSA/wide-residual/router/Pixtral kernel-oracle tests.

## KLD

- **Fast stratified tier** (`tools/dev/baselines/nemochonk.json`, native GGUF as unfused reference, K=512, 15,070 positions, 5 parts / 15 sequences; `python3 -I tools/kld/kld.py --model nemochonk fast`, ~4 min on local 2x RTX 3080):

| part | positions | automoe mean | llama.cpp mean | ratio | automoe p99 | llama p99 | same top (ours / llama) | PPL (ours / llama) | gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fast | 15,070 | 0.004625 | 0.004473 | 1.0339 | 0.071825 | 0.054536 | 98.53% / 98.69% | 4.3279 / 4.3290 | PASS |

  Passes the recorded native/fast baseline bounds (`kld_gate.py --record`), not a plain 1.02x ratio: llama.cpp's self-KLD is near zero, so the gate uses mean `<= max(1.02 * llama, llama + 0.0005)`, p99 `<= max(1.5 * llama, llama + 0.02)`, same-top `>= min(0.98, llama - 0.005)`, PPL within `max(0.5%, 0.02)`, plus an automoe ratchet (absolute `0.010` KLD floor for table comparisons).
- **Full five-part release KLD** (`wiki`, `code`, `text`, `chat`, `long`, ~604k tokens) **not recorded**; `NEMOCHONK_LLAMA_CPP` in `tools/dev/kld_gate.py` is a placeholder and the gate exits "not recorded yet" until a `table native-fused` run fills it in. The `long` part is two 131,072-token sequences. Earlier vLLM smoke (511 wiki positions, local `.temp-data/kld-mistral5/README.md`): automoe mean KLD `0.003060`, llama.cpp `0.002982`.

## Benchmarks

- Not recorded yet. `tools/bench/prompts/offsets_nemochonk.json` is calibrated (266,487 tokens, 4.1617 bytes/token) and `decode_depth.py`, `prefill.py`, `agent_turns.py --model nemochonk` accept the model. Golden recordings (`tools/dev/golden.py record --model nemochonk`) also not recorded; config set covers TP=2, vision and MTP variants.

## Oracle notes

- Semantic source of truth is Mistral's vLLM reference; llama.cpp merged #35028 is the runnable oracle for GGUF schema, fixtures and the fast KLD baseline. Open #35025 differs on MTP packaging (inline by default, `--mtp` rejected) and vision (resize algo name, normalization, BF16 rounded to E4M3 with `qscale_weight`); automoe accepts both MTP packagings and both `clip.vision.image_resize_algo` values, always applies image mean/std, and fixture/KLD baselines must state which converter produced the file.
- Parser follows Mistral vLLM, not llama.cpp's Ministral3 parser (stray `[/THINK]`, duplicate `[THINK]`, tool-call/argument-less edge cases, no-tools tag holdback).
- The merged converter pre-applies wide-residual transforms (`hc_*_read` already `sigmoid`, `hc_*_write` already `2 * sigmoid`, `hc_*_mix` F32 `[3,3]` diagonal), stores `ssm_a = -exp(A_log)`, reorders `wk`/`wv`/`ssm_beta` update-major and fuses/reorders `ssm_conv1d`; model code consumes those stored conventions directly.
