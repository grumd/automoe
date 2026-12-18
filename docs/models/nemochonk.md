# NemoChonk Nano 95B-A7B

**Measurement point:** automoe **0.1.0** (`main` `42ebd6b`, 2026-12-18).

## Support status

- **Architecture:** `nemochonk` (Mistral 5 NemoChonk Nano 95B-A7B; Flash 422B-A24B is not supported or validated).
- **Status:** internal/experimental; not advertised in `README.md` yet. Full release KLD/golden/benchmark runs are not
  recorded (see below).
- **Supported:** 40 decoder blocks (32 GDP, 8 sparse MQA, 4 dense FFNs, 28 latent-shortcut MoE FFNs, 8 GDP-only
  blocks) with 3-stream wide-residual read/write/retention, GDP linear attention, sparse-MQA/DSA attention (4-head
  indexer, top-2048 selection, per-token F16 indexer keys in raw-only side rows), clamped squared-ReLU, latent
  shortcut MoE (512 experts, top-10, latent 768, shared expert 1, score-space bias, routed scale 3.16), FP32
  unembedded logits, 262,144 vocab and 1,048,576 training context. Native MXFP4 packed routed experts on GPU
  (resident cache, routed and streamed prefill) and CPU worker paths without requantization. 1–2 GPUs (TP=2) for
  text, vision and MTP, CPU expert split, F16/Q8_0 KV, KV RAM tier, concurrent sequences, prefix-cache snapshot/restore
  of GDP state and conv history, and the engine n-gram drafter. Pixtral-style 30-block vision tower from an mmproj
  companion (float bicubic resize up to max side 1540, 2D RoPE, RMS norm, SwiGLU, 2x2 patch merge, pre-projector norm,
  GELU-tanh adapter), `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` expansion with non-contiguous row-break cells, single and
  multiple images, TP=2 vision. MTP speculative decoding from an inline MTP block or a separate `--draft-model` MTP
  GGUF (depth 1–3 drafts per round). Tekken v15 text support: `tekken-num3` pre-tokenizer, GGUF v15 Jinja chat
  template, Mistral `[THINK]...[/THINK]` and `[TOOL_CALLS]name[ARGS]{json}` parser (streaming, parallel and after
  reasoning), and `reasoning_effort` `low`/`high`/`max` (default `high`, invalid values rejected).
- **Limitations:** only the Nano 95B-A7B configuration is supported; NemoChonk Flash 422B-A24B is out of scope.
  Structured JSON output/`response_format` schema and `[MODEL_SETTINGS]` JSON-schema handling are not implemented.
  FP8 hardware KV/indexer-cache specializations (`dsa.fp8_kv_cache`, `dsa.fp8_indexer`) are not supported (F16/Q8_0 KV
  and F16 indexer keys are). Vision KLD is not part of the NemoChonk KLD runner (the KLD gate covers the five text
  parts; the vision tower and prompt expansion are covered by the vision fixtures/parity test). `automoe_kld` has no
  TP=2 path, so the KLD runner is single-GPU. No model conversion tooling is included.

## Verification

- Zero-warning `cmake --build --preset release`.
- Full `ctest --preset release`: 49/49 tests passed (19 external-model/fixture cases skipped when their env vars are
  unset). With `AUTOMOE_TEST_NEMOCHONK_DIR` set, the committed environment-backed NemoChonk tests were also run
  directly (`nemochonk_unit` 8 cases / 386 assertions, `text_parity`, `nemochonk_layer_parity`,
  `nemochonk_parity`, `nemochonk_vision_parity`, `nemochonk_server_e2e`). The Mistral vLLM smoke reference and
  baseline notes are in `.temp-data/kld-mistral5/README.md` (local data root, not committed).
- `boundary_lint`: 548 assertions passed; `header_check` passed.
- Per-layer isolation (`nemochonk_layer_parity`, llama.cpp `dump/short`, all 40 layers): 248 assertions passed; worst
  `l_out` rel-RMS `4.261e-3` (L37); isolated head readout/norm/LM-head exact (`rel-RMS 0`, top-1 44/44).
- End-to-end logits and greedy (`nemochonk_parity`): 3 cases / 46 assertions passed. dump/short one-step: rel-RMS
  `3.5e-2`, top-1 44/44, KLD mean `0.0017`; prefill-32 + decode: rel-RMS `6.4e-2`, KLD mean `0.0049`; dump/code
  last-64: rel-RMS `3.0e-2`, KLD mean `0.0003`; dump/long (7977 tokens, past top-2048) last-64: rel-RMS `3.8e-2`,
  top-1 63/64, KLD mean `0.0030`. Greedy 21 prompts: 8 identical, 13 first divergences at top-2 swaps within the
  measured CPU-expert-split noise (max top-2 margin `1.669`), 0 elsewhere. Prefix-cache reproduction passed.
- Vision tower (`nemochonk_vision_parity`, 30-block real mmproj x 3 images): 333 assertions passed. `inp_raw` rel-RMS
  `1.5e-7`–`1.7e-3`; per-block worst at L29 `3.34e-2` (kinsey), `1.00e-1` (tornado), `9.78e-2` (san_juan);
  final `image_embd` rel-RMS `9.44e-2`–`1.21e-1`; second encode bit-identical. The bounds are wide because llama.cpp's
  tower amplifies per-op BF16/F16 rounding by ~100x (residual rms 3049 at L29, outliers up to 3.67e5); attention is
  bit-identical to llama.cpp's `fattn-mma-f16` on the same F16 q/k/v, and the dominant difference is llama.cpp's
  non-reproducible F16-accumulation patch convolution (our patch conv is exact F32).
- Server (`nemochonk_server_e2e`, 3 cases / 3674 assertions): non-streaming vs streaming equality, reasoning/tool
  call round trip (`get_weather{city: Paris}`), unsupported `reasoning_effort` rejected with 400, concurrent
  streams, single-image and two-image `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` expansion with non-contiguous cell splicing,
  and TP=2 vision request on two GPUs.
- Text (`text_parity` NemoChonk cases, `text_unit`): 4 cases / 4921 assertions passed — 291 tokenizer corpus lines in
  special and plain modes, newline cases, 11 chat template/tokenization goldens, parser cases on all prefixes
  (736 kept cases; recorded-reply parser goldens need the GPU `parser` fixture step and were skipped).
- Synthetic GPU/engine coverage from earlier phases: `nemochonk_gpu`, `nemochonk_engine`, `nemochonk_mtp` (inline,
  separate and TP=2 MTP; depth 1–3; F16/Q8_0 KV; KV RAM tier; n-gram; prefix cache), `nemochonk_tp` (TP=2 text and
  MTP vs one GPU, reduced memory), `nemochonk_vision_unit`, `nemochonk_vision_gpu` (TP=1/2 tower), and the MXFP4,
  GDP, DSA, wide-residual, router, activation and Pixtral kernel/oracle tests.

## KLD

- **Fast stratified tier** (`tools/dev/baselines/nemochonk.json`, native GGUF as the unfused reference, K=512,
  15,070 positions across 5 parts / 15 sequences: wiki, code, text, 8 chat prompts and 4096-token long past top-2048). Produced by
  `python3 -I tools/kld/kld.py --model nemochonk fast` (corpus + record + llama.cpp `native-fused` + automoe; ~4 min
  on the local 2x RTX 3080 for the 15k-token tier):

| part | positions | automoe mean | llama.cpp mean | ratio | automoe p99 | llama p99 | same top (ours / llama) | PPL (ours / llama) | gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| fast | 15,070 | 0.004625 | 0.004473 | 1.0339 | 0.071825 | 0.054536 | 98.53% / 98.69% | 4.3279 / 4.3290 | PASS |

`python3 -I tools/dev/kld_gate.py .temp-data/kld-nemochonk/scores/automoe --parts fast --model nemochonk --record`
passes using the recorded native/fast baseline bounds rather than only the 1.02x ratio: mean
`<= max(1.02 * llama, llama + 0.0005)`, p99 `<= max(1.5 * llama, llama + 0.02)`, same-top
`>= min(0.98, llama - 0.005)`, PPL within `max(0.5%, 0.02)`, plus an automoe ratchet. A plain 1.02x ratio is
ill-conditioned for native-vs-native scoring because llama.cpp's self-KLD is near zero (the gate also has an absolute
`0.010` KLD floor for table comparisons).

- **Full five-part release KLD (`wiki`, `code`, `text`, `chat`, `long`, ~604k tokens) is not recorded for NemoChonk**;
  `NEMOCHONK_LLAMA_CPP` in `tools/dev/kld_gate.py` remains a placeholder and the full-part gate exits with "not
  recorded yet" until a `tools/kld/kld.py --model nemochonk table native-fused` run is filled in. The `long` part is
  configured as two 131,072-token sequences.
- Earlier vLLM smoke reference (511 wiki positions, `.temp-data/kld-mistral5/README.md`): automoe mean KLD
  `0.003060 ± 0.000545`, median `0.001174`, p99 `0.030241`, same top `97.46%`; llama.cpp baseline mean `0.002982`
  (~1.026x on this 511-position smoke with clipped `log_rest`, not the full gate).

## Benchmarks

- NemoChonk benchmark runs (`tools/bench/decode_depth.py`, `prefill.py`, `agent_turns.py --model nemochonk`) are not
  recorded yet. `tools/bench/prompts/offsets_nemochonk.json` is calibrated (266,487 tokens, 4.1617 bytes/token) and
  the benchmark scripts accept `--model nemochonk`.
- Golden recordings (`tools/dev/golden.py record --model nemochonk`) are not recorded yet; the config set covers
  base, TP=2, n-gram, TP=2 n-gram, q8_0 KV, concurrent, vision/TP=2 vision, and MTP/TP=2 MTP when the optional
  mmproj, images and separate MTP draft are present.

## Reference notes and oracle discrepancies

- Semantic source of truth is Mistral's vLLM reference; llama.cpp's merged NemoChonk PR (#35028, commit `80ca635e1`)
  is the runnable oracle for GGUF schema, fixtures and the fast KLD baseline. Mistral vLLM reference notes and the
  512-token smoke comparison are in `.temp-data/kld-mistral5/README.md` (local data root, not committed).
- **llama.cpp packaging/version differences:** merged #35028's converter defaults to no inline MTP and emits an
  MTP-only draft GGUF via `--mtp`; the follow-up open #35025 defaults to inline MTP and rejects `--mtp`. automoe
  supports both inline and separate `--draft-model` MTP (and rejects supplying both), with the MTP block as a
  single-residual-stream sparse-MQA + MoE layer (no HC/GDP/state, optional `ffn_pre_exp_norm`). Merged runs sparse
  MQA + DSA for the MTP draft (reference-faithful; automoe keeps this); #35025 drafts dense attention as an optional
  speed optimization, not baseline semantics.
- **Vision metadata/precision differences:** both `clip.vision.image_resize_algo` values are accepted
  (`bicubic_opencv` from merged #35028 and `bicubic_f32` from #35025) and mapped to float bicubic with the half-even
  longest-edge rule; merged's `bicubic_opencv` path omitted normalization, fixed in #35025, and automoe always applies
  image mean/std. Converted GGUF weights also differ: merged keeps raw BF16 dense trunk weights while #35025 rounds
  BF16 to the E4M3 grid with `qscale_weight` without rescaling; fixture/KLD baselines must state which converter
  produced the file. llama.cpp's tower uses BF16/F16 accumulation, so the vision parity tolerances above are
  arithmetic-class bounds, not exact equality. llama.cpp keeps `[IMG_BREAK]` rows in `image_embd`; automoe splices
  only the `nx * ny` `[IMG]` cells and leaves `[IMG_BREAK]`/`[IMG_END]` as text token embeddings (the optional
  `v.token_embd.img_break` tensor in the mmproj is validated but ignored).
- **Output parser differences:** automoe follows the Mistral vLLM parser where llama.cpp's Ministral3 parser
  differs: stray `[/THINK]` in content and content before `[THINK]`, duplicate `[THINK]`, reasoning trailing
  whitespace trimming, malformed/argument-less tool calls and missing `[ARGS]` separators, and partial no-tools tag
  holdback. The NemoChonk parser prefix fixture script excludes these documented divergences (928 prefix cases
  excluded, 736 kept in the local fixture).
- **Converter weight conventions:** the merged gguf converter pre-applies the wide-residual transforms
  (`hc_*_read` already `sigmoid`, `hc_*_write` already `2 * sigmoid`, `hc_*_mix` stored as F32 `[3,3]` diagonal),
  stores `ssm_a = -exp(A_log)`, reorders `wk`/`wv`/`ssm_beta` to update-major `[householder][head]` and
  fuses/reorders `ssm_conv1d`; the kernel/model code consumes those stored conventions directly.
