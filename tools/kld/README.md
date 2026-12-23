# KLD reference

The end-to-end quality reference: a multi-domain corpus, the `BF16` GGUF's top-K log-probabilities over it (K = 2048, chosen by `kcheck`), and a scorer that runs a candidate over the same tokens. Every candidate (llama.cpp on a quant, automoe on the same quant) is scored against the same BF16 files.

- `kld.cpp`, `CMakeLists.txt`: the `kld` program, three modes (`record`, `generate`, `score`). It links the `.so` files of the llama.cpp build at `$AUTOMOE_TEST_LLAMA_CPP/build` (commit `c59af87cb`, with `libmtmd`) and takes llama.cpp's own command line after `--`, like `tools/fixtures/llama_dump`. Never part of the main build.
- The vision part: `vision_prompts.json` holds the 12 questions (3 open images x 4); `vision-generate` writes one `$AUTOMOE_TEST_DATA/kld/vision-prompts/vision-<image>-<kind>.json` per question (it holds the absolute image path, so it lives in the data root) and fills in the rendered prompt, its ids, the image grid/hash and the BF16 greedy answer. `ref/vision.*` is the BF16 main + BF16 mmproj reference over them.
- `kld.py`: the driver (standard library only, `python3 -I`), one step per stage. `--model qwen4|gemma4|nemochonk` selects the family (default `qwen4`; see "Gemma 4" and "NemoChonk" below). Every step skips what is already done, per part or per transcript, so a stopped run resumes.
- `sources.json`: every downloaded source with its URL, SHA-256 and licence, and how each corpus part is cut from them.
- `prompts/*.json`: the 40 chat requests BF16 answers for the `chat` part.
- `manifest.sha256`: SHA-256 of the corpus and the reference files, paths relative to `$AUTOMOE_TEST_DATA`. Check with `cd $AUTOMOE_TEST_DATA && sha256sum -c <repo>/tools/kld/manifest.sha256`.

## Data

All of the Qwen4 data lives in `$AUTOMOE_TEST_DATA/kld/` (default `$AUTOMOE_TEST_DATA` is `.temp-data/` at the repo root); downloads in `$AUTOMOE_TEST_DATA/downloads/kld/`. Gemma 4 uses `$AUTOMOE_TEST_DATA/kld-gemma4/` with the same layout and `tools/kld/manifest_gemma4.sha256`; NemoChonk uses `$AUTOMOE_TEST_DATA/kld-nemochonk/` with `tools/kld/manifest_nemochonk.sha256`.

| path | what |
|---|---|
| `corpus/<part>.ids` | the token ids of a part, the input of `record` |
| `corpus/<part>/<label>.txt` | the assembled text each sequence was tokenized from (`wiki`, `code`, `text`, `long`) |
| `corpus/chat/<prompt>.json` | one BF16 transcript: the rendered prompt, its ids, the sampled ids, the request, the stop reason |
| `ref/<part>.txt`, `ref/<part>.bin` | the BF16 reference of a part (header and records, format below) |
| `corpus/vision.json` | the assembled 12 vision prompts, the `record --vision-corpus` input |
| `ref/vision.txt`, `ref/vision.bin` | the BF16 main + BF16 mmproj reference of the vision part |
| `scores/<run>/<part>.json` | the result of one `score` run on one part |
| `*.log` | llama.cpp output and timings of each run, outside the manifest |

## Regenerating

```
python3 -I tools/kld/kld.py build                     # the kld program, into build/kld/ (git-ignored)
python3 -I tools/kld/kld.py corpus wiki code text long
python3 -I tools/kld/kld.py generate                  # the chat transcripts (both GPUs, about an hour)
python3 -I tools/kld/kld.py corpus chat
python3 -I tools/kld/kld.py vision-generate           # the 12 BF16 image answers (vision-prompts/vision-*.json)
python3 -I tools/kld/kld.py vision-corpus             # assemble corpus/vision.json
python3 -I tools/kld/kld.py record                    # the BF16 reference, all parts (vision included)
python3 -I tools/kld/kld.py manifest
python3 -I tools/kld/kld.py score q4-fused            # one candidate run; runs are listed in RUNS in kld.py
python3 -I tools/kld/kld.py score q4-vision-bf16      # one mmproj on the vision part; VISION_RUNS in kld.py
python3 -I tools/kld/kld.py table q4-fused q4-unfused # Markdown tables of finished runs
python3 -I tools/kld/kld.py kcheck                    # the K validation (writes, then deletes, 12.7 GB; delete kcheck/ to redo)
```

- GPU work runs under `flock /tmp/automoe-gpu.lock`, with both GPUs. On the reference machine: `generate` 50 min, `vision-generate` 8 min, `record` 19 min (vision about 8 min), `score` 5 min for UD-Q4_K_XL, 17 min for BF16 (vision 3-5 min per mmproj).
- Environment (see `.env.example`): `AUTOMOE_TEST_DATA`, `AUTOMOE_TEST_LLAMA_CPP`, `AUTOMOE_TEST_MODEL_DIR` (the snapshot directory of `unsloth/Qwen4-35B-A3B-GGUF`) and, for Gemma 4, `AUTOMOE_TEST_GEMMA4_DIR` (the snapshot directory of `unsloth/gemma-4-26B-A4B-it-GGUF`).
- Delete an output to redo it (`kcheck`: delete `kcheck/`). `record` and `score` write to `.tmp` names and rename at the end, so a stopped part leaves no output.
- The transcripts are not reproducible token for token: llama-server batches 16 requests whose logits depend on the batch. They are the corpus, so they are kept and hashed, never regenerated for a comparison.
- To score another quant, add a run to `RUNS` in `kld.py` (its llama.cpp arguments and environment) and run `score`.

## Gemma 4

`--model gemma4` scores Gemma 4 26B-A4B with the same five text parts and runs, writing to
`$AUTOMOE_TEST_DATA/kld-gemma4/` so the Qwen4 references and scores stay untouched:

- Reference: `$AUTOMOE_TEST_GEMMA4_DIR/BF16/gemma-4-26B-A4B-it-BF16-00001-of-00002.gguf` (the split is loaded together
  with `-00002-of-00002.gguf` in the same directory), recorded unfused with K = 2048.
- Candidate runs: `$AUTOMOE_TEST_GEMMA4_DIR/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`q4-fused`, `q4-unfused`,
  `q4-fused-repeat`), plus the BF16 noise-floor runs.
- There is no engram/PLE table, no vision part and no `kcheck` for Gemma: the vision steps, `record vision` and
  `kcheck` exit with a clear error, and `RUNS` has only the text runs. `manifest` writes
  `tools/kld/manifest_gemma4.sha256`.
- The corpus prompts and tokenization are family-independent text; `corpus` tokenizes with the Gemma BF16 GGUF and
  writes `kld-gemma4/corpus/`. `generate` uses the same chat prompts and writes the BF16 chat transcripts under
  `kld-gemma4/corpus/chat/` (`chat` is part of `corpus` and `record` needs it first).
- Gemma BF16 is 48 GB, more than 2x20 GB of VRAM, so `kld.py` defaults to partial GPU offload: `-ngl 99 -fa on -t 8
  -fit on` (and `-fit on` for chat generation). Tune `GEMMA4_BF16_FLAGS`, `GEMMA4_Q4_FLAGS` and `GEMMA4_GEN_FLAGS`
  at the top of `kld.py` (for example add `-cmoe --moe-cache-mib 26000` to keep the routed experts in CPU RAM behind
  llama.cpp's GPU expert cache).

```
python3 -I tools/kld/kld.py --model gemma4 build
python3 -I tools/kld/kld.py --model gemma4 corpus wiki code text long
python3 -I tools/kld/kld.py --model gemma4 generate
python3 -I tools/kld/kld.py --model gemma4 corpus chat
python3 -I tools/kld/kld.py --model gemma4 record
python3 -I tools/kld/kld.py --model gemma4 score q4-fused
python3 -I tools/kld/kld.py --model gemma4 table q4-fused
```

`--model` is accepted before or after the step. Gate scores against `tools/kld/baselines/gemma4.json` with `python3 -I tools/kld/kld.py --model gemma4 gate` (or pass `--record` / `--update-baseline` to update it from `table q4-fused` output).

## NemoChonk

`--model nemochonk` scores the native NemoChonk Nano GGUF (BF16/F16 dense trunk with packed MXFP4 routed experts,
converted from the native checkpoint with llama.cpp's `convert_hf_to_gguf.py`) in `$AUTOMOE_TEST_NEMOCHONK_DIR`:

- The reference is the native GGUF itself, recorded unfused with K = 2048; candidate runs in `RUNS` are
  `native-unfused`, `native-fused` and `native-fused-repeat` (there is no second quant in the fixture directory).
- Five text parts `wiki`, `code`, `text`, `chat`, `long` are tokenized with the GGUF's Tekken v15 tokenizer; the
  `long` part has two 131,072-token sequences (128k positions). `kld.py` adds `-ot exps=CPU` so the packed experts stay in
  CPU RAM and uses a 2048-token batch/ubatch for the 20 GB cards.
- The `chat` part uses `tools/kld/prompts/*.json` rendered with the embedded v15 template (`reasoning_effort` default
  high, 16 prompts at low effort); regenerate its transcripts with this tokenizer before recording `chat`.
- Vision KLD is Qwen4-only: `kld.cpp`'s vision reference builder expands the Qwen `<|image_pad|>` grid and M-RoPE
  positions, whereas NemoChonk uses `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` row-break cells without M-RoPE. The
  `vision*` and `record vision` steps exit with a clear error for `nemochonk`; its tower and prompt expansion are
  covered by `tools/fixtures/nemochonk_vision_fixtures.py`, `nemochonk_vision_parity` and `nemochonk_server_e2e`.
  `kcheck` is Qwen4-only.
- `python3 -I tools/kld/kld.py --model nemochonk gate` checks scores against `tools/kld/baselines/nemochonk.json`; because native-vs-native llama.cpp KLD can be near zero, an absolute 0.010 KLD floor replaces the ill-conditioned ratio when llama.cpp's mean is below that floor.
- `tests/kld/automoe_kld.cpp` runs through `Engine::prefill_logits` (real production engine path: TP=1 and TP=2 via `--gpus`, elastic `ChunkPool`, KV `f16`/`q8_0`, vision splicing) with GPU-accelerated fp64 KLD scoring (`kld_score.cu`).

## Unified CLI & fast stratified tier

The full corpus is 604,707 tokens (including two 131,072-token `long` sequences); running it on the native 95B-A7B NemoChonk model takes hours per pass, so daily/kernel iteration uses the `fast` part instead. It is built from the same sources and chat prompts and has about 15k tokens: 2x2048 wiki, 2x2048 code (C++ and Python), 2x1024 text (math and Chinese prose), 8 chat prompts (<=512 tokens each; rendered by the model's template without BF16 answer generation) and 4096 long (past NemoChonk's `index_topk=2048`). Its reference is recorded with `k=512` (the coarsening is negligible; the files are 4x smaller), and both llama.cpp's baseline and automoe score the same tokens.

```
python3 -I tools/kld/kld.py --model <family> fast [--gpus 0,1] [--kv-cache-type f16|q8_0]
python3 -I tools/kld/kld.py --model <family> automoe [parts...]
python3 -I tools/kld/kld.py --model <family> gate [SCORES_DIR] [--parts ...] [--record] [--update-baseline]
python3 -I tools/kld/kld.py --model <family> compare --gguf PATH [--ple PATH] [--parts ...] [--gpus ...]
```

- `fast`: builds/reuses the reference and llama.cpp baseline (`q4-fused` for qwen4/gemma4, `native-fused` for nemochonk), re-scores automoe (always overwrites unless `--resume`), and gates automatically against `tools/kld/baselines/<family>.json`.
- `automoe`: single-process multi-part scoring through `automoe_kld` (`Engine::prefill_logits` + `kld_score.cu`). Supports `--gpus` (TP=1/TP=2), `--kv-cache-type f16|q8_0`, vision splicing, and `AUTOMOE_KLD_CACHE_MIB`.
- `gate`: validates per-part mean/p99/same-top/PPL bounds and ratchets against `tools/kld/baselines/{qwen4,gemma4,nemochonk}.json`; exits 1 on failure. Pass `--record` or `--update-baseline` to refresh the baseline file.
- `compare`: scores an alternate GGUF (with optional `--ple`) against the reference over the selected parts and GPUs.

Full parts remain the release/nightly gate.

## Format

One part = a text header `<part>.txt` and a binary `<part>.bin`. Little-endian, no padding, no compression.

Header, one `key value` per line; the value is the rest of the line:

```
automoe-kld 1                       first line, the format version
part chat
n_vocab 248320
k 2048                              entries per record
record_bytes 16392                  8 + 8 * k
n_seq 40
model <path of the reference GGUF>
command <the kld command line, including llama.cpp's arguments>
env GGML_CUDA_DISABLE_FUSION=1      zero or more env lines: the CUDA variables set for the run
llama.cpp b12979-c59af87cb (commit c59af87cb)
seq <label> <n_tokens> <first> <gen> <offset>     one per sequence, in file order
```

- \`part\`: text part or \`vision\`.
- \`mmproj\`, \`mmproj_sha256\`: the projector of a vision reference. Its header is otherwise the same.
- \`seq\`: the label, token count, first scored position, first generated token, and the byte offset of the sequence.
  A vision sequence stores its ids with the image-pad id over the image cells, and \`first\` is the \`vision_end\`
  cell, so no image-pad position is scored. A \`media\` line follows the \`seq\` lines:
  \`media <label> <image_start> <n_image> <nx> <ny> <image_sha256> <image_path>\`, where the cells
  [\`image_start\`, \`image_start + n_image\`) hold the image embeddings and \`nx\` by \`ny\` is their merged grid.- `first`: the first position whose next-token distribution is recorded (0 for the whole corpus; 256 in `kcheck`, which follows llama-perplexity's chunks).
- `gen`: the index of the first generated token (chat transcripts and vision prompts: the prompt length), `n_tokens` when nothing was generated.
- `offset`: byte offset of the sequence in `<part>.bin`.

Binary, per sequence at `offset`:

```
int32 tokens[n_tokens]                       the token ids, prompt and generation, exactly as decoded
int32 positions[4 * n_tokens]                vision only, AoS (t, y, x, z) per cell
then n_tokens - 1 - first records, for positions p = first .. n_tokens - 2:
    int32 next                               tokens[p + 1], the actual next token
    int32 ids[k]                             the k most probable next tokens at p, most probable first
    float logp[k]                            their log-probabilities (natural log)
    float log_rest                           log of the probability of all other tokens (-inf if it is 0)
```

The top k are by logit with ties to the lower id. The log-probabilities come from a log-softmax over the full vocabulary in fp64 (`exp` in fp32, sums in fp64), stored as fp32. `log_rest` is summed directly over the tokens outside the top k, not as `1 - sum`.

Reading it takes a few lines: parse the `seq` lines, seek to `offset`, read `n_tokens` int32, then fixed-size records.

## Vision

12 prompts: the three open images of \`tools/fixtures/README.md\` x 4 questions each, labelled
\`vision.<image>.<kind>\` with the kinds \`describe\`, \`count\` (count objects or read text), \`spatial\` and \`reason\`
(short reasoning). The questions are in \`vision_prompts.json\`; \`vision-generate\` writes the prompt files
\`$AUTOMOE_TEST_DATA/kld/vision-prompts/vision-<image>-<kind>.json\` from them (the images come from
\`$AUTOMOE_TEST_VISION_IMAGES\`, filled by \`tools/fixtures/vision_fixtures.py fetch\`, and are identified by path and SHA-256).
Each JSON is the OpenAI request (\`messages\`, \`image\`, \`question\`) plus the rendered template \`prompt\`
(with one \`<__media__>\` marker), \`prompt_ids\` (image pads included), the grid, and a greedy 256-token answer
from the BF16 main + BF16 mmproj with thinking off. \`vision-generate\` fills the answer in place; \`vision-corpus\`
assembles \`corpus/vision.json\`.

\`\`\`
python3 -I tools/kld/kld.py vision-generate
python3 -I tools/kld/kld.py vision-corpus
python3 -I tools/kld/kld.py record vision            # BF16 main + BF16 mmproj, unfused
python3 -I tools/kld/kld.py score q4-vision-bf16     # and q4-vision-f16, q4-vision-q8_0
\`\`\`

The reference and every candidate run the prompt through mtmd: the text before the image is decoded at cells
0..p-1, the tower's rows at the M-RoPE positions \`(t=p, y=p+row, x=p+col, z=0)\` for the cell at \`(row, col)\`,
then \`vision_end\` and the text at \`p + max(nx, ny)\`. Record and score are teacher-forced over the same ids, so
the only difference between the engines is the forward pass. Positions come from the stored table, not from a
second implementation of the rule. \`--mmproj FILE\` is a kld option (before \`--\`); scoring a vision reference
requires it, and the image's SHA-256 and grid are checked before the tower runs.

\`\`\`
AUTOMOE_TEST_VISION_Q8_MMPROJ=<nokeepai mmproj-Q8_0.gguf> \\
python3 -I tools/kld/kld.py score q4-vision-q8_0
\`\`\`

The reference is one file (the token ids do not depend on the projector), so llama.cpp is scored on UD-Q4_K_XL +
the engram PLE + each mmproj, and automoe on the same three combinations; `tools/kld/kld.py gate` reads the
`mmproj` path from the score JSON to pick the same-quant llama.cpp mean from `tools/kld/baselines/<family>.json`.
## Score

`kld score --ref <prefix> --out <file.json> [--k K] -- <llama.cpp args>` decodes every sequence from an empty memory, teacher-forced, in slices of `n_batch` tokens, and compares the candidate's full distribution `q` at each recorded position with the record `p`:

```
KLD = sum_{i in top k} p_i (log p_i - log q_i)  +  p_rest (log p_rest - log q_rest)
p_rest = exp(log_rest),  q_rest = the candidate's probability of every token outside the same k ids
```

in fp64. This is the exact KL divergence between the two distributions coarsened to k + 1 outcomes, so it is a lower bound on the full KL. `--k K` (K below the file's k) uses only the first K entries and moves the rest into `p_rest`; `kcheck` uses it.

Per part, per sequence, and for chat transcripts per span (`prompt`: positions predicting a prompt token; `generated`: positions predicting a sampled token), the JSON has: positions, mean KLD and its standard error over positions (`kld_stderr`; it treats positions as independent, so it understates the uncertainty), median, p90, p99, p99.9, max, the same-top-token rate (candidate argmax = reference top 1), and the candidate's perplexity over positions that predict a non-generated token. Parts with sequences over 4096 tokens also get depth buckets by the position of the predicting token: 0-4k, 4-16k, 16-32k, 32-64k, 64-128k.

## Corpus

| part | sequences | tokens | content |
|---|---|---|---|
| `wiki` | 12 x 4096 | 49,152 | the start of the wikitext-2 test set (`wiki.test.raw`) |
| `code` | 24 x 4096 | 98,304 | whole files concatenated per language, each preceded by a comment with its path: C++ 4, Python 4, Rust 4, TypeScript 4, Go 4, shell 2, SQL 2 |
| `text` | 25 x 4096 | 102,400 | English prose 2, dialogue 2 (Hamlet, Plato), math as LaTeX 3, science 3, Chinese 3, Japanese 2, Russian 3, Hebrew 2, French 2, German 2, Spanish 1 |
| `chat` | 40 | 92,707 (4,511 prompt + 88,196 generated) | `prompts/*.json` rendered with the GGUF's chat template, reasoning on, plus BF16's sampled answer |
| `long` | 2 x 131072 | 262,144 | one prose document, one code repository |
| `vision` | 12 | 12 x (prompt + BF16 answer) | `vision_prompts.json`: 3 open images x 4 questions, images by path + SHA-256 |

Each sequence starts at the start of its text and the next sequence continues where it ended. Text from Project Gutenberg is cut between its `*** START OF` and `*** END OF` lines (the licence is not included); the LaTeX book between `\mainmatter` and `\backmatter`. Line ends are LF. Text is tokenized with `llama-tokenize --no-bos --no-parse-special` (BF16's vocabulary; the vocab has no BOS), so special-token text in a source stays plain text.

### Sources and licences

| part | label | source | licence |
|---|---|---|---|
| wiki | `wikitext` | WikiText-2 raw (Merity et al. 2016), `wikitext-2-raw/wiki.test.raw` from the ggml-org/ci copy | CC BY-SA 3.0 (kept out of the repo) |
| code | `cpp` | fmt 11.0.2, `include/fmt/*.h` | MIT |
| code | `python` | requests 2.32.3, `src/requests/*.py` | Apache-2.0 |
| code | `rust` | serde_json 1.0.128, `src/**/*.rs` | MIT OR Apache-2.0 |
| code | `ts` | zod 3.23.8, `src/*.ts`, `src/helpers/*.ts` | MIT |
| code | `go` | cobra 1.8.1, `*.go` | Apache-2.0 |
| code | `shell` | nvm 0.40.1, `nvm.sh`, `install.sh` | MIT |
| code | `sql-window`, `sql-join` | PostgreSQL 16.4 regression tests `window.sql`, `join.sql` | PostgreSQL License |
| text | `en-austen` | Austen, *Pride and Prejudice* (PG #1342) | public domain |
| text | `en-hamlet` | Shakespeare, *Hamlet* (PG #1524) | public domain |
| text | `en-plato` | Plato, *The Republic*, tr. Jowett (PG #1497) | public domain |
| text | `math-calculus` | Thompson, *Calculus Made Easy*, LaTeX source (PG #33283) | public domain |
| text | `sci-darwin` | Darwin, *On the Origin of Species* (PG #1228) | public domain |
| text | `sci-einstein` | Einstein, *Relativity: The Special and General Theory*, tr. Lawson (PG #30155) | public domain |
| text | `sci-faraday` | Faraday, *The Chemical History of a Candle* (PG #14474) | public domain |
| text | `zh-xiyouji` | Wu Cheng'en, 西遊記 (PG #23962) | public domain |
| text | `zh-luxun` | Lu Xun, 吶喊 (PG #27166) | public domain |
| text | `ja-kafu` | Nagai Kafū, あめりか物語 (PG #35327) | public domain |
| text | `ja-tanizaki` | Tanizaki Jun'ichirō, 刺靑 (PG #31617) | public domain |
| text | `ru-apostol` | Apostol, Московия в представлении иностранцев XVI-XVII в. (PG #30774), pre-1918 orthography | public domain |
| text | `ru-articles` | Женское международное движение: Сборник статей, 1920 (PG #37196), modern orthography | public domain |
| text | `he-erter` | Isaac Erter, הצופה לבית ישראל (PG #45252) | public domain |
| text | `he-gautier` | Gautier of Metz, צל העולם, Hebrew translation (PG #61024) | public domain |
| text | `fr-hugo` | Hugo, *Les Misérables*, tome I (PG #17489) | public domain |
| text | `fr-flaubert` | Flaubert, *Madame Bovary* (PG #14155) | public domain |
| text | `de-kafka` | Kafka, *Die Verwandlung* (PG #22367) | public domain |
| text | `de-goethe` | Goethe, *Faust I* (PG #2229) | public domain |
| text | `es-cervantes` | Cervantes, *Don Quijote* (PG #2000) | public domain |
| long | `prose` | Melville, *Moby-Dick* (PG #2701), the first 131,072 tokens | public domain |
| long | `code` | Lua 5.4.7, `src/*.h` then `src/*.c`, the first 131,072 tokens | MIT |
| chat | all | `prompts/*.json`, written for this corpus; the answers are BF16's | this repository |

PG = Project Gutenberg; its texts are public domain in the USA. Gutenberg has no Arabic book text, so the Arabic-or-Hebrew slot is Hebrew; Arabic appears in the chat prompts (`translate-ar-en`).

### Chat prompts

40 requests in the OpenAI format (`messages`, optional `tools`, optional `chat_template_kwargs`): coding 8 (C++, Python, Rust, TypeScript, Go, SQL, shell, CUDA), math 6, writing 6, translation 5, tool use 5 (tool definitions; one with a tool result in history), factual QA 5, multi-turn 5. 10 are written in a language other than English (Chinese, Japanese, German, Russian, Arabic, Spanish, French). Reasoning is on for all of them: the template's default effort (`high`) for 24, `reasoning_effort: low` for 16, so that more transcripts reach the answer within the 4096-token cap.

`generate` renders each request with llama-server's `/apply-template` (the GGUF's template), tokenizes it with `/tokenize` (`add_special`, `parse_special`), and sends the ids to `/completion` with `n_predict` 4096, temperature 1, top-k 20, top-p 0.95 (the GGUF's `general.sampling.*` values), min-p 0 and the other samplers off, seed 20, `return_tokens`. The stored sequence is the prompt ids followed by the sampled ids, including the end-of-turn token when the answer ended. The server command is in `corpus/chat/run.txt`.
