# Reference fixtures

Reference data from llama.cpp for the parity tests. The end-to-end KLD reference is not here: it is the BF16 top-K reference in `tools/kld/`, which replaced this directory's full-logit KLD base. The oracle is llama.cpp at commit `c59af87cb`, CUDA Release build in `$AUTOMOE_TEST_LLAMA_CPP/build`. The model is the reference file: `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (part 2 is never read) plus the engram PLE table `Qwen4-35B-A3B-engram-Q8_0.gguf_file`, loaded with `--ple`. Paths are in `docs/reference/qwen4-35b-a3b-ud-q4_k_xl.md`.

The data lives in `$AUTOMOE_TEST_DATA/fixtures/qwen4-35b-a3b-ud-q4_k_xl/` (default `$AUTOMOE_TEST_DATA` is `.temp-data/` at the repo root). `manifest.sha256` lists every file with its SHA-256; check with `cd $AUTOMOE_TEST_DATA && sha256sum -c <repo>/tools/fixtures/manifest.sha256`.

## Regenerating

```
python3 -I tools/fixtures/generate.py            # qwen4: every step, then rewrites this model's manifest entries
python3 -I tools/fixtures/generate.py short      # one step; steps: build chat tokenizer parser short code long manifest
python3 -I tools/fixtures/generate.py --model gemma4 [step ...]
```

- `--model qwen4` (default) runs the steps above unchanged. `--model gemma4` dispatches to the standalone Gemma scripts (`gemma4_model_fixtures.py` and `gemma4_text_fixtures.py`, described below) and has the steps `build prompts tokenizer chat parser short code long greedy cases manifest`; both scripts still work standalone. `manifest` rewrites both Gemma manifests (`gemma4_model_manifest.sha256`, `gemma4_text_manifest.sha256`).
- `build` compiles `llama_dump.cpp` and `parse_oracle.cpp` with `CMakeLists.txt` in this directory into `build/fixtures/` (git-ignored). They link the `.so` files of the llama.cpp build and are never part of the main build.
- `parse_oracle MODEL.gguf < requests.jsonl` runs llama.cpp's chat output parser (as llama-server sets it up for the model's template, vocabulary only) on arbitrary text: one `{"text", "enable_thinking", "partial", "tools", "tool_choice"}` object per line in, one `{"message"}` or `{"error"}` per line out. It checked the hand-written parser cases of `text_unit` and the prefix and fuzz comparisons of ; it writes no fixture.
- The GPU steps (`parser`, `short`, `code`, `long`) run on GPU 0 (`CUDA_VISIBLE_DEVICES=0`) under `flock /tmp/automoe-gpu.lock`.
- Only `manifest` writes `manifest.sha256`. To check that a step reproduces its files, run the step, then `sha256sum -c --ignore-missing`.
- Environment (see `.env.example`): `AUTOMOE_TEST_DATA`, `AUTOMOE_TEST_LLAMA_CPP`, and `AUTOMOE_TEST_MODEL_DIR` (qwen4) or `AUTOMOE_TEST_GEMMA4_DIR` (gemma4).
- The `run.txt` files hold the absolute paths of `$AUTOMOE_TEST_DATA` and the model files, so they reproduce byte for byte only with the same locations.

Model settings of the dumps: `-ngl 99 -ot exps=CPU -fa on -fit off -t 8` (dense weights, KV and compute on the GPU; routed experts in RAM, which llama.cpp copies to the GPU per ubatch for batches of 32 tokens and more). The MTP block (`blk.40`) is never run: llama.cpp skips its tensors at load ("unused tensor") and builds only the trunk graph.

## Inputs (in the repo)

| file | what |
|---|---|
| `chats/*.json` | 8 OpenAI-style request bodies (messages, optional `tools` and `chat_template_kwargs`) for the chat template goldens. `system_user.json` is also the `short` dump prompt. |
| `parser_chats/*.json` | 8 request bodies for the parser oracle: reasoning on, off and low effort; a single tool call, two parallel calls, a call after reasoning, typed parameters (integer, boolean, object) and a multi-line string parameter. |
| `prompts/code.txt` | a frozen copy of `src/gpu/device.cpp` (our own code), 1,835 tokens |
| `prompts/long.txt` | the start of *The Adventures of Sherlock Holmes* by Arthur Conan Doyle (public domain), Project Gutenberg eBook #1661 (`https://www.gutenberg.org/cache/epub/1661/pg1661.txt`, SHA-256 `922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0` when fetched on 2026-12-05). The Project Gutenberg header and licence are removed, line ends are LF, and it is cut at a paragraph end: 16,029 tokens. |
| `prompts/dflash_chat.txt` | the rendered `system_user` chat prompt (the `chat/system_user.prompt.txt` golden), frozen for the DFlash2 `short` dump: 54 tokens. |
| `prompts/dflash_8k.txt` | the largest paragraph prefix of `long.txt` under 8,000 tokens: 32,605 bytes, 7,955 tokens, LF. Used by the DFlash2 `8k` dump. |
| `tokenizer_corpus.txt` | 291 lines: ASCII prose, contractions, numbers, whitespace (tabs, NBSP, ideographic and zero-width spaces, `\r`, `\v`, `\f`, U+2028 inside lines, an empty line), code, CJK, emoji (ZWJ, flags, skin tones, keycaps), combining marks, other scripts, RTL with bidi controls, control characters, special tokens and near misses, long repeats. Lines are split on `\n` only. |

## Fixtures

### Activation dumps: `dump/{short,code,long}/`

Written by `llama_dump`, which installs a `cb_eval` callback and decodes one prompt into a fresh context.

| dump | prompt | tensors | rows | size |
|---|---|---|---|---|
| `short` | `chat/system_user.prompt.txt`, 54 tokens | every node named by `cb()`: 2,282 tensors, all layers, plus `model.input_embed`, `hc_init`, `ple_embd`, `h_nextn`, `result_norm`, `result_output` (logits for every position) | all | 1.70 GB |
| `code` | `prompts/code.txt`, 1,835 tokens | `layer_inp`, `attn_output`, `linear_attn_out`, `ffn_out`, `l_last` of every layer, `result_output` | first 64 and last 64 positions (all rows would be 105.2 MB per QSA layer, 135.3 MB per GDN layer); logits for the last 64 | 420 MB |
| `long` | `prompts/long.txt`, 16,029 tokens | `l_last` of every layer, `result_output` | first 64 and last 64 positions; logits for the last 64 | 231 MB |

Files in each directory:

- `tensors.bin`: the tensors back to back, raw little-endian 4-byte values, no padding. Each tensor is contiguous in ggml order (`ne0` fastest). F16 and BF16 nodes are converted to f32; I32 nodes (`ffn_moe_topk`, `ffn_moe_argsort`, `indexer_top_k`) are stored as int32.
- `index.txt`: two `#` header lines (the column names and `# n_tokens N`), then one line per tensor, space separated:
  `name type ne0 ne1 ne2 ne3 offset rows`
  - `type` is `f32` or `i32`; the shape is the dumped one; `offset` is the byte offset in `tensors.bin`.
  - `rows` is `all`, or the token positions held along the outermost axis with `ne > 1`, as inclusive ranges (`0-63,1771-1834`). For `result_output` that axis holds the positions that have logits.
- `tokens.txt`: the prompt token ids, space separated (tokenized with special-token parsing, no BOS: the vocab has `add_bos_token = false`).
- `run.txt`: the exact command line, llama.cpp build, `n_ctx`, `n_batch`, `n_ubatch`, the ubatches the prompt was decoded in, flash attention, threads, devices, and the trunk and MTP layer counts. No timings, so it is reproducible too.

Names are llama.cpp's: `name-il` for layer `il`, `name` for global nodes. When a name labels more than one node in a graph, later ones get `#1`, `#2`: the HC mixer before the FFN is `hc_norm-il#1` (`hc_gate`, `hc_mixed`, `hc_inject` likewise), the attention one has no suffix; `Kcur-il` is the K projection and `Kcur-il#1` the K after norm and RoPE (`Vcur` likewise); `conv_state_at-1#1` is the PLE conv history. A few names mean different things by layer kind: on GDN layers `attn_output-il` is the gated delta rule output `[128, 32, T]` (from `delta-net-base.cpp`) and `linear_attn_out-il` the layer's token-mixer output; on QSA layers `attn_output-il` is the token-mixer output. `layer_inp-il` is the mean over the 4 HC streams of the residual entering layer `il`; llama.cpp builds it only on request (`llama_set_embeddings_layer_inp`), so it is in `short` and `code` only.

Settings:

- `short` and `code`: `-c 4096 -b 4096 -ub 4096`, one ubatch.
- `long`: `-c 16384 -b 8192 -ub 8192`, two ubatches (`0-8191 8192-16028`), each its own `llama_process` call. A 16,384-token ubatch needs a 17.3 GB compute buffer on top of the weights and does not fit one 20 GB GPU. The dumper concatenates the rows of each tensor across ubatches.
- The context exports the unmasked nextn hidden state (`llama_set_embeddings_nextn(ctx, true, false)`). Otherwise llama.cpp crops the last layer to the rows that have logits, and `l_last-39` would lose rows.
- The callback makes the scheduler stop after every dumped node to read it. That disables CUDA graphs and any op fusion across a dumped node, so `short` values come from the unfused path.

### Tokenizer goldens: `tokenizer/tokens_{special,plain}.txt`

`llama-tokenize -m <model> --stdin --no-escape --ids --log-disable` on each line of `tokenizer_corpus.txt`, without its `\n`. One line per corpus line: `line_index<TAB>ids`, ids space separated, nothing after the tab for an empty result.

- `tokens_special.txt`: default flags. Special tokens such as `<|im_start|>` are parsed, and a BOS would be added if the vocab asked for one (it doesn't).
- `tokens_plain.txt`: `--no-bos --no-parse-special`, so special-token text is tokenized as plain text.

### Chat template goldens: `chat/`

`llama-server -m <model> -dev none -ngl 0 -fit off --no-warmup -c 4096 -np 1` (CPU only, never runs the model; Jinja templates are on by default). For each `chats/<name>.json`:

- `<name>.prompt.txt`: the `prompt` returned by `POST /apply-template` with the JSON file as the body, UTF-8, no trailing newline added.
- `<name>.tokens.txt`: `POST /tokenize` of that prompt with `add_special: true, parse_special: true`, the way the server tokenizes a chat prompt; ids space separated on one line.

The template's switches (`enable_thinking`, `reasoning_effort`) are set through `chat_template_kwargs` in the request body. Coverage: system and user (`system_user`), multi-turn (`multi_turn`), a tool call and tool result (`tool_call`), reasoning on with a reasoning trace in history (`reasoning_on`), reasoning off (`reasoning_off`), a reasoning effort (`reasoning_low`), an empty system prompt (`empty_system`), and a developer role with text content parts and non-ASCII text (`content_parts`).

### Parser oracle: `parser/`

`llama-server` on the GPU (`-c 16384 -fa on -t 8 -np 1 -fit off -ngl 99 -cmoe --moe-cache-mib 9000 -ub 1024 -lv 10`, the lock held by the script itself so no server outlives it). For each `parser_chats/<name>.json`, `POST /v1/chat/completions` with `temperature: 0`, `max_tokens: 1024`, `stream: false`, then the same with `reasoning_format: "none"`. `<name>.json` holds:

- `request`: the body sent; `raw`: the generated text before parsing (`__verbose.content`, which `-lv 10` adds); `message`, `finish_reason`, `usage`: llama-server's parsed reply.
- `repeat_raw_equal`: whether the second request generated the same text (it did for all eight); `none_message`: its message. `reasoning_format: "none"` still extracts tool calls in this llama.cpp, so the raw text comes from `__verbose`, not from that message's `content`.

`text_parity` parses each `raw` with `parse_qwen_output` and compares reasoning, content, tool names and arguments (as JSON values; ids are random per run, so these files never reproduce byte for byte). `server.log` is the server's log and is not in the manifest.

## Vision fixtures: `vision/`

Reference data for the Qwen4-35B-A3B vision tower from the same pinned llama.cpp, whose mtmd library
does the preprocessing and the tower. Three projectors (`mmproj-BF16`, `mmproj-F16`, `mmproj-Q8_0`) x three open
images: 9 directories under `$AUTOMOE_TEST_DATA/vision/<mmproj>/<image>/`. `docs/reference/qwen4-35b-a3b-vision.md`
has the projector inventory, the image -> target size -> token table, the activation names and the implementation
notes; `tools/fixtures/vision_manifest.sha256` has the hashes.

Each directory holds `tensors.bin`/`index.txt` (the `llama_dump` format above, f32, `rows` is `all`), `tokens.txt`,
`positions.txt` (text tokens and image rows with their M-RoPE positions), `prompt.txt` (the chat-templated prompt,
marker still in place), `manifest.txt` (image hash, source/target size, grid, token counts, mmproj hash, commit) and
`run.txt` (exact command). The default tensors are `inp_raw`, `patch_bias`, `inp_pos_emb`, `layer_out-0..26`,
`norm_b-27`, `ffn_up_b`, `ffn_down`, `image_embd` and `result_output`; `--names REGEX` dumps more graph nodes.

### Images

Wikimedia Commons originals, downloaded by `vision_fixtures.py fetch` into `$AUTOMOE_TEST_VISION_IMAGES` under the
file names below and checked against the SHA-256 (also in `IMAGES` in `vision_fixtures.py`). The files are not in
the repository. Fetched on 2026-12-16.

| stem / file | what it covers | pixels, format | source | author | licence | SHA-256 |
|---|---|---|---|---|---|---|
| `san_juan_valley` / `.jpg` | a landscape photo over the max-pixel clamp: 2496x1664 target, 78x52 grid, 4,056 tokens | 4288x2848 progressive RGB JPEG | [File:San_Juan_Valley.jpg](https://commons.wikimedia.org/wiki/File:San_Juan_Valley.jpg) | Wilfredo Rodríguez (Wilfredor), own work | CC0 1.0 | `9f0f4043dc944bdb2a32dd6bc86894516ecbe1339b9d21c4568c2f91b199c9fe` |
| `tornado_count_2019` / `.png` | a chart with readable text, 1.61:1: 1120x704, 35x22, 770 tokens | 1130x700 RGBA PNG | [File:2019_Tornado_count.png](https://commons.wikimedia.org/wiki/File:2019_Tornado_count.png) | NOAA Storm Prediction Center | public domain (PD-USGov-NOAA) | `146145ef8cb765da99d98135ffa233f14699fe9916beec1d536f78ed51b41d94` |
| `kinsey_mess_hall` / `.jpg` | a small, near-square photo: 768x608, 24x19, 456 tokens | 768x619 greyscale JPEG | [File:Mess hall crew, Turvey Brothers Logging Company, Tenino, ca 1930 (KINSEY 706).jpg](https://commons.wikimedia.org/wiki/File:Mess_hall_crew,_Turvey_Brothers_Logging_Company,_Tenino,_ca_1930_(KINSEY_706).jpg) | Clark Kinsey, ca. 1930 (University of Washington Libraries) | public domain (PD-US-expired) | `a0284df30c7f26b85703b5f3dd26f566baf22e5d750f5f6850cc159e6a7ebf9b` |

### Regenerating

```
python3 -I tools/fixtures/vision_fixtures.py              # fetch, build, run all 9, manifest, doc
python3 -I tools/fixtures/vision_fixtures.py fetch        # only download and check the images
python3 -I tools/fixtures/vision_fixtures.py run mmproj-F16/san_juan_valley
```

- `fetch` downloads each missing image with a generic User-Agent and checks every image's SHA-256; a mismatch
  stops it (delete the file to download it again).

- `build` compiles `vision_dump.cpp` into `build/fixtures/` (git-ignored). It links the llama.cpp build's
  `libmtmd.so`, `libllama-common.so`, `libllama.so` and `libggml*.so`; the pinned build already has them
  (`cmake --build $AUTOMOE_TEST_LLAMA_CPP/build --target mtmd llama` on a fresh checkout).
- `run` runs on GPU 0 under `flock /tmp/automoe-gpu.lock` with `GGML_CUDA_DISABLE_FUSION=1`; an argument filters the
  pairs. It removes each output directory first and checks the image token count against the plan.
- `manifest` rewrites `vision_manifest.sha256`; check with
  `cd $AUTOMOE_TEST_DATA && sha256sum -c --ignore-missing <repo>/tools/fixtures/vision_manifest.sha256`.
- `doc` rewrites the generated part of `docs/reference/qwen4-35b-a3b-vision.md` (`tools/vision_inventory.py`).
- Environment: `AUTOMOE_TEST_VISION_Q8_MMPROJ` points at the nokeepai Q8_0 projector and
  `AUTOMOE_TEST_VISION_IMAGES` at the image directory (see `.env.example`).

## DFlash2 fixtures: `dflash/`

Reference data for the DFlash2 draft parity tests from the same pinned llama.cpp, whose
`common/speculative.cpp` DFlash2 driver runs the draft. Two draft quants from the unsloth snapshot's `MTP/` directory
(`dflash-Qwen4-35B-A3B-Q8_0.gguf`, `dflash-Qwen4-35B-A3B-Q4_K_M.gguf`) x three prompts: `short` (a rendered chat
prompt, 54 tokens), `2k` (`prompts/code.txt`, 1,835 tokens) and `8k` (`prompts/dflash_8k.txt`, 7,955 tokens, the
largest paragraph prefix of `long.txt` under 8,000 tokens). Six directories under `$AUTOMOE_TEST_DATA/dflash/<quant>/<prompt>/`.
`docs/reference/dflash2-qwen4-35b-a3b.md` has the GGUF inventory, the `dflash.*` configuration and the proposals;
`tools/fixtures/dflash_manifest.sha256` has the hashes.

The target is the reference UD-Q4_K_XL split set (both shards are read) with the **BF16** engram PLE table, the
reference configuration for the DFlash2 taps. The dumper is the public speculative path: after every target ubatch,
`common_speculative_process()` gathers the five target layer inputs and injects them into the draft KV ring; then
`common_speculative_draft()` runs one `[anchor, MASK x 7]` block at positions `n_tokens .. n_tokens + 7` and walks
the selector lattice. `LLAMA_DFLASH_DEV=0` selects the host feature path (the one that keeps
`llama_get_embeddings_layer_inp()` readable); `GGML_CUDA_DISABLE_FUSION=1` keeps the dumped nodes unfused.

Each directory holds `tensors.bin`/`index.txt` (the `llama_dump` format, f32, names below), `tokens.txt`,
`prompt.txt`, `proposals.txt`, `models.txt` (SHA-256 of the target shards, the engram, the draft and the prompt) and
`run.txt` (exact command and configuration). The dumped names are:

- `layer_inp-{20,24,28,32,36}`, all prompt rows: the fp32 mean over the 4 HC streams of the residual entering that
  block, written by `qwen4exp` before the block's PLE call and HC mix (`src/models/qwen4exp.cpp:508-511`). These are
  exactly the rows `inp_target_features` is built from, in `dflash.target_layers` order.
- `inp_target_features` [10240, T]: the injection input, `layer_inp` rows concatenated in tap order.
- `inp_g_embeddings` [2048, T]: `RMSNorm(fc * inp_target_features)`, the encoder output.
- `Kcur_injected-<0..4>` [128, 2, T], `Vcur_injected-<0..4>`: the K/V written into the draft ring, K after the
  per-head RMSNorm and RoPE at the absolute positions, V after the projection (no norm).
- The block, 8 rows at `n_tokens..n_tokens+7`: `inp_noise_embd`, then per draft layer `noise_norm`,
  `attn_conv_in`, `Qcur`, `Kcur`, `Vcur`, `attn_conv_out`, `ffn_inp`, `ffn_norm`, `ffn_conv_in`, `ffn_out`,
  `ffn_conv_out`, `l_out`; then `result_norm`, `result_output` (target head logits) and `dflash2_lattice`.
  `attn_conv_in`/`ffn_conv_in` are the **outputs** of the side-0 dynamic conv (the QKV/FFN inputs); `*_conv_out`
  are the side-1 outputs before the residual. `Qcur`/`Kcur` are after the per-head norms and RoPE.
- `dflash2_lattice` [2048, 8]: row 0 is zero padding; row `p` holds the 16 candidate ids (as f32) followed by the
  16x16 selector scores at `[16 + pred*16 + succ]`, then zeros. Each row's candidates are **sorted by token id**
  and the score block is permuted to match: llama.cpp's `ggml_top_k` leaves candidates unordered and their order
  varies between runs, and sorting makes the dump reproducible. The greedy proposal of a position is unchanged.
  `proposals.txt` holds the seven proposal ids, each position's predecessor index (in the sorted order), the
  softmax q over the 16 candidates at temperature 1 and the `q_max` the `p_min` gate reads.

### Regenerating

```
python3 -I tools/fixtures/dflash_fixtures.py                 # build, run all 6, manifest, doc
python3 -I tools/fixtures/dflash_fixtures.py run q8_0/short  # one pair
```

- `build` compiles `dflash_dump.cpp` into `build/fixtures/` (git-ignored); it links `libllama-common.so`,
  `libllama.so` and `libggml*.so` and is never part of the main build.
- `run` runs on GPU 0 under `flock /tmp/automoe-gpu.lock` with `CUDA_VISIBLE_DEVICES=0`,
  `GGML_CUDA_DISABLE_FUSION=1` and `LLAMA_DFLASH_DEV=0`. It removes each output directory first, checks the required
  tensor names and the seven proposals, and writes `models.txt`.
- `manifest` rewrites `dflash_manifest.sha256`; check with
  `cd $AUTOMOE_TEST_DATA && sha256sum -c --ignore-missing <repo>/tools/fixtures/dflash_manifest.sha256`.
- `doc` rewrites the generated part of `docs/reference/dflash2-qwen4-35b-a3b.md` (`tools/dflash_inventory.py`).
- The fixtures reproduce byte for byte (the lattice is canonicalized): rerunning a pair and
  `sha256sum -c --ignore-missing` passes. `run.txt` and `models.txt` hold absolute paths, so they match only on the
  same checkout and snapshot.

## Gemma 4 model fixtures

`gemma4_model_fixtures.py` (steps `build prompts short code long greedy manifest`; also reachable as `generate.py --model gemma4` with the combined steps) writes the model parity inputs under `$AUTOMOE_TEST_DATA/fixtures/gemma4-26b-a4b-it-ud-q4_k_xl/` (shared with the text fixtures below) from `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` in `$AUTOMOE_TEST_GEMMA4_DIR`: `prompts/` (rendered chat prompts and BOS-tokenized ids), `dump/{short,code,long}` (llama_dump activations, fusion off, `-ub 512`) and `greedy/` (llama-server greedy generations with per-step top-2 log-probabilities). `gemma4_model_manifest.sha256` lists its files (`prompts/`, `dump/`, `greedy/`). The `greedy` step holds `/tmp/automoe-gpu.lock` itself; do not wrap it in `flock`. `dump/long` is 7,909 tokens (past the 1,024-cell window, global and sliding layers) with per-layer outputs at both ends; `greedy/long_8k` is the same prompt.

The model files are chaotic under q8_1 activation rounding at this quant: llama.cpp against itself (fusion on/off or `-ub 16` vs `-ub 512`) shows KLD medians up to 0.10, l_out deviations up to 0.3 and greedy divergences at top-2 log-probability margins up to 0.56 (short prompts) and 1.755 (8k context). The parity tests' bounds are set from those measurements; at every divergence observed ours is llama.cpp's second choice.

## Gemma 4 text fixtures

`gemma4_text_fixtures.py` (steps `build tokenizer chat parser cases manifest`; also reachable through `generate.py --model gemma4`) writes `$AUTOMOE_TEST_DATA/fixtures/gemma4-26b-a4b-it-ud-q4_k_xl/` from `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` in `$AUTOMOE_TEST_GEMMA4_DIR`; `gemma4_text_manifest.sha256` lists the files (the `parser/` real generations are not in it, as for Qwen). It runs its own `flock` for the `chat` and `parser` steps, so do not wrap those in `flock`.

- `tokenizer/`: `llama-tokenize` ids for `tokenizer_corpus.txt` (`tokens_special.txt` with the forced BOS, `tokens_plain.txt` with `--no-bos --no-parse-special`) and `newlines.json`, runs of newlines (a corpus line holds none).
- `chat/`: `/apply-template` and `/tokenize` for `chats/` and `chats_gemma4/` (nested tool schemas, parallel calls and results, a tool result that closes its turn with thinking on and off, reasoning in history and `preserve_thinking`, content parts). llama-server drops the template's leading `<bos>` because the tokenizer adds it; so does `ChatTemplate`. Two inputs are left out: a last assistant message (llama-server continues it, a server feature) and a last assistant message with tool calls (HTTP 400).
- `parser/`: real greedy generations for `parser_chats/` on the GPU.
- `cases/prefixes.jsonl`: `parse_oracle` on every prefix of the texts in `gemma4_parser_cases.json` (reasoning, content, single and parallel calls, string/number/boolean/null/nested/array arguments, quoted keys, schemas with `$ref`/`anyOf`, wrong order, unknown keys and tools), thinking on and off, partial and final. The one left-out deviation is described in the script.


## NemoChonk fixtures

The NemoChonk Nano fixtures come from `$AUTOMOE_TEST_NEMOCHONK_DIR/NemoChonk.2026.Nano.95BA7B.MXFP4-MiSTRAL.gguf` (the
native BF16/F16 dense + packed MXFP4 GGUF; optional `mmproj-*.gguf` and `mtp-*.gguf` companions) and live under
`$AUTOMOE_TEST_DATA/fixtures/nemochonk-nano/`. They are split into three scripts (also reachable through
`generate.py --model nemochonk` with combined steps `build prompts tokenizer chat parser short code long greedy vision
cases manifest`):

- `nemochonk_text_fixtures.py` (steps `build tokenizer chat parser cases manifest`; manifest
  `nemochonk_text_manifest.sha256`):
  - `tokenizer/`: `llama-tokenize` ids for `tokenizer_corpus.txt` (`tokens_special.txt` with the tokenizer's BOS and
    special parsing, `tokens_plain.txt` with `--no-bos --no-parse-special`) and `newlines.json` for runs of newlines.
  - `chat/`: `/apply-template` and `/tokenize` for `chats_nemochonk/` (v15 template: system messages, multi-turn,
    tool calls and parallel tool results, reasoning in history, `reasoning_effort` low/high/max/default and via
    `chat_template_kwargs`, text content parts, empty system). Image content is rendered through
    `<__media__>`/`[IMG]` in the vision fixtures and server e2e path (llama-server `/apply-template` refuses
    `image_url` parts without a loaded projector).
  - `parser/`: real greedy generations for `parser_chats/` on the GPU with the raw `__verbose.content`, parsed
    llama-server message, prompt, finish reason and usage. Not in the manifest.
  - `cases/prefixes.jsonl`: `parse_oracle` on every prefix of `nemochonk_parser_cases.json` (reasoning, content,
    single/parallel/tool-after-reasoning calls, nested arguments, malformed/argument-less cases, no tools). The kept
    cases exclude documented llama.cpp Ministral3 vs Mistral-reference divergences: stray `[/THINK]` and content before
    `[THINK]`, malformed/argument-less call forms, and reasoning trailing-whitespace handling. The parser follows the
    Mistral reference where they differ.
- `nemochonk_model_fixtures.py` (steps `build prompts short code long greedy manifest`; manifest
  `nemochonk_model_manifest.sha256`): `prompts/` (rendered chat prompt and 20 greedy prompts), `dump/{short,code,long}`
  from `llama_dump` with `-ngl 99 -ot exps=CPU -fa on -fit off -t 8` and `GGML_CUDA_DISABLE_FUSION=1` (`attn_norm`,
  `l_out` per layer, `indexer_score`/`indexer_top_k`, `result_norm`, `result_output`; `code` and `long` keep first/last
  64 token rows and last-64 logits; `long` uses `prompts/dflash_8k.txt` past the top-2048 boundary), and `greedy/` with
  per-step top-2 log-probabilities like the Gemma fixtures.
- `nemochonk_vision_fixtures.py` (steps `fetch build run manifest`; manifest `nemochonk_vision_manifest.sha256`):
  `vision/<mmproj>/<image>/` for each `mmproj-*.gguf` x the three open images, using `vision_dump` with
  `GGML_CUDA_DISABLE_FUSION=1`. Pixtral `image_embd` keeps the row-break embeddings in the image chunk; the fixtures'
  `inp_raw`/`image_embd` and target size feed `nemochonk_vision_parity`. The manifest grid is 0x0 for non-M-RoPE
  Pixtral; the grid is `target_size / (patch * spatial_merge)` from the mmproj config.

NemoChonk fixtures need `AUTOMOE_TEST_NEMOCHONK_DIR`; the vision script also needs `AUTOMOE_TEST_VISION_IMAGES` (the
same images as the Qwen vision fixtures).
