# Reference fixtures

Reference data from llama.cpp for the parity tests. The oracle is llama.cpp at commit `c59af87cb`, CUDA Release build in `$AUTOMOE_TEST_LLAMA_CPP/build`. The model is the reference file: `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (part 2 is never read) plus the engram PLE table `Qwen4-35B-A3B-engram-Q8_0.gguf_file`, loaded with `--ple`. Paths are in `docs/reference/qwen4-35b-a3b-ud-q4_k_xl.md`.

The data lives in `$AUTOMOE_TEST_DATA/fixtures/qwen4-35b-a3b-ud-q4_k_xl/` (default `$AUTOMOE_TEST_DATA` is `$AUTOMOE_TEST_DATA`), the KLD corpus in `$AUTOMOE_TEST_DATA/fixtures/corpus/`. `manifest.sha256` lists every file with its SHA-256; check with `cd $AUTOMOE_TEST_DATA && sha256sum -c <repo>/tools/fixtures/manifest.sha256`.

## Regenerating

```
python3 -I tools/fixtures/generate.py            # every step, then rewrites this model's manifest entries
python3 -I tools/fixtures/generate.py short      # one step; steps: build chat tokenizer short code long kld manifest
```

- `build` compiles `llama_dump.cpp` with `CMakeLists.txt` in this directory into `build/fixtures/` (git-ignored). It links the `.so` files of the llama.cpp build and is never part of the main build.
- The GPU steps (`short`, `code`, `long`, `kld`) run on GPU 0 (`CUDA_VISIBLE_DEVICES=0`) under `flock /tmp/automoe-gpu.lock`.
- Only `manifest` writes `manifest.sha256`. To check that a step reproduces its files, run the step, then `sha256sum -c --ignore-missing`.
- Environment: `AUTOMOE_TEST_DATA`, `AUTOMOE_TEST_LLAMA_CPP` (default `$AUTOMOE_TEST_LLAMA_CPP`), `AUTOMOE_TEST_MODEL_DIR` (the HF snapshot directory).
- The `.log` files hold timings and are left out of the manifest: `kld/perplexity.log` (the base run) and `kld/kld-unfused-vs-base.log` (the fusion-off KLD floor, see the Outcome).
- The `run.txt` files hold the absolute paths of `$AUTOMOE_TEST_DATA` and the model files, so they reproduce byte for byte only with the same locations.

Model settings shared by the dumps and the KLD run: `-ngl 99 -ot exps=CPU -fa on -fit off -t 8` (dense weights, KV and compute on the GPU; routed experts in RAM, which llama.cpp copies to the GPU per ubatch for batches of 32 tokens and more). The MTP block (`blk.40`) is never run: llama.cpp skips its tensors at load ("unused tensor") and builds only the trunk graph.

## Inputs (in the repo)

| file | what |
|---|---|
| `chats/*.json` | 8 OpenAI-style request bodies (messages, optional `tools` and `chat_template_kwargs`) for the chat template goldens. `system_user.json` is also the `short` dump prompt. |
| `prompts/code.txt` | a frozen copy of `src/gpu/device.cpp` (our own code), 1,835 tokens |
| `prompts/long.txt` | the start of *The Adventures of Sherlock Holmes* by Arthur Conan Doyle (public domain), Project Gutenberg eBook #1661 (`https://www.gutenberg.org/cache/epub/1661/pg1661.txt`, SHA-256 `922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0` when fetched on 2026-12-05). The Project Gutenberg header and licence are removed, line ends are LF, and it is cut at a paragraph end: 16,029 tokens. |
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

### KLD base logits: `kld/wiki-test-100x512.kld`

```
llama-perplexity <model settings> -c 512 -b 512 -ub 512 --chunks 100 -f $AUTOMOE_TEST_DATA/fixtures/corpus/wiki.test.raw \
    --kl-divergence-base kld/wiki-test-100x512.kld
```

The corpus is `wikitext-2-raw/wiki.test.raw` from `https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip` (zip SHA-256 `ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11`, pinned in `generate.py`; the zip is kept in `$AUTOMOE_TEST_DATA/downloads/`). WikiText is CC BY-SA, so it stays out of the repo. `kld/run.txt` has the command line; `kld/perplexity.log` the llama.cpp output, including the PPL.

The format is llama.cpp's (`tools/perplexity/perplexity.cpp`), little-endian:

```
char     magic[8] = "_logits_"
uint32   n_ctx                       512
int32    n_vocab                     248320
int32    n_chunk                     100
int32    tokens[n_chunk * n_ctx]     chunk c is tokens[c*n_ctx, (c+1)*n_ctx); no BOS is inserted (add_bos is false)
then for each chunk, n_ctx - 1 - n_ctx/2 = 255 records of nv = 2*((n_vocab + 1)/2) + 4 = 248324 uint16:
    float32  scale                   (the first 4 uint16)
    float32  min_log_prob
    uint16   q[n_vocab]              (padded to an even count)
```

Record `j` of chunk `c` holds the distribution computed at chunk position `n_ctx/2 + j` (256 + j), which predicts the token at position `257 + j`. Each chunk is decoded from an empty KV cache. Decode a record as `log p[i] = scale * q[i] + min_log_prob`. llama.cpp builds it from the logits: `max` and `min` over the vocab, `min` clamped to at least `max - 16`, `scale = (max - min) / 65535`, `min_log_prob = min - max - log(sum(exp(logit - max)))`, `q[i] = round((logit[i] - min) / scale)` where `logit[i] > min`, else 0. `llama-perplexity --kl-divergence` ignores entries with `log p <= -16`. File size: 20 + 204,800 + 100 x 255 x 496,648 = 12,664,728,820 B.

### Tokenizer goldens: `tokenizer/tokens_{special,plain}.txt`

`llama-tokenize -m <model> --stdin --no-escape --ids --log-disable` on each line of `tokenizer_corpus.txt`, without its `\n`. One line per corpus line: `line_index<TAB>ids`, ids space separated, nothing after the tab for an empty result.

- `tokens_special.txt`: default flags. Special tokens such as `<|im_start|>` are parsed, and a BOS would be added if the vocab asked for one (it doesn't).
- `tokens_plain.txt`: `--no-bos --no-parse-special`, so special-token text is tokenized as plain text.

### Chat template goldens: `chat/`

`llama-server -m <model> -dev none -ngl 0 -fit off --no-warmup -c 4096 -np 1` (CPU only, never runs the model; Jinja templates are on by default). For each `chats/<name>.json`:

- `<name>.prompt.txt`: the `prompt` returned by `POST /apply-template` with the JSON file as the body, UTF-8, no trailing newline added.
- `<name>.tokens.txt`: `POST /tokenize` of that prompt with `add_special: true, parse_special: true`, the way the server tokenizes a chat prompt; ids space separated on one line.

The template's switches (`enable_thinking`, `reasoning_effort`) are set through `chat_template_kwargs` in the request body. Coverage: system and user (`system_user`), multi-turn (`multi_turn`), a tool call and tool result (`tool_call`), reasoning on with a reasoning trace in history (`reasoning_on`), reasoning off (`reasoning_off`), a reasoning effort (`reasoning_low`), an empty system prompt (`empty_system`), and a developer role with text content parts and non-ASCII text (`content_parts`).
