# Benchmarks

The three measures that define "faster than Strata": decode vs context depth, 16k prefill, agent turns. Every script talks to an OpenAI-compatible `/v1/chat/completions` endpoint with streaming, so automoe, llama.cpp and Strata are measured the same way. Standard library only; run with `python3 -I`. The baselines and the exact server commands are in `docs/reference/baselines.md`.

## Running

The preferred entry point is `run.py`, which manages the server lifecycle and GPU lock via `tools/server_harness.py` and optionally diffs against a baseline JSONL (exiting 1 on any >3% regression):

```
python3 -I tools/bench/run.py --model <family> [--profile quick|full] [--benches decode,prefill,agent] [--gpus 0,1] [--out FILE.jsonl] [--compare BASELINE.jsonl]
```

To run the scripts directly against an already-running server, check `nvidia-smi` that nothing else uses the GPUs, then run under the GPU lock:

```
flock /tmp/automoe-gpu.lock python3 -I tools/bench/decode_depth.py <common args>
flock /tmp/automoe-gpu.lock python3 -I tools/bench/prefill.py <common args>
flock /tmp/automoe-gpu.lock python3 -I tools/bench/agent_turns.py <common args>
```

Common arguments (all scripts):

| argument | meaning |
|---|---|
| `--url` | server base URL (default `http://127.0.0.1:8080`) |
| `--server` | server name, e.g. `llama.cpp`, `strata`, `automoe` |
| `--server-version` | its commit or version; defaults to `build_info` from `/props` when the server has it |
| `--model-file` | the model file(s) the server runs |
| `--server-cmd` | the command line the server was started with, environment included |
| `--gpus` | how many GPUs the server uses |
| `--out` | JSONL file the records are appended to (large result sets go in `$AUTOMOE_TEST_DATA/bench/`) |
| `--repeat` | timed runs per measurement (default 3) |
| `--model` | model family whose prompt offsets to use: `qwen4` (default), `gemma4` or `nemochonk`; selects `prompts/offsets.json`, `prompts/offsets_gemma4.json` or `prompts/offsets_nemochonk.json` |

Every request is a streamed chat completion at temperature 0 with `chat_template_kwargs: {"enable_thinking": false}` and `stream_options: {"include_usage": true}`; a server that sends no `usage` is an error, since the token counts come from it. Speed doesn't depend on whether the model thinks, and replies without a reasoning part are shorter to read in the records.

| script | what it does | extra arguments |
|---|---|---|
| `decode_depth.py` | For each depth (0, 4k, 16k, 32k, 64k, 128k, 256k): a prompt of depth - 512 corpus tokens, so the context ends at the depth and a server whose context is exactly that long can run it. One untimed request warms the prefix cache and decode path (`--warmup-tokens 16` by default), then `--repeat` timed requests with the same prompt. Each generates 1024 tokens with `ignore_eos`. The rate is `(tokens - 1) / (last arrival - first arrival)`. A depth the server refuses is recorded with the error and the deeper ones are skipped. | `--depths`, `--tokens`, `--warmup-tokens` |
| `prefill.py` | Prompts of 1k, 4k and 16k corpus tokens, each starting with a unique line so no prefix cache can serve them, one generated token. TTFT and prompt tokens / TTFT. One untimed request per size first. | `--sizes` |
| `agent_turns.py` | A 20-turn agent session: system prompt (`prompts/agent_system.txt`), a user task, then per turn a scripted assistant message with a `read_file` tool call, the tool result (50-2,000 corpus tokens, lengths and positions from `--seed`), and a reply of up to 128 tokens with `ignore_eos`. The history holds the scripted messages, not the replies, so every server reads the same prompts whatever it generates; each turn re-reads from the end of the previous prompt, as when an agent client re-renders a tool call. TTFT and decode rate per turn, wall time per session. Each session has a unique first line, so sessions share no cached prefix; one untimed session runs first. | `--turns`, `--seed`, `--reply-tokens` |

Each script prints the median and the spread (`(max - min) / median`) of its repeats.

Decode and prefill repeats send the same prompt, so they get the same text back and agree closely, unless the server drafts speculatively and its acceptance varies from run to run. Agent sessions read identical prompts apart from the unique first line, which changes the replies a little. With the scripted history, llama.cpp's sessions agree within 0.3-1.7% in wall time and decode rate, and two runs of the script within 0.4%. Compare agent numbers by their medians over sessions, and check them against a second run of the script.

`ignore_eos` is sent everywhere, but not every server honours it (Strata's chat endpoint doesn't): check `completion_tokens` before comparing wall times.

## Records

One JSON object per line and per request (plus a `turn: "total"` line per agent session):

- what ran: `bench`, `server`, `server_version`, `model_file`, `model_id` (from `/v1/models`), `model_family` (`--model`), `server_cmd`, `gpus`, `url`, `session_started`, `time` (UTC);
- the measurement: `depth` / `size` / `session` and `turn`, `run` (`warmup`, `error` or the repeat index), `prompt_tokens`, `cached_tokens` (`usage.prompt_tokens_details.cached_tokens`, the prompt tokens a prefix cache served; null when the server doesn't send it) and `completion_tokens` (from the server's `usage`), `stream_chunks` (SSE chunks that carried text; equal to `completion_tokens` when the server streams one token per chunk), `ttft_s`, `decode_tps`, `prefill_tps`, `wall_s`, `finish_reason`;
- `server_timings`: the server's own `timings` block when it sends one (llama.cpp does), for cross-checking.

## Prompts

- `prompts/corpus.txt`: *The Adventures of Sherlock Holmes* (Project Gutenberg #1661, SHA-256 `922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0`) followed by *Pride and Prejudice* (#1342, SHA-256 `3f6bb9d6f78e0293b56acd4714dd68cb7d6d1d293402031ce9d5a216bcaf9d75`), both public domain, fetched from `https://www.gutenberg.org/cache/epub/<n>/pg<n>.txt` on 2026-12-05. The Project Gutenberg header and licence are removed, line ends are LF, the books are separated by two empty lines, and the text is cut at the first paragraph end after 266,240 tokens: 266,244 tokens, 1,109,039 bytes, SHA-256 `8decc569f22d546d2c82553615d613bced2e63a5f9ab642e7ff52354d67b5e2f`.
- `prompts/offsets.json` (qwen4), `prompts/offsets_gemma4.json` (gemma4) and `prompts/offsets_nemochonk.json` (nemochonk): the byte offset of every 256th token boundary of the corpus in the target model's tokenizer, and the bytes-per-token ratio (4.17 for Qwen4) for cuts between them. Written by `calibrate.py --model <family>` through llama.cpp's `/tokenize`, so every server gets the same text for a given depth. Regenerate when the corpus or the target model changes (the Gemma 4 and NemoChonk offsets are calibrated the same way with `--model gemma4`/`--model nemochonk`):

  ```
  llama-server -m <model.gguf> -dev none -ngl 0 -fit off --no-warmup -c 4096 --port 8080 &
  python3 -I tools/bench/calibrate.py --tokenizer "<model file> via llama.cpp <commit> /tokenize" [--model gemma4]
  ```

  Pass the matching `--model` to `decode_depth.py`, `prefill.py` and `agent_turns.py`; the default is `qwen4`.

- `prompts/agent_system.txt`: the agent session's system prompt.

Prefill sizes count corpus tokens; decode depths count the whole context (see above). The chat template adds a few tokens, and the records hold the server's own `prompt_tokens`.
