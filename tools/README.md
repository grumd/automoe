# tools

Developer scripts: GGUF inventory, reference fixture generation, plots. Python is allowed here and only here. Run scripts with `python -I`. Large outputs go to `$AUTOMOE_TEST_DATA` (default `.temp-data/` at the repo root, git-ignored). The paths come from `.env.example`.

`fixtures/manifest.sha256` lists the SHA-256 of every fixture, with paths relative to `$AUTOMOE_TEST_DATA`. Check it with `cd $AUTOMOE_TEST_DATA && sha256sum -c <repo>/tools/fixtures/manifest.sha256`.

- `gguf_dump.py <name> <model.gguf> [companion ...]`: the gguf-py summary that the `gguf_parity` test compares against (`fixtures/gguf/<name>.txt`).
- `bench/`: the benchmarks (`decode_depth.py`, `prefill.py`, `agent_turns.py`) against any OpenAI-compatible server, and `calibrate.py` for their prompt corpus. See `bench/README.md`.
- `dev/nsys_run.sh OUT PORT {prefill|decode} SIZE`: one profiled request of the automoe server, exported to CSV. `dev/nsys_trace.py TRACE.csv` summarizes it (phases, busy time, copies by direction, exposed vs hidden). Both are documented in `docs/profiling.md`.
- `dev/kld_gate.py <scores dir>`: the per-part KLD ratio table against llama.cpp's means, exit 1 over 1.02x.
- `dev/golden.py record --bin BIN --out DIR` / `compare DIR_A DIR_B`: greedy outputs, last-prefill logit hashes and speculative accept stats over the server configs (1 GPU, TP=2, MTP, n-gram, DFlash2, q8_0 KV, KV RAM tier, the three open vision images on 1 GPU and TP=2, concurrent), compared bit-for-bit. The gate for behaviour-preserving refactors: record `main` once, then compare every candidate against it.
- `vision_inventory.py <mmproj-BF16.gguf> <mmproj-F16.gguf> <mmproj-Q8_0.gguf>`: the inventory of the Qwen4-35B-A3B vision projectors in `docs/reference/qwen4-35b-a3b-vision.md` (metadata, 334 tensors, the image plan of the vision fixtures). It regenerates everything above the hand-written marker and keeps the notes below it.
- `fixtures/generate.py [step ...]`: the llama.cpp reference fixtures of the reference model (activation dumps, tokenizer and chat template goldens), with the `llama_dump` C++ dumper. See `fixtures/README.md`.
- `fixtures/vision_fixtures.py [step ...]`: the vision fixtures of the Qwen4-35B-A3B projectors (3 mmprojs x 5 images) with the `vision_dump` C++ dumper. See `fixtures/README.md`.
- `kld/kld.py <step>`: the end-to-end KLD reference (BF16 top-K log-probabilities over a multi-domain corpus) and its scorer, the `kld` C++ program. See `kld/README.md`.
- `gguf_inventory.py <model.gguf | first split> [engram.gguf_file]`: the inventory of a `qwen4exp` GGUF in `docs/reference/<model file name>.md` (metadata, tensors by role, expert pools, memory sizes, the op table). It regenerates everything above the hand-written marker and keeps the notes below it. The op table's text lives in the script (`OPS`); its types come from the file and its kernel column from `src/kernels/quant/quant_types.h`.
