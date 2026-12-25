# Hy4.1-flash

Supports Tencent's `tencent/Hy4.1-flash` (`hy_v4_flash` architecture, 220B total / 12B active MoE, 1M context, Engram, SigLIP2 vision, DFly2.1).

- **Features:**
  - Hybrid Sparse Pooled MLA (`kpool=4`, `top_k=2048`, 12 layers) + Sliding-Window MLA (`window=512`, 30 layers), K-only V-aliased KV slabs, Table 0 KV RAM tiering
  - Identity Hyper-Connections (4 residual streams), LatentMoE (512 experts, top-16, latent 1536, clamped SwiGLU `exp=10.0`), disk-backed Engram n-gram tables (`IQ4_NL`, `F8_E4M3`, `Q8_0`, `BF16`) with async doorbell + prefill lookahead
  - Tensor parallelism (`--gpus 0,1`, TP=2)
  - Vision via `mmproj` (`SigLIP2` + 2x2 Conv2d projector, M-RoPE, TP=1/2)
  - Speculative decoding via `--spec dfly` (5-layer DFly2.1 drafter, inline or companion GGUF, zero extra KV, `fuse012`, `logit_correction`, `confidence_head`) and `--spec dfly,ngram` / `--spec ngram`
  - Reasoning (`<think:...>`), XML tool calls (`<tool_call:...>`), `reasoning_effort` (`high` / `no_think`), and `preserved_thinking`

## KLD vs llama.cpp

Measured against unfused `Xylolabs/Hy4.1-flash-Q8_0` + `bartowski/Hy4.1-flash-Q8_0` PLE (`K = 512`, `fast` + 64k `long64k`, 80,770 positions total, TP=2):

| Model | Part | Positions | `llama.cpp` | `automoe` | Ratio | Same Top (l / a) | PPL (l / a) |
|---|---|---:|---:|---:|---:|---|---|
| `AngelSlim IQ2_AH` + `Q8_0` PLE | `fast` | 15,235 | `0.576091` | `0.563342` | `0.9779x` | `83.49%` / `83.60%` | `5.9081` / `5.7475` |
| `AngelSlim IQ2_AH` + `Q8_0` PLE | `long64k` | 65,535 | `0.149713` | `0.150753` | `1.0070x` | `92.14%` / `92.18%` | `1.6891` / `1.6854` |
| `AngelSlim IQ2_AH` + `Q8_0` PLE | **pooled** | **80,770** | **`0.230137`** | **`0.228576`** | **`0.9932x`** | — | — |
| `Xylolabs IQ3_S` (`IQ4_NL` PLE) | `fast` | 15,235 | `0.323067` | `0.349796` | `1.0827x` | `88.90%` / `88.36%` | `7.4116` / `7.5985` |
| `Xylolabs IQ3_S` (`IQ4_NL` PLE) | `long64k` | 65,535 | `0.073212` | `0.082738` | `1.1301x` | `95.02%` / `94.84%` | `1.7263` / `1.7479` |

*(On `Xylolabs IQ3_S`, `llama.cpp` unfused itself scores `0.336020` on `fast` and `0.083084` (`1.1348x` vs fused, `same_top 94.78%`, `PPL 1.7481`) on `long64k` due to `IQ2_XXS`/`IQ2_S` 512-expert routing sensitivity; `automoe` beats `llama.cpp` unfused on `long64k`.)*

## Speed

Measured with `tools/bench/run.py --model hy_v4_flash --profile quick` on `Xylolabs/Hy4.1-flash-IQ3_S`, 2× RTX 3080 20 GiB (`--gpus 1,0`, PCIe 4.0 x8, Ryzen 7 9800X3D, `--debug routed-share=gpu`):

| Benchmark | Metric | Median |
|---|---|---:|
| Decode (depth 0, 256 tok) | `decode_tps` | `42.26 tok/s` (`50.09 tok/s` w/ default online decode-split) |
| Decode (depth 16384, 256 tok) | `decode_tps` | `36.23 tok/s` (`46.60 tok/s` w/ default online decode-split) |
| Prefill (4096 tok) | `prefill_tps` | `884.37 tok/s` (`1,322 tok/s` streamed) |
| Prefill (16384 tok) | `prefill_tps` | `1,383.47 tok/s` |
| Agent (10 turns, ~9.5k prompt, 1,280 gen) | `wall_s` / `ttft_mean_rest_s` | `64.25 s` / `2.22 s` |
