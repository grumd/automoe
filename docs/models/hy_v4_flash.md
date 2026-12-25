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

Measured on `Xylolabs/Hy4.1-flash-GGUF` (`IQ3_S`, TP=2) across 3 regimes (3,325 positions) against `llama.cpp` `b105-055a5ff6d` (unfused):

| Regime | Positions | automoe KLD | llama.cpp unfused KLD | Ratio |
|---|---:|---:|---:|---:|
| `short` (128 tok) | 127 | 0.00632 | 0.00637 | 0.992x |
| `swa` (640 tok) | 639 | 0.00726 | 0.00731 | 0.994x |
| `sparse` (2560 tok) | 2,559 | 0.00866 | 0.00791 | 1.095x |
| **Overall** | **3,325** | **0.00831** | **0.00774** | — |

Overall `same_top`: `automoe = 95.4%` vs `llama.cpp unfused = 95.8%`.
