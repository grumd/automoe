# KLD corpus `chat-hy4-1-flash-128k`

Hy4.1-flash's own chat replies: **131,048 scored tokens** (318,972 processed) across **55 replies**, 25% per category. The daily KLD part for `hy_v4_flash`; other families use [`fast-v4`](fast-v4.md).

- **Why not `fast-v4`:** Hy4.1-flash predicts raw text badly (BF16 PPL 18.56 on `fast-v4`, over 3,000 at the end of the YAML sequence), so KLD there partly measures how a quant behaves where the model itself has collapsed. On its own replies BF16 has PPL 1.54, and no eighth of any reply is above 4.2.
- **Only reply tokens are scored** (thinking, answer and tool calls). System prompts, user turns, tool results and earlier replies are context.
- **Model-specific:** the text is Hy4.1-flash output in its own chat template. Do not use it for other families.

## Replies

| Category | Replies | Chats | Scored | Thinking | Chats (label suffix) |
|---|---:|---:|---:|---:|---|
| `code` | 12 | 10 | 32,760 | 67% | `sql`, `py-async`, `go-grpc`, `k8s`, `openapi`, `review-diff`, `yaml-explain`, `rust-lru`, `cpp-pool`, `review-c` |
| `sci` | 13 | 11 | 32,757 | 74% | `rfc-short`, `rfc`, `biomed`, `proof`, `integral`, `physics`, `gpu`, `chem`, `stats`, `algo`, `arxiv` |
| `agentic` | 19 | 11 | 32,765 | 60% | `agent-ledger`, `agent-ledger-feature`, `agent-ring`, `agent-k8s`, `agent-docs`, `agent-openapi`, `agent-legal`, `prose-legal`, `prose-advice`, `prose-story`, `prose-essay` |
| `multi` | 11 | 11 | 32,766 | 48% | `zh`, `zh-doc`, `ja`, `ko`, `ar`, `ru`, `fr`, `de`, `es`, `he`, `hi` |

- Replies were sampled from a hosted Hy4.1-flash in an agent harness, most with thinking on. Some prompts quote `fast-v4` source slices.
- Long replies are trimmed to a cap per category (2,339-3,034 tokens), scoring a window centred on the end of thinking; when that lies too deep, the window is the start of the reply.
- Sequences are labelled `chat128k.<category>.<chat>.r<turn>`; the longest is 14,810 tokens.

## Reference

Serveurperso `BF16` (4-part GGUF, embedded `Q8_0` engram), K=2048, F32 activations and F32 KV:

```
GGML_CUDA_DISABLE_FUSION=1 GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32
kld record ... -ngl 99 -cmoe --moe-cache-mib 4096 -lm mmap -fit off -t 8 -c 16384 -fa off -ctk f32 -ctv f32 -b 4096 -ub 2048
```

This needs a `kld` built against llama.cpp `055a5ff6d` with `ggml_cuda_should_use_mmf()` patched to return `false`: its tensor-core path rounds activations to the weight type. `kld.py record` passes the same flags but uses the regular build. Recording takes about 3 hours.

`ref/chat-hy4-1-flash-128k.{txt,bin}` and `corpus/chat-hy4-1-flash-128k.ids` live in the durable reference directory; the builder and the captured replies are in `kld-references/_corpora/chat-hy4-1-flash-128k/`.
