#!/usr/bin/env python3
"""Prefill: time to first token and prefill tok/s (second measure).

Usage: python3 -I tools/bench/prefill.py --server NAME --model-file FILE --server-cmd CMD --gpus N --out FILE.jsonl
       [--url URL] [--model qwen4|gemma4|nemochonk|hy_v4_flash] [--sizes 64,512,4096,16384] [--repeat 3]

Small sizes (< 4096, e.g. 64 and 512) measure warm-cache incremental prefill: one untimed 4k prompt + 512-token
decode warms both the expert VRAM cache and a ~4.5k KV prefix, then each small turn is appended on top of that
prefix and timed as (prompt_tokens - cached_tokens) / TTFT. Large sizes (>= 4096) start with a unique line so no
prefix cache applies. One untimed request per size runs first.
"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SIZES = [64, 512, 4096, 16384]
WARM_PREFIX_TOKENS = 4096
WARM_DECODE_TOKENS = 512


def main():
    p = common.parser(__doc__.splitlines()[0])
    p.add_argument('--sizes', default=','.join(map(str, SIZES)), help='prompt sizes in corpus tokens')
    args = p.parse_args()
    client = common.Client(args)
    corpus = common.Corpus(args.model)
    sizes = [int(s) for s in args.sizes.split(',')]

    warm_messages = None
    cursor = WARM_PREFIX_TOKENS
    if any(s < WARM_PREFIX_TOKENS for s in sizes):
        warm_user = {'role': 'user',
                     'content': f'Warmup {uuid.uuid4().hex}.\n\n{corpus.head(WARM_PREFIX_TOKENS)}\n\nSummarize the text.'}
        warm_r, _ = client.chat([warm_user], WARM_DECODE_TOKENS, return_text=True)
        warm_messages = [warm_user]
        print(f'warmed prefix: {warm_r["prompt_tokens"]} prompt + {warm_r["completion_tokens"]} decode '
              f'({warm_r["decode_tps"]:.2f} tok/s)', flush=True)

    for size in sizes:
        warm = size < WARM_PREFIX_TOKENS and warm_messages is not None
        rates = []
        last_new = 0
        for rep in ['warmup', *range(args.repeat)]:
            if warm:
                text = corpus.slice(cursor, size)
                cursor += size
                warm_messages += [{'role': 'assistant', 'content': 'OK.'},
                                  {'role': 'user', 'content': text}]
                messages = warm_messages
            else:
                text = corpus.head(size) if size % corpus.step == 0 else corpus.slice(0, size)
                messages = [{'role': 'user', 'content': f'Request {uuid.uuid4().hex}.\n\n{text}\n\nSummarize the text.'}]
            # NemoChonk opens [THINK] (token 1 hidden); Hy4.1-flash may emit leading control/whitespace tokens.
            max_tok = 32 if args.model == 'hy_v4_flash' else (2 if args.model == 'nemochonk' else 1)
            r = client.chat(messages, max_tok)
            if warm:
                cached = r.get('cached_tokens') or 0
                if cached <= 0:
                    raise RuntimeError(f'warm prefill {size} run {rep} missed prefix cache (cached_tokens={cached})')
                new_tok = r['prompt_tokens'] - cached
            else:
                new_tok = r['prompt_tokens']
            last_new = new_tok
            r['new_tokens'] = new_tok
            r['prefill_tps'] = new_tok / r['ttft_s'] if new_tok and new_tok > 0 else None
            client.record('prefill', size=size, warm=warm, run=rep, **r)
            if rep != 'warmup':
                rates.append(r['prefill_tps'])
        tag = f'warm, {last_new} new / {r["prompt_tokens"]} total' if warm else f'{last_new} prompt tokens'
        common.summary(f'prefill {size} ({tag})', rates, 'tok/s')


if __name__ == '__main__':
    main()
