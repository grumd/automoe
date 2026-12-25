#!/usr/bin/env python3
"""Cold prefill: time to first token and prefill tok/s (second measure).

Usage: python3 -I tools/bench/prefill.py --server NAME --model-file FILE --server-cmd CMD --gpus N --out FILE.jsonl
       [--url URL] [--model qwen4|gemma4|nemochonk] [--sizes 1024,4096,16384] [--repeat 3]

Every request starts with a unique line, so no prefix cache can serve any of it, and generates one token.
Prefill tok/s is prompt tokens / TTFT, so it includes the request overhead and the first token's sampling.
One untimed request per size runs first (lazy initialization, kernel compilation).
"""
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

SIZES = [1024, 4096, 16384]


def main():
    p = common.parser(__doc__.splitlines()[0])
    p.add_argument('--sizes', default=','.join(map(str, SIZES)), help='prompt sizes in corpus tokens')
    args = p.parse_args()
    client = common.Client(args)
    corpus = common.Corpus(args.model)
    for size in map(int, args.sizes.split(',')):
        text = corpus.head(size)
        rates = []
        for rep in ['warmup', *range(args.repeat)]:
            messages = [{'role': 'user', 'content': f'Request {uuid.uuid4().hex}.\n\n{text}\n\nSummarize the text.'}]
            # NemoChonk opens [THINK] (token 1 hidden); Hy4.1-flash may emit leading control/whitespace tokens.
            max_tok = 32 if args.model == 'hy_v4_flash' else (2 if args.model == 'nemochonk' else 1)
            r = client.chat(messages, max_tok)
            r['prefill_tps'] = r['prompt_tokens'] / r['ttft_s'] if r['prompt_tokens'] else None
            client.record('prefill', size=size, run=rep, **r)
            if rep != 'warmup':
                rates.append(r['prefill_tps'])
        common.summary(f'prefill {size} ({r["prompt_tokens"]} prompt tokens)', rates, 'tok/s')


if __name__ == '__main__':
    main()
