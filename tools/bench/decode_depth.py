#!/usr/bin/env python3
"""Decode tok/s vs context depth (first measure).

Usage: python3 -I tools/bench/decode_depth.py --server NAME --model-file FILE --server-cmd CMD --gpus N --out FILE.jsonl
       [--url URL] [--model qwen4|gemma4|nemochonk] [--depths 0,4096,...] [--tokens 1024] [--warmup-tokens 16] [--repeat 3]

Depth d means the context ends at d: the prompt holds d - 512 corpus tokens, which leaves room for the chat template
and the generated tokens, so a server whose context is exactly d can run it. For each depth: one untimed request with
that prompt fills the server's prefix cache and warms its decode path (expert caches included, generating --warmup-tokens
tokens), then --repeat timed requests with the same prompt generate --tokens tokens each (temperature 0, ignore_eos). The decode rate comes from
token arrival times after the first token. A depth the server refuses (for example longer than its context) is
recorded with the error, and the deeper ones are skipped.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

DEPTHS = [0, 4096, 16384, 32768, 65536, 131072, 262144]
HEADROOM = 512
SUFFIX = '\n\nContinue the story from where the text above stops. Do not end the passage; write at least 10 more paragraphs.'


def main():
    p = common.parser(__doc__.splitlines()[0])
    p.add_argument('--depths', default=','.join(map(str, DEPTHS)), help='context depths in tokens')
    p.add_argument('--tokens', type=int, default=1024, help='tokens to generate per timed run')
    p.add_argument('--warmup-tokens', type=int, default=16,
                   help='tokens to generate in the warmup run (default 16, min 1)')
    args = p.parse_args()
    warmup_tokens = max(1, args.warmup_tokens)
    client = common.Client(args)
    corpus = common.Corpus(args.model)
    for depth in map(int, args.depths.split(',')):
        text = corpus.head(depth - HEADROOM) if depth else 'Tell me a long story.'
        messages = [{'role': 'user', 'content': text + SUFFIX}]
        try:
            warm = client.chat(messages, warmup_tokens)
            client.record('decode_depth', depth=depth, run='warmup', max_tokens=warmup_tokens, **warm)
            runs = []
            for rep in range(args.repeat):
                r = client.chat(messages, args.tokens)
                runs.append(client.record('decode_depth', depth=depth, run=rep, max_tokens=args.tokens, **r))
        except RuntimeError as e:
            client.record('decode_depth', depth=depth, run='error', error=str(e))
            print(f'depth {depth}: {e}; skipping this and deeper depths', flush=True)
            break
        common.summary(f'depth {depth} ({runs[0]["prompt_tokens"]} prompt tokens, '
                       f'{runs[0]["completion_tokens"]} generated)', [r['decode_tps'] for r in runs], 'tok/s')


if __name__ == '__main__':
    main()
