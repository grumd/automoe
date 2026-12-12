#!/usr/bin/env python3
"""DFlash2 acceptance: tokens/round and acceptance per draft position, from server logs.

Usage:
  tools/dev/dflash_accept.py --server automoe --url URL --log FILE --out FILE.jsonl [--tokens N]
  tools/dev/dflash_accept.py --server llama.cpp --url URL --log FILE --out FILE.jsonl [--tokens N]
  tools/dev/dflash_accept.py --compare REFERENCE.jsonl CANDIDATE.jsonl

The prompts are the three DFlash2 fixture prompts (short/2k/8k) plus a small natural-language set. They are
sent as chat messages through the OpenAI endpoint, greedy with ignore_eos. Each request is followed by a read of
only the log bytes it appended, so the parser always reports that request's speculation counters.

llama.cpp prints "draft acceptance = ... mean len = L" and "acc per pos = (...)" when a request finishes;
automoe prints "dflash accept p0/p1/..." on its decode line and "speculate R rounds ..., X tokens/round".
--compare fails when a prompt's mean acceptance length is more than 10% below the reference's.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'bench'))
import common  # noqa: E402

PROMPTS = Path(__file__).resolve().parent.parent / 'fixtures' / 'prompts'

SHORT = 'Why does a mixture-of-experts model run fast on a single GPU? Answer in one short paragraph.'
NATURAL = [
    'Write a short story about a lighthouse keeper who finds a message in a bottle.',
    'Explain to a new programmer what a hash table is and why it is fast.',
    'Summarize the plot of a detective novel in which the butler did not do it.',
    'What are three practical ways to reduce memory use when serving a large language model?',
]


def prompts():
    items = [('short', SHORT)]
    code = (PROMPTS / 'code.txt').read_text()
    items.append(('2k', code[:6000]))
    long = (PROMPTS / 'dflash_8k.txt').read_text()
    items.append(('8k', long[:32000]))
    for i, text in enumerate(NATURAL):
        items.append((f'natural{i + 1}', text))
    return items


def log_slice(path, offset):
    with open(path, 'rb') as f:
        f.seek(offset)
        return f.read().decode(errors='replace'), f.tell()


def parse_automoe(text):
    m = re.search(r'speculate (\d+) rounds .*?, ([0-9.]+) tokens/round', text, re.S)
    if not m:
        return None
    rounds = int(m.group(1))
    mean = float(m.group(2))
    acc = re.search(r'dflash accept ([0-9%]+(?:/[0-9%]+)*)', text)
    pos = [int(x.rstrip('%')) / 100.0 for x in acc.group(1).split('/')] if acc else []
    return {'rounds': rounds, 'mean_len': mean, 'pos': pos}


def parse_llama(text):
    m = re.search(r'draft acceptance = [0-9.]+ \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([0-9.]+)', text)
    if not m:
        return None
    acc = re.search(r'acc per pos = \(([^)]*)\)', text)
    pos = [float(x) for x in acc.group(1).split(',')] if acc else []
    return {'rounds': None, 'accepted': int(m.group(1)), 'drafts': int(m.group(2)), 'mean_len': float(m.group(3)),
            'pos': pos}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--server', choices=['automoe', 'llama.cpp'])
    p.add_argument('--url', default='http://127.0.0.1:8080')
    p.add_argument('--log', help='the server log file (automoe or llama.cpp)')
    p.add_argument('--out', help='JSONL the per-prompt records are appended to')
    p.add_argument('--model-file', default='', help='record only')
    p.add_argument('--server-cmd', default='', help='record only')
    p.add_argument('--gpus', type=int, default=2, help='record only')
    p.add_argument('--tokens', type=int, default=128)
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--top-p', type=float, default=None)
    p.add_argument('--top-k', type=int, default=None)
    p.add_argument('--thinking', action='store_true', help='chat template thinking on (default off)')
    p.add_argument('--compare', nargs=2, metavar=('REF', 'CAND'))
    args = p.parse_args()

    if args.compare:
        ref, cand = args.compare
        refs = {r['prompt']: r for r in map(json.loads, open(ref))}
        bad = False
        for r in map(json.loads, open(cand)):
            base = refs.get(r['prompt'])
            if base is None or not base.get('mean_len') or not r.get('mean_len'):
                continue
            ratio = r['mean_len'] / base['mean_len']
            ok = ratio >= 0.90
            print(f"{r['prompt']:<10} {r['mean_len']:.3f} vs {base['mean_len']:.3f} ({100 * ratio:.1f}%) "
                  f"{'ok' if ok else 'FAIL'}")
            bad = bad or not ok
        sys.exit(1 if bad else 0)

    if not (args.server and args.log and args.out):
        p.error('--server, --log and --out are required unless --compare is used')
    cli = argparse.Namespace(url=args.url, server=args.server, model_file=args.model_file,
                             server_cmd=args.server_cmd, gpus=args.gpus, server_version='')
    client = common.Client(cli)
    offset = Path(args.log).stat().st_size
    bad = False
    overrides = {'temperature': args.temperature, 'chat_template_kwargs': {'enable_thinking': args.thinking}}
    if args.top_p is not None:
        overrides['top_p'] = args.top_p
    if args.top_k is not None:
        overrides['top_k'] = args.top_k
    for name, text in prompts():
        messages = [{'role': 'user', 'content': text}]
        for rep in range(args.repeat):
            t0 = time.perf_counter()
            got = client.chat(messages, args.tokens, overrides)
            time.sleep(0.5)  # let the request-end lines reach the log
            text_out, offset = log_slice(args.log, offset)
            stats = parse_automoe(text_out) if args.server == 'automoe' else parse_llama(text_out)
            if stats is None:
                print(f'{name}: no speculation counters in the log slice; tail:\n{text_out[-800:]}', file=sys.stderr)
                bad = True
                continue
            rec = {'bench': 'dflash_accept', 'server': args.server, 'prompt': name, 'run': rep,
                   'prompt_tokens': got['prompt_tokens'], 'completion_tokens': got['completion_tokens'],
                   'decode_tps': got['decode_tps'], 'tokens': args.tokens, 'temperature': args.temperature,
                   'thinking': args.thinking, **stats}
            with open(args.out, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            pos = ' '.join(f'{x:.3f}' for x in stats['pos'])
            print(f"{name:<10} {stats['mean_len']:.3f} tokens/round, pos [{pos}]", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
