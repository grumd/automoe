#!/usr/bin/env python3
"""A scripted agent session: prefix reuse and small-prefill latency (third measure).

Usage: python3 -I tools/bench/agent_turns.py --server NAME --model-file FILE --server-cmd CMD --gpus N --out FILE.jsonl
       [--url URL] [--model qwen4|gemma4|nemochonk] [--turns 20] [--seed 9] [--repeat 3]

A session starts with prompts/agent_system.txt and a user task. Every turn appends a scripted assistant message with a
tool call, then that call's tool result of 50-2,000 corpus tokens (lengths and positions fixed by the seed), and asks
for a reply of up to 128 tokens (temperature 0, ignore_eos). The history holds the scripted messages, not the
replies, so every server gets the same prompts whatever it generates: a server re-reads from the end of the previous
prompt, as it does when an agent's client re-renders a tool call. Each session's first line is unique, so
sessions don't share a cached prefix. One untimed session warms the server (expert caches included), then --repeat
timed ones. Reports incremental warm-cache prefill tok/s and pooled decode tok/s across the session.
"""
import json
import random
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

TASK = 'Read the project files one by one and explain how they fit together. Start with the first file.'


def main():
    p = common.parser(__doc__.splitlines()[0])
    p.add_argument('--turns', type=int, default=20)
    p.add_argument('--seed', type=int, default=9)
    p.add_argument('--reply-tokens', type=int, default=128)
    args = p.parse_args()
    client = common.Client(args)
    corpus = common.Corpus(args.model)
    rng = random.Random(args.seed)
    tools = [(rng.randint(50, 2000), rng.randrange(0, corpus.n_tokens - 2048)) for _ in range(args.turns)]
    system = (common.PROMPTS / 'agent_system.txt').read_text()
    prefills, decodes = [], []
    for rep in ['warmup', *range(args.repeat)]:
        messages = [{'role': 'system', 'content': f'Session {uuid.uuid4().hex}.\n\n{system}'},
                    {'role': 'user', 'content': TASK}]
        t0, turns = time.perf_counter(), []
        for i, (n_tool, start) in enumerate(tools):
            call = {'id': f'call_{i}', 'type': 'function',
                    'function': {'name': 'read_file', 'arguments': json.dumps({'path': f'docs/part_{i:02d}.txt'})}}
            said = f'Next I read docs/part_{i:02d}.txt.' if i else ''
            messages += [{'role': 'assistant', 'content': said, 'tool_calls': [call]},
                         {'role': 'tool', 'tool_call_id': call['id'], 'content': corpus.slice(start, n_tool)}]
            r = client.chat(messages, args.reply_tokens)
            turns.append(client.record('agent_turns', session=rep, turn=i, tool_tokens=n_tool, **r))
        wall = time.perf_counter() - t0
        # turn 0 prefills the whole session start cold; later turns measure warm-cache incremental prefill
        rest = turns[1:]
        new_toks = [
            (t['prompt_tokens'] - t['cached_tokens'])
            if (t.get('cached_tokens') is not None and t['cached_tokens'] > 0)
            else (t['prompt_tokens'] - turns[idx]['prompt_tokens'])
            for idx, t in enumerate(rest)
        ]
        ttft_rest_sum = sum(t['ttft_s'] for t in rest)
        prefill_tps_rest = (sum(new_toks) / ttft_rest_sum) if ttft_rest_sum > 0 else None
        ttft = ttft_rest_sum / len(rest) if rest else None
        # pooled decode rate across all turns with >1 generated token
        dec_turns = [t for t in turns if t.get('decode_tps') and t.get('completion_tokens', 0) > 1]
        dec_toks = sum(t['completion_tokens'] - 1 for t in dec_turns)
        dec_s = sum((t['completion_tokens'] - 1) / t['decode_tps'] for t in dec_turns)
        decode_tps_pooled = (dec_toks / dec_s) if dec_s > 0 else None
        tps = [t['decode_tps'] for t in turns if t.get('decode_tps') is not None]
        rate = sum(tps) / len(tps) if tps else None
        client.record('agent_turns', session=rep, turn='total', turns=args.turns, wall_s=wall,
                      ttft_first_s=turns[0]['ttft_s'], ttft_mean_rest_s=ttft,
                      prefill_tps_rest=prefill_tps_rest, decode_tps_pooled=decode_tps_pooled,
                      decode_tps_mean=rate,
                      prompt_tokens_last=turns[-1]['prompt_tokens'],
                      completion_tokens=sum(t['completion_tokens'] for t in turns))
        if rep != 'warmup':
            if prefill_tps_rest is not None:
                prefills.append(prefill_tps_rest)
            if decode_tps_pooled is not None:
                decodes.append(decode_tps_pooled)
        print(f'session {rep}: incremental prefill {prefill_tps_rest:.1f} tok/s, '
              f'pooled decode {decode_tps_pooled:.2f} tok/s '
              f'(final prompt {turns[-1]["prompt_tokens"]} tokens, '
              f'{sum(t["completion_tokens"] for t in turns)} generated)', flush=True)
    common.summary('incremental prefill rate', prefills, 'tok/s')
    common.summary('pooled decode rate', decodes, 'tok/s')


if __name__ == '__main__':
    main()
