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
timed ones. Reports TTFT and decode tok/s per turn and the session's wall time.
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
    walls, ttfts, rates = [], [], []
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
        # turn 0 prefills the whole session start cold; later turns show prefix reuse
        ttft = sum(t['ttft_s'] for t in turns[1:]) / (len(turns) - 1)
        # a 1-token reply has no decode rate
        tps = [t['decode_tps'] for t in turns if t['decode_tps'] is not None]
        rate = sum(tps) / len(tps) if tps else None
        client.record('agent_turns', session=rep, turn='total', turns=args.turns, wall_s=wall,
                      ttft_first_s=turns[0]['ttft_s'], ttft_mean_rest_s=ttft, decode_tps_mean=rate,
                      prompt_tokens_last=turns[-1]['prompt_tokens'],
                      completion_tokens=sum(t['completion_tokens'] for t in turns))
        if rep != 'warmup':
            walls.append(wall)
            ttfts.append(ttft)
            rates.append(rate)
        print(f'session {rep}: {wall:.2f} s, final prompt {turns[-1]["prompt_tokens"]} tokens, '
              f'{sum(t["completion_tokens"] for t in turns)} generated', flush=True)
    common.summary('session wall time', walls, 's')
    common.summary('mean TTFT after the first turn', ttfts, 's')
    common.summary('mean decode rate', rates, 'tok/s')


if __name__ == '__main__':
    main()
