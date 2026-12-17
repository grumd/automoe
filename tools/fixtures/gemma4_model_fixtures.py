#!/usr/bin/env python3
"""llama.cpp reference fixtures of Gemma 4 26B-A4B (UD-Q4_K_XL) for the gemma4 parity tests.

Usage: python3 -I tools/fixtures/gemma4_model_fixtures.py [step ...]

Steps, in order (default: all of them): build prompts short code long greedy manifest
  build      configure and build llama_dump against the llama.cpp build (shared with generate.py)
  prompts    renders the chat prompts with llama-server's /apply-template (CPU only): the short dump's prompt and
             the greedy prompts (prompts/greedy.json), with their token ids
  short code long
             activation dumps with llama_dump (GPU 0, under flock /tmp/automoe-gpu.lock)
  greedy     llama-server greedy generations, 256 tokens each, with the top-2 log-probabilities of every step: the
             20 greedy prompts and the raw prompts/dflash_8k.txt (GPU 0, the lock held by this script)
  manifest   rewrites gemma4_model_manifest.sha256

Environment: AUTOMOE_TEST_DATA (default <repo>/.temp-data), AUTOMOE_TEST_LLAMA_CPP (llama.cpp at the pinned commit,
built in build/), AUTOMOE_TEST_GEMMA4_DIR (the gemma-4-26B-A4B-it-GGUF snapshot directory).
Writes $AUTOMOE_TEST_DATA/fixtures/gemma4-26b-a4b-it-ud-q4_k_xl/; the dump format is tools/fixtures/README.md's.
"""
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / 'tools' / 'fixtures'
sys.path.insert(0, str(REPO / 'tools'))
from dev_env import data_root, llama_cpp  # noqa: E402

DATA = data_root()
LLAMA = llama_cpp()
BIN = LLAMA / 'build' / 'bin'
if not os.environ.get('AUTOMOE_TEST_GEMMA4_DIR'):
    sys.exit('AUTOMOE_TEST_GEMMA4_DIR is not set: point it at the gemma-4-26B-A4B-it-GGUF snapshot directory')
MODEL = Path(os.environ['AUTOMOE_TEST_GEMMA4_DIR']).expanduser() / 'gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf'

FIX = 'fixtures/gemma4-26b-a4b-it-ud-q4_k_xl'
OUT = DATA / FIX
DUMPER = REPO / 'build' / 'fixtures' / 'llama_dump'
GPU_LOCK = '/tmp/automoe-gpu.lock'
MANIFEST = HERE / 'gemma4_model_manifest.sha256'

# The whole model on one GPU, as the parity tests run it.
MODEL_ARGS = ['-m', str(MODEL), '-ngl', '99', '-fa', 'on', '-fit', 'off', '-t', '8', '-c', '8192', '-b', '512',
              '-ub', '512']
GPU_ENV = {'CUDA_VISIBLE_DEVICES': '0'}
# The callback stops the graph at every dumped node, which breaks CUDA op fusions across it; with fusion off the
# values of a tensor do not depend on which other tensors are dumped.
DUMP_ENV = {**GPU_ENV, 'GGML_CUDA_DISABLE_FUSION': '1'}

LAYER_NAMES = ('attn_norm|Qcur_pos|Kcur_pos|Vcur_normed|attn_post_norm|attn_out|ffn_moe_logits|ffn_moe_topk|ffn_mlp|'
               'ffn_moe|ffn_post_norm|l_out')
DUMPS = {
    # name: (prompt, dumper options)
    # every gate tensor of every layer, all rows
    'short': (OUT / 'prompts' / 'short.prompt.txt',
              ['--names', rf'^(inp_scaled|result_norm|result_output)$|^({LAYER_NAMES})-[0-9]+$']),
    # 2,071 tokens, past the 1,024-cell window: the inputs and outputs of sliding layers 4 and 10 and global layers 5
    # and 11, all rows (isolated layers need the whole context); logits for the last 64 positions
    'code': (HERE / 'prompts' / 'code.txt',
             ['--names', r'^(l_out-(3|4|5|10|11)|(attn_out|Kcur_pos|ffn_moe_logits|ffn_moe_topk)-(4|5|11))$|'
                         r'^result_output$', '--outputs', '64']),
    # 7,909 tokens: every layer's output at the first and last 64 positions, logits for the last 64
    'long': (HERE / 'prompts' / 'dflash_8k.txt',
             ['--names', r'^l_out-[0-9]+$|^result_output$', '--outputs', '64', '--edge', '64']),
}

SERVER_PORT = 18097
GREEDY_TOKENS = 256


def log(msg):
    print(f'[gemma4_model_fixtures] {msg}', flush=True)


def run(cmd, env=None, **kw):
    log(' '.join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, env={**os.environ, **(env or {})}, **kw)


def step_build():
    run(['cmake', '-S', HERE, '-B', DUMPER.parent, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
         f'-DLLAMA_CPP_DIR={LLAMA}'])
    run(['cmake', '--build', DUMPER.parent, '--target', 'llama_dump'])


def post(path, body):
    req = urllib.request.Request(f'http://127.0.0.1:{SERVER_PORT}{path}', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def start_server(cmd, env, log_path):
    log(' '.join(str(c) for c in cmd))
    server = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.DEVNULL, stderr=open(log_path, 'w'),
                              env={**os.environ, **env})
    for _ in range(1200):
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{SERVER_PORT}/health') as r:
                if r.status == 200:
                    return server
        except OSError:
            pass
        if server.poll() is not None:
            sys.exit(f'llama-server exited during startup, see {log_path}')
        time.sleep(0.5)
    server.terminate()
    sys.exit(f'llama-server not healthy on port {SERVER_PORT} after 600 s')


def user_chat(text):
    return {'messages': [{'role': 'user', 'content': text}]}


def step_prompts():
    out = OUT / 'prompts'
    out.mkdir(parents=True, exist_ok=True)
    # CPU only and no warmup: the server is used for its template and tokenizer, never runs the model
    cmd = [BIN / 'llama-server', '-m', MODEL, '-dev', 'none', '-ngl', '0', '-fit', 'off', '--no-warmup', '-c', '4096',
           '-np', '1', '--host', '127.0.0.1', '--port', str(SERVER_PORT)]
    server = start_server(cmd, {}, out / 'server.log')
    try:
        chats = {'short': json.loads((HERE / 'chats' / 'system_user.json').read_text(encoding='utf-8'))}
        for i, text in enumerate(json.loads((HERE / 'prompts' / 'greedy.json').read_text(encoding='utf-8'))):
            chats[f'greedy_{i:02d}'] = user_chat(text)
        for name, body in chats.items():
            prompt = post('/apply-template', body)['prompt']
            ids = post('/tokenize', {'content': prompt, 'add_special': True, 'parse_special': True})['tokens']
            (out / f'{name}.prompt.txt').write_bytes(prompt.encode('utf-8'))
            (out / f'{name}.tokens.txt').write_text(' '.join(map(str, ids)) + '\n')
            log(f'prompt {name}: {len(ids)} tokens')
    finally:
        server.terminate()
        server.wait()
    (out / 'run.txt').write_text(
        'command: ' + ' '.join(str(c) for c in cmd) + '\n'
        'short: POST /apply-template with chats/system_user.json; greedy_NN: POST /apply-template with one user '
        'message, prompts/greedy.json[NN]; then POST /tokenize {"content": prompt, "add_special": true, '
        '"parse_special": true} -> <name>.tokens.txt\n')


def step_dump(name):
    prompt, opts = DUMPS[name]
    out = OUT / 'dump' / name
    # start empty so that no stale file reaches the manifest
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    t0 = time.time()
    rel = lambda p: p.relative_to(REPO) if p.is_relative_to(REPO) else p
    run(['flock', GPU_LOCK, rel(DUMPER), '--out', out, '--prompt', rel(prompt), *opts, '--', *MODEL_ARGS],
        env=DUMP_ENV, cwd=REPO)
    log(f'dump {name}: {time.time() - t0:.1f} s')


def greedy_run(ids):
    """Greedy-decodes up to GREEDY_TOKENS tokens after the prompt ids, stopping at an end-of-generation token (an
    ignored EOS would mask the argmax, which the engine never does); returns the tokens and, per step, the top-2 ids
    and log-probabilities (llama-server's pre-sampling softmax over the logits)."""
    r = post('/completion', {'prompt': ids, 'n_predict': GREEDY_TOKENS, 'temperature': 0, 'n_probs': 2,
                             'return_tokens': True, 'cache_prompt': False, 'post_sampling_probs': False,
                             'samplers': ['top_k'], 'top_k': 1})
    steps = []
    for p in r['completion_probabilities']:
        top = p['top_logprobs']
        steps.append({'id': p['id'], 'top': [[t['id'], t['logprob']] for t in top]})
    tokens = r['tokens']
    if not 0 < len(tokens) <= GREEDY_TOKENS or len(steps) != len(tokens):
        sys.exit(f'greedy: got {len(tokens)} tokens and {len(steps)} probability steps, expected at most '
                 f'{GREEDY_TOKENS}')
    for t, s in zip(tokens, steps):
        if t != s['id'] or s['top'][0][0] != t:
            sys.exit(f'greedy: token {t} is not the top-1 of its step {s}')
    return tokens, steps


def step_greedy():
    out = OUT / 'greedy'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    prompts = {}
    for p in sorted((OUT / 'prompts').glob('greedy_*.tokens.txt')):
        prompts[p.name.removesuffix('.tokens.txt')] = [int(t) for t in p.read_text().split()]
    if len(prompts) != 20:
        sys.exit(f'greedy: {len(prompts)} rendered greedy prompts, expected 20 (run the prompts step)')
    cmd = [BIN / 'llama-server', *MODEL_ARGS, '-np', '1', '--host', '127.0.0.1', '--port', str(SERVER_PORT)]
    # the lock is held here, not by a flock child: terminating flock would leave the server running
    lock = open(GPU_LOCK, 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    server = start_server(cmd, GPU_ENV, out / 'server.log')
    try:
        long_ids = post('/tokenize', {'content': (HERE / 'prompts' / 'dflash_8k.txt').read_text(encoding='utf-8'),
                                      'add_special': True, 'parse_special': True})['tokens']
        prompts['long_8k'] = long_ids
        for name, ids in prompts.items():
            t0 = time.time()
            tokens, steps = greedy_run(ids)
            record = {'prompt': ids, 'tokens': tokens, 'steps': steps}
            log(f'greedy {name}: {len(tokens)} tokens, last {tokens[-1]}')
            (out / f'{name}.json').write_text(json.dumps(record) + '\n')
            margins = [s['top'][0][1] - s['top'][1][1] for s in steps if len(s['top']) > 1]
            log(f'greedy {name}: {len(ids)} prompt tokens, {time.time() - t0:.1f} s, smallest top-2 margin '
                f'{min(margins):.2e}')
    finally:
        server.terminate()
        server.wait()
        lock.close()
    (out / 'run.txt').write_text(
        'command: flock /tmp/automoe-gpu.lock, CUDA_VISIBLE_DEVICES=0 ' + ' '.join(str(c) for c in cmd) + '\n'
        f'requests: POST /completion {{prompt: token ids, n_predict: {GREEDY_TOKENS}, temperature: 0, n_probs: 2, '
        'return_tokens, cache_prompt false, samplers [top_k], top_k 1}} (stops at end of generation); steps[i].top = the top-2 '
        '[id, logprob] of the softmax over step i\'s logits. greedy_NN: prompts/greedy_NN.tokens.txt; long_8k: '
        'prompts/dflash_8k.txt tokenized with BOS\n')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def step_manifest():
    files = [p for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix != '.log'
             and p.relative_to(OUT).parts[0] in ('prompts', 'dump', 'greedy')]
    MANIFEST.write_text(''.join(f'{sha256(p)}  {p.relative_to(DATA)}\n' for p in files))
    log(f'manifest: {len(files)} entries for {FIX}')


STEPS = ['build', 'prompts', 'short', 'code', 'long', 'greedy', 'manifest']


def main():
    steps = sys.argv[1:] or STEPS
    for s in steps:
        if s not in STEPS:
            sys.exit(f'unknown step {s}; steps: {" ".join(STEPS)}')
    for s in steps:
        if s in DUMPS:
            step_dump(s)
        else:
            globals()[f'step_{s}']()


if __name__ == '__main__':
    main()
