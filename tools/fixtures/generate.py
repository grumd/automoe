#!/usr/bin/env python3
"""Regenerates the llama.cpp reference fixtures of a model family. See tools/fixtures/README.md.

Usage: python3 -I tools/fixtures/generate.py [--model qwen4|gemma4|nemochonk] [step ...]

Steps, in order (default: all of them): build chat tokenizer parser short code long manifest
  build      configure and build llama_dump and parse_oracle against the llama.cpp build
  chat       chat template goldens from llama-server (/apply-template, /tokenize); also renders the short prompt
  tokenizer  llama-tokenize ids for every line of tokenizer_corpus.txt
  parser     output parser oracle: llama-server's raw and parsed replies to parser_chats/ (GPU 0, under the lock)
  short code long
             activation dumps with llama_dump (GPU 0, under flock /tmp/automoe-gpu.lock)
  manifest   rewrites this model's entries in manifest.sha256
Only the manifest step touches the manifest files (manifest.sha256 for qwen4; the two Gemma manifests with --model
gemma4), so `generate.py short` followed by
`cd $AUTOMOE_TEST_DATA && sha256sum -c --ignore-missing <repo>/tools/fixtures/manifest.sha256` is a reproducibility
check.

With --model gemma4 the steps dispatch to tools/fixtures/gemma4_model_fixtures.py and
tools/fixtures/gemma4_text_fixtures.py (which keep working standalone); Gemma's steps are:
build prompts tokenizer chat parser short code long greedy cases manifest.
With --model nemochonk they dispatch to tools/fixtures/nemochonk_{model,text,vision}_fixtures.py; NemoChonk's steps
are: build prompts tokenizer chat parser short code long greedy vision cases manifest (vision is skipped when no
mmproj-*.gguf is configured). The qwen4 steps are unchanged.

Environment: AUTOMOE_TEST_DATA (default <repo>/.temp-data), AUTOMOE_TEST_LLAMA_CPP (a llama.cpp checkout at the
pinned commit, built in build/), AUTOMOE_TEST_MODEL_DIR, AUTOMOE_TEST_GEMMA4_DIR or AUTOMOE_TEST_NEMOCHONK_DIR (the
model snapshot directory).
"""
import argparse
import concurrent.futures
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
sys.path.insert(0, str(HERE))
from dev_env import data_root, llama_cpp, model_entry, model_path  # noqa: E402

GPU_LOCK = '/tmp/automoe-gpu.lock'
PARSER_MAX_TOKENS = 1024
SERVER_PORT = 18093

# qwen4 globals, filled by configure_qwen4() so that --model gemma4 does not need AUTOMOE_TEST_MODEL_DIR.
DATA = LLAMA = BIN = MODEL = ENGRAM = FIX = OUT = DUMPER = None
MODEL_ARGS = GPU_ENV = DUMP_ENV = DUMPS = None


def log(msg):
    print(f'[generate] {msg}', flush=True)


def run(cmd, env=None, **kw):
    log(' '.join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, env={**os.environ, **(env or {})}, **kw)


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


# -------------------------------------------------------------------------------------------------------- qwen4

def configure_qwen4():
    global DATA, LLAMA, BIN, MODEL, ENGRAM, FIX, OUT, DUMPER, MODEL_ARGS, GPU_ENV, DUMP_ENV, DUMPS
    DATA = data_root()
    LLAMA = llama_cpp()
    BIN = LLAMA / 'build' / 'bin'
    entry = model_entry('qwen4')
    MODEL = model_path('qwen4', 'q4')
    ENGRAM = model_path('qwen4', 'engram')
    FIX = f'fixtures/{entry["fixture"]}'
    OUT = DATA / FIX
    DUMPER = REPO / 'build' / 'fixtures' / 'llama_dump'
    # one GPU, routed experts in RAM, the engram PLE table instead of the inline one
    MODEL_ARGS = ['-m', str(MODEL), '--ple', str(ENGRAM), '-ngl', '99', '-ot', 'exps=CPU', '-fa', 'on',
                  '-fit', 'off', '-t', '8']
    GPU_ENV = {'CUDA_VISIBLE_DEVICES': '0'}
    # Dumps run with CUDA op fusion off. The callback stops the graph at every dumped node, which breaks the fusions
    # across it, so with fusion on the values of a tensor would depend on which other tensors are dumped.
    DUMP_ENV = {**GPU_ENV, 'GGML_CUDA_DISABLE_FUSION': '1'}
    DUMPS = {
        # name: (prompt, dumper options, context, ubatch = batch)
        'short': (OUT / 'chat' / 'system_user.prompt.txt', [], 4096, 4096),
        'code': (HERE / 'prompts' / 'code.txt',
                 ['--names', r'^(layer_inp|ffn_out|attn_output|linear_attn_out|l_last)-[0-9]+$|^result_output$',
                  '--outputs', '64', '--edge', '64'], 4096, 4096),
        # a 16384-token ubatch needs a 17.3 GB compute buffer, more than one 20 GB GPU has left
        'long': (HERE / 'prompts' / 'long.txt',
                 ['--names', r'^l_last-[0-9]+$|^result_output$', '--outputs', '64', '--edge', '64'], 16384, 8192),
    }


def step_build():
    run(['cmake', '-S', HERE, '-B', DUMPER.parent, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
         f'-DLLAMA_CPP_DIR={LLAMA}'])
    run(['cmake', '--build', DUMPER.parent])


def step_chat():
    out = OUT / 'chat'
    out.mkdir(parents=True, exist_ok=True)
    # CPU only and no warmup: the server is used for its template and tokenizer, never runs the model
    cmd = [BIN / 'llama-server', '-m', MODEL, '-dev', 'none', '-ngl', '0', '-fit', 'off', '--no-warmup', '-c', '4096',
           '-np', '1', '--host', '127.0.0.1', '--port', str(SERVER_PORT)]
    log(' '.join(str(c) for c in cmd))
    server = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(600):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{SERVER_PORT}/health') as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            if server.poll() is not None:
                sys.exit('llama-server exited during startup')
            time.sleep(0.5)
        else:
            sys.exit(f'llama-server not healthy on port {SERVER_PORT} after 300 s')
        for chat in sorted((HERE / 'chats').glob('*.json')):
            body = json.loads(chat.read_text(encoding='utf-8'))
            prompt = post('/apply-template', body)['prompt']
            ids = post('/tokenize', {'content': prompt, 'add_special': True, 'parse_special': True})['tokens']
            (out / f'{chat.stem}.prompt.txt').write_bytes(prompt.encode('utf-8'))
            (out / f'{chat.stem}.tokens.txt').write_text(' '.join(map(str, ids)) + '\n')
            log(f'chat {chat.stem}: {len(ids)} tokens')
    finally:
        server.terminate()
        server.wait()
    (out / 'run.txt').write_text(
        'command: ' + ' '.join(str(c) for c in cmd) + '\n'
        'requests: POST /apply-template with chats/<name>.json as the body -> <name>.prompt.txt (UTF-8, as returned);\n'
        '          POST /tokenize {"content": prompt, "add_special": true, "parse_special": true} -> <name>.tokens.txt\n')


def step_parser():
    """The output parser oracle: each chat of parser_chats/ at temperature 0, non-streaming, on the GPU.
    The raw generated text comes from the response's __verbose block (-lv 10), so it is the same generation as the
    parsed message. A second request with reasoning_format none checks that the generation repeats."""
    out = OUT / 'parser'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    cmd = [BIN / 'llama-server', *MODEL_ARGS[:4], '-c', '16384', '-fa', 'on', '-t', '8', '-np', '1',
           '-fit', 'off', '-ngl', '99', '-cmoe', '--moe-cache-mib', '9000', '-ub', '1024', '-lv', '10',
           '--host', '127.0.0.1', '--port', str(SERVER_PORT)]
    # the lock is held here, not by a flock child: terminating flock would leave the server running
    lock = open(GPU_LOCK, 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    server = start_server(cmd, GPU_ENV, out / 'server.log')
    runs = []
    try:
        for chat in sorted((HERE / 'parser_chats').glob('*.json')):
            body = json.loads(chat.read_text(encoding='utf-8'))
            body.update({'temperature': 0, 'max_tokens': PARSER_MAX_TOKENS, 'stream': False})
            parsed = post('/v1/chat/completions', body)
            raw = parsed['__verbose']['content']
            none = post('/v1/chat/completions', {**body, 'reasoning_format': 'none'})
            record = {'request': body, 'raw': raw, 'message': parsed['choices'][0]['message'],
                      'finish_reason': parsed['choices'][0]['finish_reason'], 'usage': parsed['usage'],
                      'repeat_raw_equal': none['__verbose']['content'] == raw,
                      'none_message': none['choices'][0]['message']}
            (out / f'{chat.stem}.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
            runs.append(f'{chat.stem}: {parsed["usage"]["completion_tokens"]} tokens, '
                        f'finish {record["finish_reason"]}, repeat equal {record["repeat_raw_equal"]}')
            log('parser ' + runs[-1])
    finally:
        server.terminate()
        server.wait()
        lock.close()
    (out / 'run.txt').write_text(
        'command: flock /tmp/automoe-gpu.lock, CUDA_VISIBLE_DEVICES=0 ' + ' '.join(str(c) for c in cmd) + '\n'
        f'requests: POST /v1/chat/completions with parser_chats/<name>.json plus temperature 0, max_tokens '
        f'{PARSER_MAX_TOKENS}, stream false; raw = __verbose.content, message = choices[0].message; then the same '
        'with reasoning_format none (none_message, repeat_raw_equal)\n' + ''.join(r + '\n' for r in runs))


def tokenize(line, special):
    flags = [] if special else ['--no-bos', '--no-parse-special']
    r = subprocess.run([str(BIN / 'llama-tokenize'), '-m', str(MODEL), '--stdin', '--no-escape', '--ids',
                        '--log-disable', *flags], input=line, capture_output=True, check=True)
    return json.loads(r.stdout)


def step_tokenizer():
    out = OUT / 'tokenizer'
    out.mkdir(parents=True, exist_ok=True)
    # split on \n only: the corpus has \r, \v, \f and U+2028 inside lines
    lines = (HERE / 'tokenizer_corpus.txt').read_bytes().split(b'\n')[:-1]
    for name, special in (('special', True), ('plain', False)):
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            ids = list(pool.map(lambda line: tokenize(line, special), lines))
        (out / f'tokens_{name}.txt').write_text(
            ''.join(f'{i}\t{" ".join(map(str, t))}\n' for i, t in enumerate(ids)))
        log(f'tokenizer {name}: {len(lines)} lines')


def step_dump(name):
    prompt, opts, n_ctx, n_ub = DUMPS[name]
    out = OUT / 'dump' / name
    # start empty so that no stale file reaches the manifest
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    t0 = time.time()
    # repo paths relative to the repo root, so that run.txt does not depend on the checkout location
    rel = lambda p: p.relative_to(REPO) if p.is_relative_to(REPO) else p
    run(['flock', GPU_LOCK, rel(DUMPER), '--out', out, '--prompt', rel(prompt), *opts, '--',
         *MODEL_ARGS, '-c', str(n_ctx), '-b', str(n_ub), '-ub', str(n_ub)], env=DUMP_ENV, cwd=REPO)
    log(f'dump {name}: {time.time() - t0:.1f} s')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def step_manifest():
    manifest = HERE / 'manifest.sha256'
    own = FIX + '/'
    keep = [l for l in manifest.read_text().splitlines() if not l.split('  ', 1)[1].startswith(own)]
    files = [p for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix != '.log']
    new = [f'{sha256(p)}  {p.relative_to(DATA)}' for p in files]
    manifest.write_text('\n'.join(keep + sorted(new, key=lambda l: l.split('  ', 1)[1])) + '\n')
    log(f'manifest: {len(new)} entries for {FIX}')


STEPS = ['build', 'chat', 'tokenizer', 'parser', 'short', 'code', 'long', 'manifest']


def run_qwen4(steps):
    configure_qwen4()
    for s in steps:
        if s not in STEPS:
            sys.exit(f'unknown step {s}; steps: {" ".join(STEPS)}')
    for s in steps:
        if s in DUMPS:
            step_dump(s)
        else:
            globals()[f'step_{s}']()


# -------------------------------------------------------------------------------------------------------- gemma4

GEMMA4_STEPS = ['build', 'prompts', 'tokenizer', 'chat', 'parser', 'short', 'code', 'long', 'greedy', 'cases',
                'manifest']


def run_gemma4(steps):
    import gemma4_model_fixtures as model_fx
    import gemma4_text_fixtures as text_fx
    for s in steps:
        if s not in GEMMA4_STEPS:
            sys.exit(f'unknown step {s} for gemma4; steps: {" ".join(GEMMA4_STEPS)}')
    dispatch = {
        'build': [(model_fx.step_build, ()), (text_fx.step_build, ())],
        'prompts': [(model_fx.step_prompts, ())],
        'tokenizer': [(text_fx.step_tokenizer, ())],
        'chat': [(text_fx.step_chat, ())],
        'parser': [(text_fx.step_parser, ())],
        'greedy': [(model_fx.step_greedy, ())],
        'cases': [(text_fx.step_cases, ())],
        'manifest': [(model_fx.step_manifest, ()), (text_fx.step_manifest, ())],
    }
    for s in steps:
        if s in model_fx.DUMPS:
            model_fx.step_dump(s)
        else:
            for fn, args in dispatch[s]:
                fn(*args)


# ---------------------------------------------------------------------------------------------------- nemochonk

NEMOCHONK_STEPS = ['build', 'prompts', 'tokenizer', 'chat', 'parser', 'short', 'code', 'long', 'greedy', 'vision',
                   'cases', 'manifest']


def run_nemochonk(steps):
    import nemochonk_model_fixtures as model_fx
    import nemochonk_text_fixtures as text_fx
    import nemochonk_vision_fixtures as vision_fx
    for s in steps:
        if s not in NEMOCHONK_STEPS:
            sys.exit(f'unknown step {s} for nemochonk; steps: {" ".join(NEMOCHONK_STEPS)}')
    has_vision = any(model_fx.MODEL.parent.glob('mmproj*.gguf'))
    dispatch = {
        'build': [(model_fx.step_build, ()), (text_fx.step_build, ())] + ([(vision_fx.step_build, ([],))] if has_vision else []),
        'prompts': [(model_fx.step_prompts, ())],
        'tokenizer': [(text_fx.step_tokenizer, ())],
        'chat': [(text_fx.step_chat, ())],
        'parser': [(text_fx.step_parser, ())],
        'greedy': [(model_fx.step_greedy, ())],
        'vision': [(vision_fx.step_fetch, ([],)), (vision_fx.step_run, ([],))],
        'cases': [(text_fx.step_cases, ())],
        'manifest': [(model_fx.step_manifest, ()), (text_fx.step_manifest, ())] +
                    ([(vision_fx.step_manifest, ([],))] if has_vision else []),
    }
    for s in steps:
        if s == 'vision' and not has_vision:
            log('nemochonk: no mmproj-*.gguf in AUTOMOE_TEST_NEMOCHONK_DIR; skipping vision step')
            continue
        if s in model_fx.DUMPS:
            model_fx.step_dump(s)
        else:
            for fn, args in dispatch[s]:
                fn(*args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', choices=('qwen4', 'gemma4', 'nemochonk'), default='qwen4',
                    help='model family (default qwen4)')
    ap.add_argument('steps', nargs='*', help='steps to run (default: all)')
    args = ap.parse_args()
    if args.model == 'gemma4':
        run_gemma4(args.steps or GEMMA4_STEPS)
    elif args.model == 'nemochonk':
        run_nemochonk(args.steps or NEMOCHONK_STEPS)
    else:
        run_qwen4(args.steps or STEPS)


if __name__ == '__main__':
    main()
