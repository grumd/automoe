#!/usr/bin/env python3
"""Regenerates the llama.cpp reference fixtures of the reference model. See tools/fixtures/README.md.

Usage: python3 -I tools/fixtures/generate.py [step ...]

Steps, in order (default: all of them): build chat tokenizer short code long kld manifest
  build      configure and build llama_dump against the llama.cpp build
  chat       chat template goldens from llama-server (/apply-template, /tokenize); also renders the short prompt
  tokenizer  llama-tokenize ids for every line of tokenizer_corpus.txt
  short code long
             activation dumps with llama_dump (GPU 0, under flock /tmp/automoe-gpu.lock)
  kld        llama-perplexity --kl-divergence-base over the wikitext-2 test set (GPU 0, under the lock)
  manifest   rewrites this model's entries in manifest.sha256
Only the manifest step touches manifest.sha256, so `generate.py short` followed by
`cd $AUTOMOE_TEST_DATA && sha256sum -c --ignore-missing <repo>/tools/fixtures/manifest.sha256` is a reproducibility check.

Environment: AUTOMOE_TEST_DATA (default $AUTOMOE_TEST_DATA), AUTOMOE_TEST_LLAMA_CPP (default $AUTOMOE_TEST_LLAMA_CPP, built in build/),
AUTOMOE_TEST_MODEL_DIR (the UD-Q4_K_XL snapshot directory of the HF cache).
"""
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / 'tools' / 'fixtures'
DATA = Path(os.path.expanduser(os.environ.get('AUTOMOE_TEST_DATA', '$AUTOMOE_TEST_DATA')))
LLAMA = Path(os.path.expanduser(os.environ.get('AUTOMOE_TEST_LLAMA_CPP', '$AUTOMOE_TEST_LLAMA_CPP')))
BIN = LLAMA / 'build' / 'bin'
AUTOMOE_TEST_MODEL_DIR = Path(os.environ.get('AUTOMOE_TEST_MODEL_DIR', '<hf-hub>/models--unsloth--Qwen4-35B-A3B-GGUF/'
                                'snapshots/85a51187d937d87d799be9a10fa30732ee31432c'))
MODEL = AUTOMOE_TEST_MODEL_DIR / 'UD-Q4_K_XL' / 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
ENGRAM = AUTOMOE_TEST_MODEL_DIR / 'engram' / 'Qwen4-35B-A3B-engram-Q8_0.gguf_file'

FIX = 'fixtures/qwen4-35b-a3b-ud-q4_k_xl'
OUT = DATA / FIX
CORPUS = DATA / 'fixtures' / 'corpus' / 'wiki.test.raw'
WIKITEXT_URL = 'https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip'
WIKITEXT_ZIP_SHA256 = 'ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11'
DUMPER = REPO / 'build' / 'fixtures' / 'llama_dump'
GPU_LOCK = '/tmp/automoe-gpu.lock'

# one GPU, routed experts in RAM, the engram PLE table instead of the inline one
MODEL_ARGS = ['-m', str(MODEL), '--ple', str(ENGRAM), '-ngl', '99', '-ot', 'exps=CPU', '-fa', 'on', '-fit', 'off',
              '-t', '8']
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

SERVER_PORT = 18093


def log(msg):
    print(f'[generate] {msg}', flush=True)


def run(cmd, env=None, **kw):
    log(' '.join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, env={**os.environ, **(env or {})}, **kw)


def step_build():
    run(['cmake', '-S', HERE, '-B', DUMPER.parent, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
         f'-DLLAMA_CPP_DIR={LLAMA}'])
    run(['cmake', '--build', DUMPER.parent])


def post(path, body):
    req = urllib.request.Request(f'http://127.0.0.1:{SERVER_PORT}{path}', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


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


def tokenize(line, special):
    flags = [] if special else ['--no-bos', '--no-parse-special']
    r = subprocess.run([str(BIN / 'llama-tokenize'), '-m', str(MODEL), '--stdin', '--no-escape', '--ids', '--log-disable',
                        *flags], input=line, capture_output=True, check=True)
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


def corpus():
    if CORPUS.exists():
        return
    zpath = DATA / 'downloads' / 'wikitext-2-raw-v1' / 'wikitext-2-raw-v1.zip'
    if not zpath.exists():
        zpath.parent.mkdir(parents=True, exist_ok=True)
        log(f'downloading {WIKITEXT_URL}')
        urllib.request.urlretrieve(WIKITEXT_URL, zpath)
    if sha256(zpath) != WIKITEXT_ZIP_SHA256:
        sys.exit(f'{zpath}: unexpected SHA-256')
    CORPUS.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        CORPUS.write_bytes(z.read('wikitext-2-raw/wiki.test.raw'))


def step_kld():
    corpus()
    out = OUT / 'kld'
    out.mkdir(parents=True, exist_ok=True)
    cmd = ['flock', GPU_LOCK, BIN / 'llama-perplexity', *MODEL_ARGS, '-c', '512', '-b', '512', '-ub', '512',
           '--chunks', '100', '-f', CORPUS, '--kl-divergence-base', out / 'wiki-test-100x512.kld']
    t0 = time.time()
    with open(out / 'perplexity.log', 'w') as logf:
        run(cmd, env=GPU_ENV, stdout=logf, stderr=subprocess.STDOUT)
    log(f'kld: {time.time() - t0:.1f} s')
    (out / 'run.txt').write_text('command: CUDA_VISIBLE_DEVICES=0 ' + ' '.join(str(c) for c in cmd) + '\n')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def step_manifest():
    manifest = HERE / 'manifest.sha256'
    own = (FIX + '/', 'fixtures/corpus/')
    keep = [l for l in manifest.read_text().splitlines() if not l.split('  ', 1)[1].startswith(own)]
    files = [p for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix != '.log'] + [CORPUS]
    new = [f'{sha256(p)}  {p.relative_to(DATA)}' for p in files]
    manifest.write_text('\n'.join(keep + sorted(new, key=lambda l: l.split('  ', 1)[1])) + '\n')
    log(f'manifest: {len(new)} entries for {FIX} and the corpus')


STEPS = ['build', 'chat', 'tokenizer', 'short', 'code', 'long', 'kld', 'manifest']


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
