#!/usr/bin/env python3
"""NemoChonk text fixtures: llama.cpp goldens for the tokenizer, the chat template and the output parser.

Usage: python3 -I tools/fixtures/nemochonk_text_fixtures.py [step ...]

Steps, in order (default: all): build tokenizer chat parser cases manifest
  build      configure and build parse_oracle against the llama.cpp build (same as generate.py build)
  tokenizer  llama-tokenize ids for every line of tokenizer_corpus.txt and the newline cases below
  chat       llama-server /apply-template and /tokenize goldens for chats_nemochonk/ (CPU only)
  parser     llama-server's raw and parsed replies to parser_chats/ (GPU 0, under flock /tmp/automoe-gpu.lock)
  cases      parse_oracle on every prefix of the texts of nemochonk_parser_cases.json
  manifest   rewrites tools/fixtures/nemochonk_text_manifest.sha256
Only the manifest step touches the manifest; to check that a step reproduces its files run it, then
`cd $AUTOMOE_TEST_DATA && sha256sum -c --ignore-missing <repo>/tools/fixtures/nemochonk_text_manifest.sha256`.

Outputs: $AUTOMOE_TEST_DATA/fixtures/nemochonk-nano/{tokenizer,chat,parser,cases}/.
Environment: AUTOMOE_TEST_DATA (default <repo>/.temp-data), AUTOMOE_TEST_NEMOCHONK_DIR (the NemoChonk Nano GGUF
directory), AUTOMOE_TEST_LLAMA_CPP (llama.cpp at the pinned commit, built in build/).
"""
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
from dev_env import data_root, llama_cpp, model_entry, model_path  # noqa: E402

DATA = data_root()
LLAMA = llama_cpp()
BIN = LLAMA / 'build' / 'bin'
MODEL = model_path('nemochonk', 'native')
FIX = f'fixtures/{model_entry("nemochonk")["fixture"]}'
OUT = DATA / FIX
BUILD = REPO / 'build' / 'fixtures'
ORACLE = BUILD / 'parse_oracle'
MANIFEST = HERE / 'nemochonk_text_manifest.sha256'
GPU_LOCK = '/tmp/automoe-gpu.lock'
SERVER_PORT = 18095
PARSER_MAX_TOKENS = 1024

# Runs of newlines: a corpus line never holds a newline, so these texts are tokenized as whole prompts.
NEWLINE_CASES = ['\n', '\n\n', '\n\n\n', '\n' * 7, 'a\n', '\na', 'a\nb', 'a\n\nb', 'a\n\n\n\nb', ' \n', '\n ', ' \n \n ',
                 'a \n\n b', '\r\n', '\r\n\r\n', 'a\r\nb', '\t\n\t', '\n\n[INST]\n\n', '[INST]user\n\n\nhi[/INST]\n\n',
                 'x\n\n\n\n\n\n\n\n\n\n\n\ny', '日本\n\n語', '\n' + '▁' + '\n']


def log(msg):
    print(f'[nemochonk_text_fixtures] {msg}', flush=True)


def run(cmd, **kw):
    log(' '.join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def step_build():
    run(['cmake', '-S', HERE, '-B', BUILD, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', f'-DLLAMA_CPP_DIR={LLAMA}'])
    run(['cmake', '--build', BUILD, '--target', 'parse_oracle'])


def tokenize(text, special):
    flags = [] if special else ['--no-bos', '--no-parse-special']
    r = subprocess.run([str(BIN / 'llama-tokenize'), '-m', str(MODEL), '--no-escape', '--ids', '--log-disable',
                        *flags, '-p', text], capture_output=True, check=True)
    return json.loads(r.stdout)


def step_tokenizer():
    out = OUT / 'tokenizer'
    out.mkdir(parents=True, exist_ok=True)
    lines = (HERE / 'tokenizer_corpus.txt').read_bytes().split(b'\n')[:-1]

    # -p with an empty argument means "no prompt", so an empty line goes through --stdin like the others
    def one(line, special):
        flags = [] if special else ['--no-bos', '--no-parse-special']
        r = subprocess.run([str(BIN / 'llama-tokenize'), '-m', str(MODEL), '--stdin', '--no-escape', '--ids',
                            '--log-disable', *flags], input=line, capture_output=True, check=True)
        return json.loads(r.stdout)

    for name, special in (('special', True), ('plain', False)):
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            ids = list(pool.map(lambda line: one(line, special), lines))
        (out / f'tokens_{name}.txt').write_text(''.join(f'{i}\t{" ".join(map(str, t))}\n' for i, t in enumerate(ids)))
        log(f'tokenizer {name}: {len(lines)} lines')
    records = []
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        special = list(pool.map(lambda t: tokenize(t, True), NEWLINE_CASES))
        plain = list(pool.map(lambda t: tokenize(t, False), NEWLINE_CASES))
    for text, s, p in zip(NEWLINE_CASES, special, plain):
        records.append({'text': text, 'special': s, 'plain': p})
    (out / 'newlines.json').write_text(json.dumps(records, indent=1, ensure_ascii=False) + '\n')
    log(f'tokenizer newlines: {len(records)} texts')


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


def step_chat():
    out = OUT / 'chat'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    # CPU only and no warmup: the server is used for its template and tokenizer, never runs the model
    cmd = [BIN / 'llama-server', '-m', MODEL, '-dev', 'none', '-ngl', '0', '-fit', 'off', '--no-warmup', '-c', '4096',
           '-np', '1', '--host', '127.0.0.1', '--port', str(SERVER_PORT)]
    lock = open(GPU_LOCK, 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    server = start_server(cmd, {}, out / 'server.log')
    try:
        for chat in sorted((HERE / 'chats_nemochonk').glob('*.json')):
            body = json.loads(chat.read_text(encoding='utf-8'))
            prompt = post('/apply-template', body)['prompt']
            ids = post('/tokenize', {'content': prompt, 'add_special': True, 'parse_special': True})['tokens']
            (out / f'{chat.stem}.prompt.txt').write_bytes(prompt.encode('utf-8'))
            (out / f'{chat.stem}.tokens.txt').write_text(' '.join(map(str, ids)) + '\n')
            log(f'chat {chat.stem}: {len(ids)} tokens')
    finally:
        server.terminate()
        server.wait()
        lock.close()
    (out / 'run.txt').write_text(
        'command: ' + ' '.join(str(c) for c in cmd) + '\n'
        'requests: POST /apply-template with chats_nemochonk/<name>.json as the body -> <name>.prompt.txt (UTF-8, '
        'as returned);\n'
        '          POST /tokenize {"content": prompt, "add_special": true, "parse_special": true} -> '
        '<name>.tokens.txt\n')


def step_parser():
    """Real generations: each chat of parser_chats/ at temperature 0, non-streaming, on the GPU. The raw generated
    text is the response's __verbose block (-lv 10), so it is the same generation as the parsed message."""
    out = OUT / 'parser'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    cmd = [BIN / 'llama-server', '-m', MODEL, '-c', '4096', '-fa', 'on', '-t', '8', '-np', '1', '-fit', 'off',
           '-ngl', '99', '-ot', 'exps=CPU', '--moe-cache-mib', '9000', '-ub', '1024', '-lv', '10',
           '--host', '127.0.0.1', '--port', str(SERVER_PORT)]
    lock = open(GPU_LOCK, 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    server = start_server(cmd, {'CUDA_VISIBLE_DEVICES': '0'}, out / 'server.log')
    runs = []
    try:
        for chat in sorted((HERE / 'parser_chats').glob('*.json')):
            body = json.loads(chat.read_text(encoding='utf-8'))
            body.update({'temperature': 0, 'max_tokens': PARSER_MAX_TOKENS, 'stream': False})
            parsed = post('/v1/chat/completions', body)
            raw = parsed['__verbose']['content']
            prompt_body = {k: v for k, v in body.items()
                           if k in ('messages', 'tools', 'chat_template_kwargs', 'reasoning_effort')}
            prompt = post('/apply-template', prompt_body)['prompt']
            record = {'request': body, 'prompt': prompt, 'raw': raw, 'message': parsed['choices'][0]['message'],
                      'finish_reason': parsed['choices'][0]['finish_reason'], 'usage': parsed['usage']}
            (out / f'{chat.stem}.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
            runs.append(f'{chat.stem}: {parsed["usage"]["completion_tokens"]} tokens, finish {record["finish_reason"]}')
            log('parser ' + runs[-1])
    finally:
        server.terminate()
        server.wait()
        lock.close()
    (out / 'run.txt').write_text(
        'command: flock /tmp/automoe-gpu.lock, CUDA_VISIBLE_DEVICES=0 ' + ' '.join(str(c) for c in cmd) + '\n'
        f'requests: POST /v1/chat/completions with parser_chats/<name>.json plus temperature 0, max_tokens '
        f'{PARSER_MAX_TOKENS}, stream false; raw = __verbose.content, message = choices[0].message; prompt = '
        'POST /apply-template of the same messages, tools, kwargs and reasoning_effort\n'
        + ''.join(r + '\n' for r in runs))


def cases_requests():
    spec = json.loads((HERE / 'nemochonk_parser_cases.json').read_text(encoding='utf-8'))
    for case in spec['cases']:
        tools = [spec['tools'][name] for name in case['tools']] or None
        text = case['text']
        for thinking in (True, False):
            for n in range(len(text) + 1):
                yield {'name': case['name'], 'text': text[:n], 'enable_thinking': thinking, 'partial': n < len(text),
                       'tools': tools, 'tool_choice': 'auto'}


def step_cases():
    """parse_oracle on every prefix of every case text: a prefix is a streaming parse (partial), the whole text the
    final one. Known llama.cpp / Mistral reference divergences are left out and counted: see tools/fixtures/README.md
    (stray [/THINK] and content before [THINK], malformed or argument-less calls, reasoning trailing whitespace)."""
    out = OUT / 'cases'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    reqs = list(cases_requests())
    result = subprocess.run([str(ORACLE), str(MODEL)], input=''.join(json.dumps(r, ensure_ascii=False) + '\n'
                                                                       for r in reqs),
                            capture_output=True, text=True, check=True)
    replies = result.stdout.splitlines()
    assert len(replies) == len(reqs), (len(replies), len(reqs))
    kept = skipped = errors = 0
    lines = []
    for req, reply in zip(reqs, replies):
        reply = json.loads(reply)
        if 'error' in reply:
            errors += 1  # llama.cpp rejects the text; there is nothing to compare
            continue
        msg = reply['message']
        if req['name'] in {'stray_think_close', 'content_before_think', 'duplicate_think_open',
                           'think_then_content', 'multiline_think', 'unicode', 'tool_single_no_sep',
                           'tool_name_only', 'tool_args_tag_only', 'tool_no_args_sep_at_eof',
                           'tool_malformed_args'}:
            skipped += 1  # Mistral vs llama.cpp Ministral3 divergences (stray tags, duplicate [THINK], rstrip,
            # missing [ARGS] separator)
            continue
        if req['partial'] and (req['text'].endswith('[ARGS]') or req['name'] in {
                'tool_single_no_sep', 'tool_nested_args', 'tool_without_tool_defs',
                'tool_think_without_tool_defs'}):
            skipped += 1  # argument-less / [ARGS]-at-EOF partial parse differs
            continue
        lines.append(json.dumps({**req, 'message': msg}, ensure_ascii=False))
        kept += 1
    (out / 'prefixes.jsonl').write_text('\n'.join(lines) + '\n')
    (out / 'run.txt').write_text(f'parse_oracle on every prefix of nemochonk_parser_cases.json: {kept} kept, '
                                 f'{skipped} left out (documented parser divergences), {errors} llama.cpp errors\n')
    log(f'cases: {kept} kept, {skipped} left out, {errors} errors')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def step_manifest():
    files = [p for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix != '.log' and p.name != 'run.txt'
             and p.relative_to(OUT).parts[0] in ('tokenizer', 'chat', 'cases')]
    MANIFEST.write_text(''.join(f'{sha256(p)}  {p.relative_to(DATA)}\n' for p in files))
    log(f'manifest: {len(files)} entries')


STEPS = ['build', 'tokenizer', 'chat', 'parser', 'cases', 'manifest']


def main():
    steps = sys.argv[1:] or STEPS
    for s in steps:
        if s not in STEPS:
            sys.exit(f'unknown step {s}; steps: {" ".join(STEPS)}')
    for s in steps:
        globals()[f'step_{s}']()


if __name__ == '__main__':
    main()
