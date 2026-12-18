#!/usr/bin/env python3
"""Golden-output regression harness: records greedy outputs and last-prefill logits of an automoe binary across a
set of server configurations, and compares two recordings bit-for-bit.

  python3 -I tools/dev/golden.py record --bin build/release/bin/automoe --out DIR [--model qwen4|gemma4|nemochonk]
        [--configs a,b] [--port 18200]
  python3 -I tools/dev/golden.py compare DIR_A DIR_B

Needs the environment of .env (AUTOMOE_TEST_MODEL_DIR for qwen4, AUTOMOE_TEST_GEMMA4_DIR for gemma4,
AUTOMOE_TEST_NEMOCHONK_DIR for nemochonk; vision configs also need AUTOMOE_TEST_VISION_IMAGES). Takes /tmp/automoe-gpu.lock for the whole record run. Every config writes
DIR/<config>.json and DIR/<config>.log (server log, including the speculative accept stats, which are part of the
golden record). `compare` checks the accept-stat counters parsed from the per-request speculate lines (timings
excluded) and the startup `memory plan:` / `speculative decoding:` lines (ms values masked). Recordings carry the
`model` family; old recordings without it are treated as qwen4. Standard library only.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import http.client
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dev_env import model_dir, model_entry, model_path, nemochonk_mmproj, nemochonk_mtp  # noqa: E402

PROMPTS = HERE.parent / 'bench' / 'prompts'
LOCK = '/tmp/automoe-gpu.lock'
MAX_TOKENS = 96
DEBUG_BASE = 'autotune=off'
SPEC_RE = re.compile(r'req \d+: speculate .*')
# request name -> file under AUTOMOE_TEST_VISION_IMAGES: the open images of tools/fixtures/vision_fixtures.py
VISION_IMAGES = {'landscape': 'san_juan_valley.jpg', 'chart': 'tornado_count_2019.png',
                 'small': 'kinsey_mess_hall.jpg'}

# name -> flags, request set, determinism. "deterministic": False downgrades differences between two runs of the same
# binary to a warning in `compare`. Keep this table honest: a config is marked only after two identical-binary runs
# differed and pinning did not help.
CONFIGS = {
    'base': {'flags': ['--gpus', '0'], 'requests': 'standard', 'deterministic': True},
    'tp2': {'flags': ['--gpus', '0,1'], 'requests': 'standard', 'deterministic': True},
    'mtp': {'flags': ['--gpus', '0', '--spec', 'mtp'], 'requests': 'standard', 'deterministic': True},
    'ngram': {'flags': ['--gpus', '0', '--spec', 'ngram'], 'requests': 'ngram', 'deterministic': True},
    'mtp_ngram': {'flags': ['--gpus', '0', '--spec', 'mtp,ngram'], 'requests': 'ngram', 'deterministic': True},
    'dflash': {'flags': ['--gpus', '0', '--spec', 'dflash', '--draft-model', '{draft}'], 'requests': 'standard',
               'deterministic': True},
    'tp2_mtp': {'flags': ['--gpus', '0,1', '--spec', 'mtp'], 'requests': 'standard', 'deterministic': True},
    'tp2_ngram': {'flags': ['--gpus', '0,1', '--spec', 'ngram'], 'requests': 'ngram', 'deterministic': True},
    'tp2_mtp_ngram': {'flags': ['--gpus', '0,1', '--spec', 'mtp,ngram'], 'requests': 'ngram', 'deterministic': True},
    'tp2_dflash': {'flags': ['--gpus', '0,1', '--spec', 'dflash', '--draft-model', '{draft}'], 'requests': 'standard',
                   'deterministic': True},
    'kvq8': {'flags': ['--gpus', '0', '--kv-cache-type', 'q8_0'], 'requests': 'standard', 'deterministic': True},
    'kvoffload': {'flags': ['--gpus', '0', '--kv-ram-offload', 'on'], 'requests': 'long', 'deterministic': True},
    'vision': {'flags': ['--gpus', '0'], 'extra_models': ['{mmproj}'], 'requests': 'vision', 'deterministic': True},
    'tp2_vision': {'flags': ['--gpus', '0,1'], 'extra_models': ['{mmproj}'], 'requests': 'vision',
                   'deterministic': True},
    'concurrent': {'flags': ['--gpus', '0'], 'requests': 'concurrent', 'deterministic': False,
                   'logits_comparable': False}  # batch composition follows request arrival timing,
}
# Gemma 4 is text-only and TP=1, with no MTP/DFlash or vision. kvq8 is defined for the Q8_0 KV kernel (G4); until
# then the server rejects it. The request sets are the text ones above (thinking off, as chat() sends).
GEMMA4_CONFIGS = {
    'base': {'flags': ['--gpus', '0'], 'requests': 'standard', 'deterministic': True},
    'ngram': {'flags': ['--gpus', '0', '--spec', 'ngram'], 'requests': 'ngram', 'deterministic': True},
    'concurrent': {'flags': ['--gpus', '0'], 'requests': 'concurrent', 'deterministic': False,
                   'logits_comparable': False},
    'kvq8': {'flags': ['--gpus', '0', '--kv-cache-type', 'q8_0'], 'requests': 'standard', 'deterministic': True},
}
# NemoChonk is text+vision+TP=2 with an optional separate MTP draft. Configs that need an optional model file name
# it in `requires`; the default record run takes only the configs whose required files are present.
NEMOCHONK_CONFIGS = {
    'base': {'flags': ['--gpus', '0'], 'requests': 'standard', 'deterministic': True},
    'tp2': {'flags': ['--gpus', '0,1'], 'requests': 'standard', 'deterministic': True},
    'ngram': {'flags': ['--gpus', '0', '--spec', 'ngram'], 'requests': 'ngram', 'deterministic': True},
    'tp2_ngram': {'flags': ['--gpus', '0,1', '--spec', 'ngram'], 'requests': 'ngram', 'deterministic': True},
    'kvq8': {'flags': ['--gpus', '0', '--kv-cache-type', 'q8_0'], 'requests': 'standard', 'deterministic': True},
    'concurrent': {'flags': ['--gpus', '0'], 'requests': 'concurrent', 'deterministic': False,
                   'logits_comparable': False},
    'vision': {'flags': ['--gpus', '0'], 'extra_models': ['{mmproj}'], 'requests': 'vision',
               'requires': ['mmproj', 'images'], 'deterministic': True},
    'tp2_vision': {'flags': ['--gpus', '0,1'], 'extra_models': ['{mmproj}'], 'requests': 'vision',
                   'requires': ['mmproj', 'images'], 'deterministic': True},
    'mtp': {'flags': ['--gpus', '0', '--spec', 'mtp', '--draft-model', '{mtp}'], 'requests': 'standard',
            'requires': ['mtp'], 'deterministic': True},
    'tp2_mtp': {'flags': ['--gpus', '0,1', '--spec', 'mtp', '--draft-model', '{mtp}'], 'requests': 'standard',
                'requires': ['mtp'], 'deterministic': True},
}
MODEL_CONFIGS = {'qwen4': CONFIGS, 'gemma4': GEMMA4_CONFIGS, 'nemochonk': NEMOCHONK_CONFIGS}


def die(msg):
    print(f'golden: {msg}', file=sys.stderr)
    sys.exit(2)


def env_paths(model='qwen4'):
    if model == 'gemma4':
        return {'model': model_dir('gemma4') / model_entry('gemma4')['q4']}
    if model == 'nemochonk':
        paths = {'model': model_path('nemochonk', 'native')}
        mmproj = nemochonk_mmproj()
        mtp = nemochonk_mtp()
        if mmproj is not None:
            paths['mmproj'] = mmproj
        if mtp is not None:
            paths['mtp'] = mtp
        images = os.environ.get('AUTOMOE_TEST_VISION_IMAGES')
        if images and all((Path(images) / f).is_file() for f in VISION_IMAGES.values()):
            paths['images'] = {name: Path(images) / f for name, f in VISION_IMAGES.items()}
        return paths
    root = os.environ.get('AUTOMOE_TEST_MODEL_DIR')
    if not root:
        die('AUTOMOE_TEST_MODEL_DIR is not set (source .env)')
    d = Path(root)
    paths = {
        'model': d / 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf',
        'ple': d / 'engram/Qwen4-35B-A3B-engram-BF16.gguf_file',
        'draft': d / 'MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf',
        'mmproj': d / 'mmproj-F16.gguf',
    }
    # the open reference images (tools/fixtures/vision_fixtures.py fetch)
    images = os.environ.get('AUTOMOE_TEST_VISION_IMAGES')
    if images and all((Path(images) / f).is_file() for f in VISION_IMAGES.values()):
        paths['images'] = {name: Path(images) / f for name, f in VISION_IMAGES.items()}
    return paths


# ---- prompts -------------------------------------------------------------------------------------------------

def corpus_slice(start_tokens, n_tokens):
    meta = json.loads((PROMPTS / 'offsets.json').read_text())
    data = (PROMPTS / 'corpus.txt').read_bytes()
    start = meta['offsets'][start_tokens // meta['step']]
    return data[start:start + round(n_tokens * meta['bytes_per_token'])].decode(errors='ignore')


def user(text):
    return {'role': 'user', 'content': text}


def standard_requests(p):
    long_text = corpus_slice(2048, 3000)
    turn1 = [user('Explain in two short paragraphs why the sky is blue.')]
    return [
        ('short', [user('What is the capital of Australia, and why was it chosen?')]),
        ('code', [user('Write a Python function that merges overlapping intervals, with a short docstring and '
                       'one usage example.')]),
        ('long3k', [user('Read the following text and summarize its plot in three sentences.\n\n' + long_text)]),
        ('multi_t1', turn1),
        ('multi_t2', None),  # built from multi_t1's answer so that turn 2 reuses turn 1's prefix
        ('multi_t3', None),
    ]


def ngram_requests(p):
    para = ('The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. '
            'How vexingly quick daft zebras jump. ')
    return [
        ('repeat', [user('Repeat the following text exactly, five times, without any commentary:\n\n' + para * 3)]),
        ('list', [user('Count from 1 to 40 with one number per line, then repeat the same list once more.')]),
        ('short', [user('What is the capital of Australia, and why was it chosen?')]),
    ]


def long_requests(p):
    return [
        ('short', [user('Name three prime numbers above one hundred.')]),
        ('long6k', [user('Read the following text and summarize it in three sentences.\n\n' + corpus_slice(4096, 6000))]),
    ]


def vision_requests(p):
    if 'images' not in p:
        die(f'the vision images are missing from AUTOMOE_TEST_VISION_IMAGES ({", ".join(VISION_IMAGES.values())}; '
            'run tools/fixtures/vision_fixtures.py fetch)')
    out = []
    for name, path in p['images'].items():
        content = [{'type': 'image_url', 'image_url': {'url': 'file://' + str(path)}},
                   {'type': 'text', 'text': 'Describe this image in detail.'}]
        out.append((name, [{'role': 'user', 'content': content}]))
    return out + [('text_after', [user('What is the capital of Australia?')])]


def concurrent_requests(p):
    return [
        ('c_short', [user('What is the capital of Australia, and why was it chosen?')]),
        ('c_code', [user('Write a Python function that merges overlapping intervals, with a short docstring.')]),
        ('c_long', [user('Summarize the following text in three sentences.\n\n' + corpus_slice(1024, 1500))]),
    ]


REQUEST_SETS = {'standard': standard_requests, 'ngram': ngram_requests, 'long': long_requests,
                'vision': vision_requests, 'concurrent': concurrent_requests}


# ---- server --------------------------------------------------------------------------------------------------

def http_json(port, method, path, body=None, timeout=3600):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        conn.request(method, path, body=None if body is None else json.dumps(body),
                     headers={'Content-Type': 'application/json'})
        r = conn.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f'{method} {path}: HTTP {r.status}: {data[:500]!r}')
        return json.loads(data)
    finally:
        conn.close()


def chat(port, model, messages):
    body = {'model': model, 'messages': messages, 'max_tokens': MAX_TOKENS, 'temperature': 0, 'stream': False,
            'chat_template_kwargs': {'enable_thinking': False}}
    return http_json(port, 'POST', '/v1/chat/completions', body)


def file_digest(path):
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return {'sha256': None, 'size': None}
    return {'sha256': hashlib.sha256(data).hexdigest(), 'size': len(data)}


def server_command(binary, name, cfg, paths, port, logit_file, extra_debug):
    models = [str(paths['model'])] + ([str(paths['ple'])] if 'ple' in paths else [])
    models += [x.format(**{k: str(v) for k, v in paths.items()}) for x in cfg.get('extra_models', [])]
    cmd = [str(binary)]
    for m in models:
        cmd += ['--model', m]
    cmd += [x.format(**{k: str(v) for k, v in paths.items()}) for x in cfg['flags']]
    cmd += ['--host', '127.0.0.1', '--port', str(port)]
    debug = ','.join([DEBUG_BASE] + cfg.get('debug', []) + extra_debug + [f'logit-dump={logit_file}'])
    cmd += ['--debug', debug]
    return cmd


def stop(proc):
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def wait_ready(proc, port, log_path, timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = Path(log_path).read_text(errors='replace')[-2000:]
            raise RuntimeError(f'server exited with {proc.returncode} before ready; log tail:\n{tail}')
        try:
            return http_json(port, 'GET', '/v1/models', timeout=5)['data'][0]['id']
        except (OSError, RuntimeError, ValueError, KeyError):
            time.sleep(1)
    raise RuntimeError('server did not answer /v1/models in time')


def new_spec_lines(log_path, offset):
    time.sleep(0.5)  # the engine logs the stats just after the response is complete
    with open(log_path, 'rb') as f:
        f.seek(offset)
        text = f.read().decode(errors='replace')
        return [m.group(0) for m in SPEC_RE.finditer(text)], offset + len(text.encode())


def entry(name, resp, logit_file, spec):
    choice = resp['choices'][0]
    usage = resp.get('usage') or {}
    msg = choice['message']
    return {'name': name, 'text': msg.get('content') or '', 'reasoning': msg.get('reasoning_content') or '',
            'tool_calls': msg.get('tool_calls'), 'completion_tokens': usage.get('completion_tokens'),
            'prompt_tokens': usage.get('prompt_tokens'), 'finish_reason': choice.get('finish_reason'),
            'logits': file_digest(logit_file), 'spec_stats': spec}


def run_requests(port, model, kind, paths, logit_file, log_path):
    requests = REQUEST_SETS[kind](paths)
    results = []
    offset = Path(log_path).stat().st_size
    if kind == 'concurrent':
        Path(logit_file).unlink(missing_ok=True)
        with concurrent.futures.ThreadPoolExecutor(len(requests)) as pool:
            futs = [pool.submit(chat, port, model, m) for _, m in requests]
            resps = [f.result() for f in futs]
        spec, offset = new_spec_lines(log_path, offset)
        for i, ((name, _), resp) in enumerate(zip(requests, resps)):
            results.append(entry(name, resp, logit_file, spec if i == 0 else []))  # stats are not attributable
        return results
    history = {}
    for name, messages in requests:
        if messages is None:  # follow-up turns of the multi-turn conversation
            t1 = history['multi_t1']
            if name == 'multi_t2':
                messages = t1 + [user('Now summarize that answer in one sentence.')]
            else:
                messages = history['multi_t2'] + [user('Translate that sentence into French.')]
        Path(logit_file).unlink(missing_ok=True)
        resp = chat(port, model, messages)
        spec, offset = new_spec_lines(log_path, offset)
        results.append(entry(name, resp, logit_file, spec))
        history[name] = messages + [{'role': 'assistant', 'content': results[-1]['text']}]
    return results


def record_config(binary, out, name, cfg, paths, port, model):
    log_path = out / f'{name}.log'
    logit_file = out / f'{name}.logits'
    cmd = server_command(binary, name, cfg, paths, port, logit_file, [])
    t0 = time.time()
    rec = {'model': model, 'config': name, 'cmd': cmd, 'deterministic': cfg['deterministic'],
           'logits_comparable': cfg.get('logits_comparable', True),
           'binary': str(binary), 'binary_mtime': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(binary.stat().st_mtime)),
           'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest()}
    with open(log_path, 'wb') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    try:
        model = wait_ready(proc, port, log_path)
        rec['startup_s'] = round(time.time() - t0, 1)
        rec['requests'] = run_requests(port, model, cfg['requests'], paths, logit_file, log_path)
        rec['status'] = 'ok'
    except Exception as e:  # recorded, so that a broken config shows up in compare
        rec['status'] = 'error'
        rec['error'] = str(e)
    finally:
        stop(proc)
    logit_file.unlink(missing_ok=True)
    rec['wall_s'] = round(time.time() - t0, 1)
    (out / f'{name}.json').write_text(json.dumps(rec, indent=1))
    return rec


def gpus_idle():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=30)
        return all(int(x) < 1024 for x in r.stdout.split())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return True


def cmd_record(args):
    binary = Path(args.bin).resolve()
    if not binary.is_file():
        die(f'no binary at {binary}')
    model = args.model
    configs = MODEL_CONFIGS[model]
    paths = env_paths(model)
    for k in (('model', 'ple', 'draft', 'mmproj') if model == 'qwen4' else ('model',)):
        if not paths[k].is_file():
            die(f'missing {k}: {paths[k]}')
    if args.configs:
        names = args.configs.split(',')
        for n in names:
            if n not in configs:
                die(f'unknown config {n} (known: {", ".join(configs)})')
            missing = [k for k in configs[n].get('requires', []) if k not in paths]
            if missing:
                die(f'config {n} needs {", ".join(missing)}, which is not configured')
    else:
        names = [n for n in configs if all(k in paths for k in configs[n].get('requires', []))]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = open(LOCK, 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f'waiting for {LOCK}', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
    while not gpus_idle():
        print('waiting for GPUs to become idle (nvidia-smi)', flush=True)
        time.sleep(30)
    t0 = time.time()
    failed = 0
    for i, name in enumerate(names):
        rec = record_config(binary, out, name, configs[name], paths, args.port + i, model)
        n = len(rec.get('requests', []))
        print(f'{name}: {rec["status"]} ({n} requests, {rec["wall_s"]} s)' +
              (f' {rec["error"][:300]}' if rec['status'] != 'ok' else ''), flush=True)
        failed += rec['status'] != 'ok'
    print(f'total {time.time() - t0:.0f} s', flush=True)
    sys.exit(1 if failed else 0)


# ---- compare -------------------------------------------------------------------------------------------------

SPEC_HEAD_RE = re.compile(r'speculate (\d+) rounds \((\d+) plain(?:, (\d+) n-gram)?\), (\d+) drafts, (\d+) accepted')
SPEC_DRAFTER_RE = re.compile(r'(\w+) rounds (\d+), drafts (\d+), accepted (\d+), not ready (\d+), failed (\d+), '
                             r'gated (\d+)')
SPEC_OLD_DFLASH_RE = re.compile(r'; dflash rounds (\d+), gated (\d+)')
SPEC_OLD_MTP_RE = re.compile(r'; mtp misses: ready (\d+), fail (\d+), gated (\d+)')
SPEC_DRAFTERS = ('ngram', 'mtp', 'dflash')
STARTUP_RE = re.compile(r'(memory plan: .*|speculative decoding: (?:off|.*W=).*)')


def spec_counters(line):
    """Accept-stat counters of one per-request speculate line, timings excluded. Parses both the generic line
    ("speculate R rounds (P plain), ...; <drafter> rounds r, drafts d, accepted a, not ready n, failed f, gated g, ...")
    and the pre-step-4 one ("(P plain, N n-gram)" plus either a dflash or an mtp-misses tail). A drafter missing from
    a generic line counts as 0; a counter the old line does not carry is left out and so not compared."""
    m = SPEC_HEAD_RE.search(line)
    if not m:
        return {'unparsed': line}
    rounds, plain, ngram, drafts, accepted = (None if g is None else int(g) for g in m.groups())
    c = {'rounds': rounds, 'plain': plain, 'drafts': drafts, 'accepted': accepted}
    if ngram is None:  # generic line
        for d in SPEC_DRAFTERS:
            for k in ('rounds', 'not_ready', 'failed', 'gated'):
                c[f'{d}.{k}'] = 0
        for name, r, _d, _a, nr, f, g in SPEC_DRAFTER_RE.findall(line):
            c.update({f'{name}.rounds': int(r), f'{name}.not_ready': int(nr), f'{name}.failed': int(f),
                      f'{name}.gated': int(g)})
        return c
    c['ngram.rounds'] = ngram
    d = SPEC_OLD_DFLASH_RE.search(line)
    dflash_rounds = int(d.group(1)) if d else 0
    c['dflash.rounds'] = dflash_rounds
    c['mtp.rounds'] = rounds - plain - ngram - dflash_rounds
    if d:
        c['dflash.gated'] = int(d.group(2))
    mm = SPEC_OLD_MTP_RE.search(line)
    if mm:
        c.update({'mtp.not_ready': int(mm.group(1)), 'mtp.failed': int(mm.group(2)), 'mtp.gated': int(mm.group(3))})
    return c


def same_counters(xs, ys):
    """Per-request counter lists compared on the counters both sides carry."""
    if len(xs) != len(ys):
        return False
    for x, y in zip(xs, ys):
        cx, cy = spec_counters(x), spec_counters(y)
        if any(cx[k] != cy[k] for k in cx.keys() & cy.keys()) or ('unparsed' in cx) != ('unparsed' in cy):
            return False
    return True


def startup_lines(log_path):
    """Startup memory plan and speculative config lines, timestamps stripped and ms values masked."""
    try:
        text = Path(log_path).read_text(errors='replace')
    except FileNotFoundError:
        return None
    return [re.sub(r'\b\d+ ms\b', '<ms> ms', m.group(1)) for m in STARTUP_RE.finditer(text)]


def compare_order(a, b):
    models = set()
    for d in (a, b):
        for p in d.glob('*.json'):
            try:
                rec = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            models.add(rec.get('model', 'qwen4'))
    order = list(GEMMA4_CONFIGS) if models == {'gemma4'} else (
        list(NEMOCHONK_CONFIGS) if models == {'nemochonk'} else list(CONFIGS))
    for n in [*CONFIGS, *GEMMA4_CONFIGS, *NEMOCHONK_CONFIGS]:
        if n not in order:
            order.append(n)
    return order


def cmd_compare(args):
    a, b = Path(args.dir_a), Path(args.dir_b)
    order = compare_order(a, b)
    names = sorted({p.stem for p in a.glob('*.json')} | {p.stem for p in b.glob('*.json')},
                   key=lambda n: order.index(n) if n in order else 99)
    hard_fail = warn = 0
    for name in names:
        fa, fb = a / f'{name}.json', b / f'{name}.json'
        if not fa.exists() or not fb.exists():
            print(f'{name}: FAIL missing in {"A" if not fa.exists() else "B"}')
            hard_fail += 1
            continue
        ra, rb = json.loads(fa.read_text()), json.loads(fb.read_text())
        model_a, model_b = ra.get('model', 'qwen4'), rb.get('model', 'qwen4')
        if model_a != model_b:
            print(f'{name}: FAIL model differs A={model_a} B={model_b}')
            hard_fail += 1
            continue
        configs = MODEL_CONFIGS.get(model_a, {})
        det = configs[name]['deterministic'] if name in configs else ra.get('deterministic', True)
        lines, differs = [], False
        if ra['status'] != 'ok' or rb['status'] != 'ok':
            lines.append(f'    status A={ra["status"]} B={rb["status"]} {ra.get("error", "")[:200]} {rb.get("error", "")[:200]}')
            differs = True
        else:
            qa, qb = ra['requests'], rb['requests']
            if [q['name'] for q in qa] != [q['name'] for q in qb]:
                lines.append('    request lists differ')
                differs = True
            logits_cmp = ra.get('logits_comparable', True)
            for x, y in zip(qa, qb):
                same_text = (x['text'], x['reasoning'], x['completion_tokens'], x['finish_reason']) == \
                            (y['text'], y['reasoning'], y['completion_tokens'], y['finish_reason'])
                same_logits = x['logits'] == y['logits']
                same_spec = same_counters(x['spec_stats'], y['spec_stats'])
                bad = (not same_text) or (logits_cmp and not same_logits) or (logits_cmp and not same_spec)
                differs |= bad
                lines.append(f'    {x["name"]:<10} text {"identical" if same_text else "DIFFERENT"}, '
                             f'logits {"identical" if same_logits else ("DIFFERENT" if logits_cmp else "differ (not compared)")}, '
                             f'spec stats {"identical" if same_spec else "DIFFERENT"}'
                             f'{"  <-" if bad else ""}')
                if not same_spec:
                    lines.append(f'      A: {[spec_counters(l) for l in x["spec_stats"]]}\n'
                                 f'      B: {[spec_counters(l) for l in y["spec_stats"]]}')
            sa, sb = startup_lines(a / f'{name}.log'), startup_lines(b / f'{name}.log')
            if sa != sb:
                differs = True
                lines.append('    startup lines DIFFERENT  <-')
                for la, lb in zip(sa or [], sb or []):
                    if la != lb:
                        lines.append(f'      A: {la}\n      B: {lb}')
                if len(sa or []) != len(sb or []):
                    lines.append(f'      line counts A={len(sa or [])} B={len(sb or [])}')
            else:
                lines.append(f'    startup lines identical ({len(sa or [])})')
        if not differs:
            verdict = 'OK'
        elif det:
            verdict, hard_fail = 'FAIL', hard_fail + 1
        else:
            verdict, warn = 'WARN (non-deterministic config)', warn + 1
        print(f'{name}: {verdict}')
        if differs or args.verbose:
            print('\n'.join(lines))
    print(f'{len(names)} configs, {hard_fail} failed, {warn} warnings')
    sys.exit(1 if hard_fail else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('record')
    r.add_argument('--model', choices=tuple(MODEL_CONFIGS), default='qwen4', help='model family (default qwen4)')
    r.add_argument('--bin', required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--configs', help=f'comma list, default all of the model family: {",".join(CONFIGS)} (qwen4), '
                                     f'{",".join(GEMMA4_CONFIGS)} (gemma4), '
                                     f'{",".join(NEMOCHONK_CONFIGS)} (nemochonk)')
    r.add_argument('--port', type=int, default=18200)
    r.set_defaults(fn=cmd_record)
    c = sub.add_parser('compare')
    c.add_argument('dir_a')
    c.add_argument('dir_b')
    c.add_argument('-v', '--verbose', action='store_true', help='print per-request lines for identical configs too')
    c.set_defaults(fn=cmd_compare)
    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
