#!/usr/bin/env python3
"""KLD reference and quality gates (`fast` + 64k `long64k`, plus Qwen4 `vision`). See README.md.

Usage: python3 -I tools/kld/kld.py [--model qwen4|gemma4|nemochonk|hy_v4_flash] <step> [args]

Steps:
  build              configure and build the `kld` program against the llama.cpp build
  corpus [part ...]  verify/use corpus/<part>.ids (parts: fast long64k); only the legacy gemma4 family can assemble
                     the old sources.json recipe, while new-corpus families use their durable corpus/ as-is
  vision-generate    writes the vision prompt files from vision_prompts.json, then BF16 answers them (greedy)
  vision-corpus      assembles corpus/vision.json from the answered vision prompt files
  record [part ...]  record the unfused reference into ref/<part>.{txt,bin} (both GPUs, under the lock)
  score RUN [part ...]
                     record a llama.cpp candidate's top-K extraction and compare it offline into scores/RUN/<part>.json
  automoe [part ...] [options]
                     record automoe's top-K extraction and compare it offline into scores/automoe/<part>.json (default:
                     fast; overwrites existing scores unless --resume is passed)
  fast [options]     daily stratified tier (K=2048): corpus, reference, llama.cpp baseline, automoe, and automatic
                     gate if `fast` exists in baselines/<family>.json
  release [options]  release gate (`fast` + 64k `long64k`, K=2048): corpus, reference, llama.cpp baseline, automoe,
                     and pooled gate against baselines/<family>.json
  gate [SCORES_DIR] [--parts p1,p2] [--record] [--update-baseline] [--baseline FILE]
                     check a score directory against tools/kld/baselines/<family>.json (exit 0 pass, 1 fail, 2 error)
  compare --gguf PATH [--ple PATH] [--no-ple] [--parts p1,p2|release] [--gpus LIST] [--kv-cache-type f16|q8_0] [--run NAME]
                     score llama.cpp and automoe on the same GGUF and print the per-part + pooled ratio table
  table RUN ...      print the Markdown tables of finished score runs

Options for `automoe`, `fast`, and `release`: --gpus LIST, --kv-cache-type f16|q8_0, --bin PATH, --out-dir DIR,
--resume, --cache-mib N (plus --record for `fast`/`release` and --update-baseline for `release`).

The active corpus lives in each family's durable `kld-references/<family>/corpus/` and is reused as-is by `corpus`,
`record`, `score`, and `automoe`. `qwen4` and `hy_v4_flash` use the new balanced corpus (multilingual prose, code,
math/tech, long prose, and 14 chat prompts; source slices/manifest/build helper in `corpus/sources/`). Only the legacy
`gemma4` family can still assemble its old ~15k `fast` corpus from `sources.json`; `nemochonk` keeps its frozen legacy
corpus and official-vLLM H100 reference and is never regenerated. `long64k` is a single 65,536-token prose sequence that
crosses 16k/32k prefill chunks, tiered-KV paging, sparse top-k eviction, and recurrent state depth. New records use
K = 2048. `--model` selects the model family (default qwen4). Every step skips what is already done, so a stopped run
resumes where it left off.

KLD is computed from compact top-K `.bin` extractions: each candidate run records `<scores>/<run>/<part>.extract.{txt,bin}`
once and `kld compare --ref REF --cand CAND --out FILE.json` scores it offline. Mixed-K comparisons are supported
(candidate tail mass is spread uniformly over ids missing from its top-K); the frozen NemoChonk reference is the old
K=512 record format.

Environment: AUTOMOE_TEST_DATA (default <repo>/.temp-data), AUTOMOE_TEST_LLAMA_CPP (a llama.cpp checkout at the
pinned commit, built in build/), AUTOMOE_TEST_MODEL_DIR, AUTOMOE_TEST_GEMMA4_DIR, AUTOMOE_TEST_NEMOCHONK_DIR or
AUTOMOE_TEST_HY_V4_FLASH_DIR (the model snapshot directory); for Qwen4 vision also AUTOMOE_TEST_VISION_IMAGES and
AUTOMOE_TEST_VISION_Q8_MMPROJ.

Layout under $AUTOMOE_TEST_DATA/kld: shared downloads/; per-family helper directories named by `kld` in dev_env.py
(corpus/, scores/, ref/, vision-prompts/, ...). Each family's `ref` is a symlink to its durable reference directory
(which holds the saved top-K reference files and their synchronized `corpus/`); the family's `corpus` is a symlink to
that durable `corpus/`.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / 'tools' / 'kld'
BASELINES = HERE / 'baselines'
sys.path.insert(0, str(REPO / 'tools'))
from dev_env import data_root, llama_cpp, model_dir, model_entry, vision_images  # noqa: E402
from server_harness import GPU_LOCK  # noqa: E402

TOOL = REPO / 'build' / 'kld' / 'kld'
DEFAULT_AUTOMOE_BIN = REPO / 'build' / 'release' / 'bin' / 'automoe_kld'
SERVER_PORT = 18094

# Text parts: `fast` and `long64k` (single 65,536-token prose sequence); new records use K = 2048. Only the legacy
# gemma4 recipe below comes from sources.json; qwen4/hy_v4_flash keep their new balanced corpus in durable storage and
# nemochonk keeps its frozen legacy corpus/reference.
FAST = 'fast'
LONG64K = 'long64k'
LONG64K_LEN = 65536
RELEASE_PARTS = (FAST, LONG64K)
FAST_K = 2048
TOPK_K = FAST_K
VISION_K = 2048
FROZEN_FAMILIES = {'nemochonk'}
LEGACY_CORPUS_FAMILIES = {'gemma4'}
FAST_PLAN = {
    # legacy gemma4 fast corpus: part -> [(source label, sequences, tokens per sequence), ...]
    'wiki': [('wikitext', 2, 2048)],
    'code': [('cpp', 1, 2048), ('python', 1, 2048)],
    'text': [('math-calculus', 1, 1024), ('zh-xiyouji', 1, 1024)],
    'long': [('prose', 1, 4096)],
}
FAST_CHAT_PROMPTS = 8
FAST_CHAT_KEEP = 512
BATCH = ['-b', '4096', '-ub', '4096']  # added to the model arguments
UNFUSED = {'GGML_CUDA_DISABLE_FUSION': '1'}

GEMMA4_BF16_FLAGS = ['-fa', 'on', '-t', '8', '-fit', 'on']
GEMMA4_Q4_FLAGS = ['-fa', 'on', '-t', '8']

VISION_QUESTIONS = HERE / 'vision_prompts.json'

DATA = LLAMA = BIN = BF16 = Q4 = ENGRAM = OUT = REF = CORPUS = CHAT = None
BF16_ARGS = Q4_ARGS = REFERENCE = RUNS = None
HAS_VISION = False
VISION_PROMPTS = VISION_RUN_FLAGS = VISION_ARGS = VISION_MMPROJS = VISION_RUNS = None
MODEL = 'qwen4'
AUTOMOE_MODEL = AUTOMOE_PLE = AUTOMOE_MMPROJ = None
AUTOMOE_CHUNK = 4096
AUTOMOE_DIR = None
BASELINE_RUN = None


def configure(name, need_env=True):
    """Resolves the paths and run tables of model family `name`."""
    global MODEL, DATA, LLAMA, BIN, BF16, Q4, ENGRAM, OUT, REF, CORPUS, CHAT
    global BF16_ARGS, Q4_ARGS, REFERENCE, RUNS, HAS_VISION
    global VISION_PROMPTS, VISION_RUN_FLAGS, VISION_ARGS, VISION_MMPROJS, VISION_RUNS
    global AUTOMOE_MODEL, AUTOMOE_PLE, AUTOMOE_MMPROJ, AUTOMOE_CHUNK, AUTOMOE_DIR, BASELINE_RUN
    MODEL = name
    DATA = data_root()
    entry = model_entry(name)
    OUT = DATA / 'kld' / entry['kld']
    REF = OUT / 'ref'
    CORPUS = OUT / 'corpus'
    CHAT = CORPUS / 'chat'
    AUTOMOE_DIR = OUT / 'scores' / 'automoe'
    BASELINE_RUN = 'native-fused' if name == 'nemochonk' else 'q4-fused'
    AUTOMOE_CHUNK = 512 if name == 'nemochonk' else 4096
    if not need_env:
        return
    LLAMA = llama_cpp()
    BIN = LLAMA / 'build' / 'bin'
    root = model_dir(name)
    AUTOMOE_MODEL = AUTOMOE_PLE = AUTOMOE_MMPROJ = None
    if name == 'qwen4':
        BF16 = root / entry['bf16']
        Q4 = root / entry['q4']
        ENGRAM = root / entry['engram']
        BF16_ARGS = ['-m', BF16, '-fa', 'on', '-t', '8']
        Q4_ARGS = ['-m', Q4, '--ple', ENGRAM, '-fa', 'on', '-t', '8']
        REFERENCE = (BF16_ARGS, UNFUSED)
        RUNS = {
            'bf16-unfused': REFERENCE,
            'bf16-fused': (BF16_ARGS, {}),
            'q4-fused': (Q4_ARGS, {}),
            'q4-unfused': (Q4_ARGS, UNFUSED),
            'q4-fused-repeat': (Q4_ARGS, {}),
        }
        HAS_VISION = True
        VISION_PROMPTS = OUT / 'vision-prompts'
        VISION_RUN_FLAGS = ['-c', '8192', '-b', '4096', '-ub', '1024', '-fit', 'on', '-fitt', '3000']
        VISION_ARGS = [*BF16_ARGS, *VISION_RUN_FLAGS]
        VISION_MMPROJS = {
            'bf16': root / 'mmproj-BF16.gguf',
            'f16': root / 'mmproj-F16.gguf',
            'q8_0': Path(os.environ.get('AUTOMOE_TEST_VISION_Q8_MMPROJ', '/nonexistent')),
        }
        VISION_RUNS = {
            'bf16-vision-bf16': (*REFERENCE, 'bf16'),
            'q4-vision-bf16': (Q4_ARGS, {}, 'bf16'),
            'q4-vision-f16': (Q4_ARGS, {}, 'f16'),
            'q4-vision-q8_0': (Q4_ARGS, {}, 'q8_0'),
        }
        AUTOMOE_MODEL, AUTOMOE_PLE = Q4, ENGRAM
        AUTOMOE_MMPROJ = VISION_MMPROJS['bf16']
        AUTOMOE_CHUNK = 4096
        BASELINE_RUN = 'q4-fused'
    elif name == 'gemma4':
        BF16 = root / entry['bf16']
        Q4 = root / entry['q4']
        ENGRAM = None
        BF16_ARGS = ['-m', BF16, *GEMMA4_BF16_FLAGS]
        Q4_ARGS = ['-m', Q4, *GEMMA4_Q4_FLAGS]
        REFERENCE = (BF16_ARGS, UNFUSED)
        RUNS = {
            'bf16-unfused': REFERENCE,
            'bf16-fused': (BF16_ARGS, {}),
            'q4-fused': (Q4_ARGS, {}),
            'q4-unfused': (Q4_ARGS, UNFUSED),
            'q4-fused-repeat': (Q4_ARGS, {}),
        }
        HAS_VISION = False
        VISION_PROMPTS = VISION_RUN_FLAGS = VISION_ARGS = None
        VISION_MMPROJS = {}
        VISION_RUNS = {}
        AUTOMOE_MODEL, AUTOMOE_PLE = Q4, None
        AUTOMOE_MMPROJ = None
        AUTOMOE_CHUNK = 4096
        BASELINE_RUN = 'q4-fused'
    elif name == 'nemochonk':
        NATIVE_FLAGS = ['-ngl', '99', '-ot', 'exps=CPU', '-fa', 'on', '-fit', 'off', '-t', '8']
        ENGRAM = None
        BF16 = root / entry['native']
        Q4 = BF16
        BF16_ARGS = ['-m', BF16, *NATIVE_FLAGS]
        Q4_ARGS = BF16_ARGS
        REFERENCE = (BF16_ARGS, UNFUSED)
        RUNS = {
            'native-unfused': REFERENCE,
            'native-fused': (BF16_ARGS, {}),
            'native-fused-repeat': (BF16_ARGS, {}),
        }
        HAS_VISION = False
        VISION_PROMPTS = VISION_RUN_FLAGS = VISION_ARGS = None
        VISION_MMPROJS = {}
        VISION_RUNS = {}
        AUTOMOE_MODEL, AUTOMOE_PLE = BF16, None
        AUTOMOE_MMPROJ = None
        AUTOMOE_CHUNK = 512
        BASELINE_RUN = 'native-fused'
        BATCH[:] = ['-b', '2048', '-ub', '2048']
    elif name == 'hy_v4_flash':
        HY_FLAGS = ['-ngl', '99', '-cmoe', '--moe-cache-mib', '4096', '-lm', 'mmap', '-fa', 'on', '-fit', 'off', '-t', '8']
        ENGRAM = None
        BF16 = root / entry['ref']
        Q4 = root / entry['q4']
        BF16_ARGS = ['-m', BF16, *HY_FLAGS]
        Q4_ARGS = ['-m', Q4, *HY_FLAGS]
        REFERENCE = (BF16_ARGS, {**UNFUSED, 'LLAMA_MOE_CACHE_DIRECT_IO': '1'})
        RUNS = {
            'bf16-unfused': REFERENCE,
            'bf16-fused': (BF16_ARGS, {'LLAMA_MOE_CACHE_DIRECT_IO': '1'}),
            'q4-fused': (Q4_ARGS, {}),
            'q4-unfused': (Q4_ARGS, UNFUSED),
            'q4-fused-repeat': (Q4_ARGS, {}),
        }
        HAS_VISION = False
        VISION_PROMPTS = VISION_RUN_FLAGS = VISION_ARGS = None
        VISION_MMPROJS = {}
        VISION_RUNS = {}
        AUTOMOE_MODEL, AUTOMOE_PLE = Q4, None
        AUTOMOE_MMPROJ = None
        AUTOMOE_CHUNK = 4096
        BASELINE_RUN = 'q4-fused'


def vision_reference_mmproj():
    return VISION_MMPROJS.get('bf16') or next(iter(VISION_MMPROJS.values()))


def log(msg):
    print(f'[kld] {msg}', flush=True)


def run(cmd, env=None, **kw):
    log(' '.join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, env={**os.environ, **(env or {})}, **kw)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


_frozen_verified = False


def verify_frozen():
    """Refuses to use a frozen family's reference/corpus if any file differs from the recorded SHA-256 manifest."""
    global _frozen_verified
    if MODEL not in FROZEN_FAMILIES or _frozen_verified:
        return
    baseline = _load_baseline(BASELINES / f'{MODEL}.json', MODEL)
    frozen = baseline.get('frozen_sha256')
    if not isinstance(frozen, dict) or not frozen:
        sys.exit(f'{MODEL} is marked frozen but its baseline has no frozen_sha256 manifest')
    for rel, expected in sorted(frozen.items()):
        path = REF / rel
        if not path.is_file():
            sys.exit(f'frozen {MODEL} file is missing: {path}')
        actual = sha256(path)
        if actual != expected:
            sys.exit(f'frozen {MODEL} file changed: {path} ({actual}, expected {expected})')
    _frozen_verified = True


def write_atomic(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def step_build():
    run(['cmake', '-S', HERE, '-B', TOOL.parent, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', f'-DLLAMA_CPP_DIR={LLAMA}'])
    run(['cmake', '--build', TOOL.parent])


# ---------------------------------------------------------------------------------------------------------- corpus


def fetch(name, src):
    """The downloaded file of a source, checked against its SHA-256."""
    path = DATA / 'kld' / 'downloads' / name / src['url'].rsplit('/', 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log(f'downloading {src["url"]}')
        req = urllib.request.Request(src['url'], headers={'User-Agent': 'automoe-kld'})
        with urllib.request.urlopen(req, timeout=600) as r:
            write_atomic(path, r.read())
    digest = sha256(path)
    if digest != src['sha256']:
        sys.exit(f'{path}: SHA-256 {digest}, sources.json has "{src["sha256"]}"')
    return path


def source_files(path, patterns):
    """(name, text) of the files of an archive matching the patterns, in pattern order, sorted within a pattern;
    the file itself when there are no patterns."""
    import fnmatch
    import tarfile
    import zipfile
    if not patterns:
        return [(path.name, path.read_bytes().decode('utf-8'))]
    if path.suffix == '.zip':
        z = zipfile.ZipFile(path)
        names, read = z.namelist(), z.read
    else:
        t = tarfile.open(path)
        members = {m.name: m for m in t.getmembers() if m.isfile()}
        names, read = list(members), lambda n: t.extractfile(members[n]).read()
    out = []
    for pat in patterns:
        for n in sorted(x for x in names if fnmatch.fnmatchcase(x, pat)):
            out.append((n.split('/', 1)[1] if '/' in n else n, read(n).decode('utf-8')))
    if not out:
        sys.exit(f'{path}: no file matches {patterns}')
    return out


def cut(text, markers):
    """The text between the line holding the start marker and the line holding the end marker."""
    start, end = markers
    i = text.index(start)
    i = text.index('\n', i) + 1
    j = text.rindex('\n', 0, text.index(end, i)) + 1
    return text[i:j].strip('\n') + '\n'


def tokenize_file(path):
    r = subprocess.run([str(BIN / 'llama-tokenize'), '-m', str(BF16), '-f', str(path), '--ids', '--no-bos',
                        '--no-parse-special', '--log-disable'], capture_output=True, check=True)
    return json.loads(r.stdout)


def write_ids(part, seqs):
    """corpus/<part>.ids: one sequence per line, `label first gen id ...` (first: first scored position,
    gen: first generated token, the length if none)."""
    lines = [f'{label} 0 {gen} ' + ' '.join(map(str, ids)) + '\n' for label, gen, ids in seqs]
    write_atomic(CORPUS / f'{part}.ids', ''.join(lines).encode())
    n = sum(len(ids) for _, _, ids in seqs)
    log(f'corpus {part}: {len(seqs)} sequences, {n} tokens')


def corpus_fast():
    """corpus/fast.ids: a deterministic ~16k-token stratified subset of the five parts. Text parts come from the
    same source slices as the full corpus; chat uses 8 rendered prompts without generated answers (no BF16
    generation); the long part is 4096 tokens so the last ~2048 exercise the sparse-MQA/indexer path."""
    cfg = json.loads((HERE / 'sources.json').read_text(encoding='utf-8'))
    (CORPUS / 'fast').mkdir(parents=True, exist_ok=True)
    seqs = []
    for part, plan in FAST_PLAN.items():
        by_label = {e['label']: e for e in cfg['parts'][part]}
        for label, n_seq, length in plan:
            if label not in by_label:
                sys.exit(f'fast corpus: no {part} source {label!r}')
            e = by_label[label]
            files = source_files(fetch(e['source'], cfg['sources'][e['source']]), e.get('files'))
            if 'comment' in e:
                text = ''.join(f'{e["comment"]} {name}\n{body.rstrip()}\n\n' for name, body in files)
            else:
                text = ''.join(body for _, body in files)
            text = text.replace('\r\n', '\n').lstrip('\ufeff')
            if 'cut' in e:
                text = cut(text, e['cut'])
            dst = CORPUS / 'fast' / f'{part}-{label}.txt'
            write_atomic(dst, text[:8 * n_seq * length].encode('utf-8'))
            ids = tokenize_file(dst)
            if len(ids) < n_seq * length:
                sys.exit(f'{dst}: {len(ids)} tokens, {n_seq} x {length} needed')
            for s in range(n_seq):
                seqs.append((f'fast.{part}.{label}.{s}', length, ids[s * length:(s + 1) * length]))
    prompts = sorted((HERE / 'prompts').glob('*.json'))
    stride = max(1, len(prompts) // FAST_CHAT_PROMPTS)
    picks = prompts[::stride][:FAST_CHAT_PROMPTS]
    if all((CHAT / f'{p.stem}.json').exists() for p in picks):
        seqs.extend((f'fast.chat.{p.stem}', min(FAST_CHAT_KEEP, len(rec['prompt_ids'])),
                     rec['prompt_ids'][:FAST_CHAT_KEEP])
                    for p in picks
                    for rec in [json.loads((CHAT / f'{p.stem}.json').read_text(encoding='utf-8'))])
    else:
        log('corpus fast: rendering chat prompts with llama-server (template and tokenizer only)')
        CHAT.mkdir(parents=True, exist_ok=True)
        server = Server(['-m', str(BF16), '-c', '512', '-np', '1', '-ngl', '0', '-fit', 'off'],
                        CHAT / 'fast-template-server.log')
        with server:
            for p in picks:
                body = json.loads(p.read_text(encoding='utf-8'))
                if MODEL == 'hy_v4_flash':
                    kw = body.get('chat_template_kwargs')
                    if isinstance(kw, dict) and kw.get('reasoning_effort') not in (None, 'no_think', 'high'):
                        kw['reasoning_effort'] = 'no_think' if kw['reasoning_effort'] in ('low', 'none') else 'high'
                prompt = post('/apply-template', body)['prompt']
                ids = post('/tokenize', {'content': prompt, 'add_special': True, 'parse_special': True})['tokens']
                ids = ids[:FAST_CHAT_KEEP]
                if len(ids) < 2:
                    sys.exit(f'fast corpus: rendered prompt {p.stem} has {len(ids)} tokens')
                seqs.append((f'fast.chat.{p.stem}', len(ids), ids))
    write_ids('fast', seqs)


def corpus_long64k():
    """corpus/long64k.ids: a single deterministic 65,536-token long-context prose sequence from sources.json
    (crosses 16k/32k prefill chunks, tiered-KV paging, DSA/QSA sparse top-k, and recurrent state depth)."""
    cfg = json.loads((HERE / 'sources.json').read_text(encoding='utf-8'))
    (CORPUS / LONG64K).mkdir(parents=True, exist_ok=True)
    e = cfg['parts']['long'][0]
    files = source_files(fetch(e['source'], cfg['sources'][e['source']]), e.get('files'))
    text = ''.join(body for _, body in files).replace('\r\n', '\n').lstrip('\ufeff')
    if 'cut' in e:
        text = cut(text, e['cut'])
    dst = CORPUS / LONG64K / f'{e["label"]}.txt'
    write_atomic(dst, text[:8 * LONG64K_LEN].encode('utf-8'))
    ids = tokenize_file(dst)
    if len(ids) < LONG64K_LEN:
        sys.exit(f'{dst}: {len(ids)} tokens, {LONG64K_LEN} needed')
    write_ids(LONG64K, [(f'{LONG64K}.{e["label"]}.0', LONG64K_LEN, ids[:LONG64K_LEN])])


def step_corpus(*parts):
    for part in parts or RELEASE_PARTS:
        if part not in RELEASE_PARTS:
            sys.exit(f'unknown part {part}; parts: {" ".join(RELEASE_PARTS)}')
        ids = CORPUS / f'{part}.ids'
        if ids.exists():
            log(f'corpus {part}: done')
            continue
        if MODEL in FROZEN_FAMILIES:
            sys.exit(f'{ids} is missing: the frozen {MODEL} corpus is never regenerated; restore it in durable '
                     'kld-references storage')
        if MODEL not in LEGACY_CORPUS_FAMILIES:
            sys.exit(f'{ids} is missing: populate the durable corpus/ in kld-references for {MODEL} (with its '
                     'sources/ builder) instead of regenerating the legacy sources.json corpus')
        if part == FAST:
            corpus_fast()
        elif part == LONG64K:
            corpus_long64k()


# ---------------------------------------------------------------------------------------------------------- server

def post(path, body):
    req = urllib.request.Request(f'http://127.0.0.1:{SERVER_PORT}{path}', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=24 * 3600) as r:
        return json.loads(r.read())


class Server:
    """llama-server for the lifetime of the `with` block, holding the GPU lock. The server inherits the lock's file
    descriptor, so the lock lives exactly as long as the server, and it gets SIGTERM if this process dies."""

    def __init__(self, args, logfile):
        self.cmd = [BIN / 'llama-server', *args, '--host', '127.0.0.1', '--port', str(SERVER_PORT)]
        self.logfile = logfile

    def __enter__(self):
        self.lock = open(GPU_LOCK, 'a')
        log(f'waiting for {GPU_LOCK}')
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        log(' '.join(str(c) for c in self.cmd))
        self.logf = open(self.logfile, 'w')
        self.proc = subprocess.Popen([str(c) for c in self.cmd], stdout=self.logf, stderr=subprocess.STDOUT,
                                     pass_fds=(self.lock.fileno(),), preexec_fn=die_with_parent)
        for _ in range(3600):
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{SERVER_PORT}/health', timeout=10) as r:
                    if r.status == 200:
                        return self
            except OSError:
                pass
            if self.proc.poll() is not None:
                self.__exit__()
                sys.exit(f'llama-server exited during startup, see {self.logfile}')
            time.sleep(1)
        self.__exit__()
        sys.exit(f'llama-server not healthy on port {SERVER_PORT} after an hour')

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait()
        self.logf.close()
        self.lock.close()


def die_with_parent():
    """Runs in the child before exec: PR_SET_PDEATHSIG, so the server cannot outlive the driver."""
    import ctypes
    import signal
    ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM)


# ------------------------------------------------------------------------------------------------- record, score

def context(ids_or_header):
    """-c for a corpus part: its longest sequence, at least 4096."""
    n = 4096
    for line in ids_or_header.read_text().splitlines():
        f = line.split(' ', 4)
        if ids_or_header.suffix == '.ids':
            n = max(n, len(line.split()) - 3)
        elif f[0] == 'seq':
            n = max(n, int(f[2]))
    return str(n)


def tool(mode, opts, args, env, logfile):
    t0 = time.time()
    with open(logfile, 'w') as logf:
        run(['flock', GPU_LOCK, TOOL, mode, *opts, '--', *args], env=env, stdout=logf, stderr=subprocess.STDOUT)
    log(f'{mode} {" ".join(map(str, opts))}: {time.time() - t0:.0f} s')


def compare_records(ref_prefix, cand_prefix, out_json, logfile):
    """Offline compare two compact top-K records into the standard score JSON."""
    if out_json.exists():
        log(f'compare {out_json.stem}: done')
        return
    if not TOOL.is_file():
        sys.exit(f'{TOOL} is missing: build the kld tool first')
    t0 = time.time()
    with open(logfile, 'w') as logf:
        run([TOOL, 'compare', '--ref', ref_prefix, '--cand', cand_prefix, '--out', out_json],
            stdout=logf, stderr=subprocess.STDOUT)
    log(f'compare {out_json.stem}: {time.time() - t0:.0f} s')


# ------------------------------------------------------------------------------------------------- vision

def write_vision_prompts():
    """vision-prompts/vision-<image>-<kind>.json for each question of vision_prompts.json whose file is missing: the
    label, the image path and SHA-256 and the OpenAI request; `kld generate` adds the prompt, its ids and the answer."""
    sys.path.insert(0, str(REPO / 'tools' / 'fixtures'))
    from vision_fixtures import IMAGES  # noqa: E402
    images = {stem: (vision_images() / file, digest) for stem, file, _tokens, _url, digest in IMAGES}
    VISION_PROMPTS.mkdir(parents=True, exist_ok=True)
    for q in json.loads(VISION_QUESTIONS.read_text(encoding='utf-8')):
        path = VISION_PROMPTS / f'vision-{q["image"]}-{q["kind"]}.json'
        if path.exists():
            continue
        image, digest = images[q['image']]
        if not image.is_file() or sha256(image) != digest:
            sys.exit(f'{image} is missing or differs: run tools/fixtures/vision_fixtures.py fetch')
        entry = {'label': f'vision.{q["image"]}.{q["kind"]}', 'image': str(image), 'image_sha256': digest,
                 'question': q['question'],
                 'messages': [{'role': 'user', 'content': [
                     {'type': 'image_url', 'image_url': {'url': f'file://{image}'}},
                     {'type': 'text', 'text': q['question']}]}],
                 'chat_template_kwargs': {'enable_thinking': False}}
        write_atomic(path, (json.dumps(entry, ensure_ascii=False, indent=1) + '\n').encode())
        log(f'vision prompt {path.name}')


def require_vision(step):
    if not HAS_VISION:
        if MODEL == 'gemma4':
            sys.exit(f'{step} is not supported for {MODEL}: only qwen4 has a vision KLD part')
        if MODEL == 'nemochonk':
            sys.exit(f'{step} is not supported for {MODEL}: the KLD gate covers the text parts; use '
                     'tools/fixtures/nemochonk_vision_fixtures.py and nemochonk_vision_parity for vision')
        if MODEL == 'hy_v4_flash':
            sys.exit(f'{step} is not supported for {MODEL}: only qwen4 has a vision KLD part')
        sys.exit(f'{step} is not supported for {MODEL}: only qwen4 has a vision KLD part')


def step_vision_generate():
    """The BF16 answers of the 12 image prompts, greedy, at most 256 tokens each; fills the prompt JSONs in place."""
    require_vision('vision-generate')
    mmproj = vision_reference_mmproj()
    if not mmproj.is_file():
        sys.exit(f'{mmproj} is missing')
    write_vision_prompts()
    tool('generate', ['--vision-corpus', VISION_PROMPTS, '--mmproj', mmproj, '--max-tokens', '256'],
         VISION_ARGS, {}, OUT / 'vision-generate.log')


def step_vision_corpus():
    """corpus/vision.json: the assembled prompt files, the record input and the manifest entry."""
    require_vision('vision-corpus')
    files = sorted(VISION_PROMPTS.glob('vision-*.json'))
    entries = [json.loads(f.read_text(encoding='utf-8')) for f in files]
    missing = [e.get('label', f.name) for e, f in zip(entries, files) if not e.get('answer_ids')]
    if missing:
        sys.exit(f'no answer for {missing}: run vision-generate first')
    CORPUS.mkdir(parents=True, exist_ok=True)
    write_atomic(CORPUS / 'vision.json', (json.dumps(entries, ensure_ascii=False, indent=1) + '\n').encode())
    n = sum(len(e['prompt_ids']) + len(e['answer_ids']) for e in entries)
    log(f'corpus vision: {len(entries)} prompts, {n} tokens')


def step_record(*parts):
    ref = REF
    ref.mkdir(parents=True, exist_ok=True)
    args, env = REFERENCE
    for part in parts or RELEASE_PARTS:
        if part == 'vision' and not HAS_VISION:
            require_vision('record vision')
        if part not in (*RELEASE_PARTS, 'vision'):
            sys.exit(f'unknown part {part}; parts: {" ".join(RELEASE_PARTS)}{" vision" if HAS_VISION else ""}')
        if (ref / f'{part}.txt').exists():
            log(f'record {part}: done')
            continue
        if part == 'vision':
            corpus = CORPUS / 'vision.json'
            if not corpus.exists():
                sys.exit(f'{corpus} is missing: run the vision-corpus step first')
            tool('record', ['--vision-corpus', corpus, '--out', ref / part, '--k', VISION_K,
                            '--mmproj', vision_reference_mmproj()], VISION_ARGS, env, ref / f'{part}.log')
            continue
        ids = CORPUS / f'{part}.ids'
        if not ids.exists():
            sys.exit(f'{ids} is missing: run the corpus step first')
        tool('record', ['--corpus', ids, '--out', ref / part, '--k', FAST_K], [*args, *BATCH, '-c', context(ids)], env,
             ref / f'{part}.log')


def step_score(name, *parts):
    if name not in RUNS and name not in VISION_RUNS:
        runs = [*RUNS, *VISION_RUNS]
        sys.exit(f'unknown run {name} for {MODEL}; runs: {" ".join(runs)}')
    out = OUT / 'scores' / name
    out.mkdir(parents=True, exist_ok=True)
    if name in VISION_RUNS:
        args, env, mmproj = VISION_RUNS[name]
        if (out / 'vision.json').exists():
            log(f'score {name} vision: done')
            return
        if not VISION_MMPROJS[mmproj].is_file():
            sys.exit(f'{VISION_MMPROJS[mmproj]} is missing')
        tool('score', ['--ref', REF / 'vision', '--out', out / 'vision.json',
                       '--mmproj', VISION_MMPROJS[mmproj]], [*args, *VISION_RUN_FLAGS], env, out / 'vision.log')
        return
    args, env = RUNS[name]
    for part in parts or RELEASE_PARTS:
        if part not in RELEASE_PARTS:
            sys.exit(f'unknown part {part}; parts: {" ".join(RELEASE_PARTS)}')
        if (out / f'{part}.json').exists():
            log(f'score {name} {part}: done')
            continue
        prefix = REF / part
        if not Path(f'{prefix}.txt').exists():
            sys.exit(f'{prefix}.txt is missing: run the record step first')
        ext = out / f'{part}.extract'
        ids = CORPUS / f'{part}.ids'
        if not Path(f'{ext}.txt').exists():
            if not ids.exists():
                sys.exit(f'{ids} is missing: run the corpus step first')
            tool('record', ['--corpus', ids, '--out', ext, '--k', TOPK_K],
                 [*args, *BATCH, '-c', context(ids)], env, out / f'{part}.extract.log')
        compare_records(prefix, ext, out / f'{part}.json', out / f'{part}.compare.log')


def _add_automoe_args(ap):
    ap.add_argument('--gpus', default=None, help='comma-separated GPU indices passed to automoe_kld --gpus')
    ap.add_argument('--kv-cache-type', choices=('f16', 'q8_0'), default=None,
                    help='KV cache type passed to automoe_kld --kv-cache-type')
    ap.add_argument('--bin', dest='automoe_bin', type=Path, default=DEFAULT_AUTOMOE_BIN,
                    help='path to automoe_kld binary (default: build/release/bin/automoe_kld)')
    ap.add_argument('--out-dir', type=Path, default=None, help='output directory (default: scores/automoe)')
    ap.add_argument('--resume', action='store_true', help='skip parts whose output JSON already exists')
    ap.add_argument('--cache-mib', default=None, help='VRAM expert cache in MiB (or AUTOMOE_KLD_CACHE_MIB)')


def _run_automoe_parts(parts, *, model_path=None, ple_path=None, out_dir=None, automoe_bin=DEFAULT_AUTOMOE_BIN,
                       gpus=None, kv_cache_type=None, resume=False, cache_mib=None):
    """Scores requested parts with automoe_kld. Non-vision parts run in one process; vision runs separately."""
    automoe_bin = Path(automoe_bin)
    if not automoe_bin.is_file():
        sys.exit(f'{automoe_bin} is missing: build the automoe_kld target first')
    out_dir = Path(out_dir) if out_dir is not None else AUTOMOE_DIR
    model_path = Path(model_path) if model_path is not None else AUTOMOE_MODEL
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_mib or os.environ.get('AUTOMOE_KLD_CACHE_MIB')

    seen = []
    for part in parts:
        if part not in (*RELEASE_PARTS, 'vision'):
            sys.exit(f'unknown part {part}; parts: {" ".join(RELEASE_PARTS)} vision')
        if part not in seen:
            seen.append(part)
    for part in seen:
        if part == 'vision':
            require_vision('automoe vision')
            if AUTOMOE_MMPROJ is None or not Path(AUTOMOE_MMPROJ).is_file():
                sys.exit(f'vision requires an mmproj for {MODEL}')
        prefix = REF / part
        if not Path(f'{prefix}.txt').exists():
            sys.exit(f'{prefix}.txt is missing: run the record step first')

    todo = []
    for part in seen:
        out_file = out_dir / f'{part}.json'
        if resume and out_file.exists():
            log(f'automoe {part}: done')
        else:
            todo.append(part)
    if not todo:
        return

    extra = []
    if ple_path is not None:
        extra += ['--ple', ple_path]
    if gpus:
        extra += ['--gpus', gpus]
    if kv_cache_type:
        extra += ['--kv-cache-type', kv_cache_type]
    if cache:
        extra += ['--cache-mib', str(cache)]

    text_todo = [p for p in todo if p != 'vision']
    for part in text_todo:
        ext = out_dir / f'{part}.extract'
        if not (resume and Path(f'{ext}.txt').exists()):
            ids = CORPUS / f'{part}.ids'
            if not ids.exists():
                sys.exit(f'{ids} is missing: run the corpus step first')
            cmd = [automoe_bin, '--model', model_path, '--corpus', ids, '--out', ext, '--k', TOPK_K,
                   '--chunk', AUTOMOE_CHUNK, *extra]
            log(' '.join(str(c) for c in cmd))
            started = time.time()
            with open(out_dir / f'{part}.extract.log', 'w') as logf:
                run(['flock', GPU_LOCK, *cmd], stdout=logf, stderr=subprocess.STDOUT)
            log(f'automoe extract {part}: {time.time() - started:.0f} s')
            (out_dir / f'{part}.json').unlink(missing_ok=True)  # the score of the extraction just replaced
        compare_records(REF / part, ext, out_dir / f'{part}.json', out_dir / f'{part}.compare.log')

    if 'vision' in todo:
        cmd = [automoe_bin, '--model', model_path, '--ref', REF / 'vision',
               '--out', out_dir / 'vision.json', '--chunk', AUTOMOE_CHUNK, '--mmproj', AUTOMOE_MMPROJ, *extra]
        log(' '.join(str(c) for c in cmd))
        started = time.time()
        with open(out_dir / 'vision.log', 'w') as logf:
            run(['flock', GPU_LOCK, *cmd], stdout=logf, stderr=subprocess.STDOUT)
        log(f'automoe vision: {time.time() - started:.0f} s')


def step_automoe(*raw_args):
    """Scores automoe_kld against the recorded reference using the family's candidate model."""
    ap = argparse.ArgumentParser(prog='kld.py automoe', description=step_automoe.__doc__)
    ap.add_argument('parts', nargs='*', default=[FAST], help='parts to score (default: fast)')
    _add_automoe_args(ap)
    args = ap.parse_args(raw_args)
    _run_automoe_parts(args.parts, ple_path=AUTOMOE_PLE, out_dir=args.out_dir, automoe_bin=args.automoe_bin,
                       gpus=args.gpus, kv_cache_type=args.kv_cache_type, resume=args.resume, cache_mib=args.cache_mib)


def step_fast(*raw_args):
    """Runs the fast stratified tier: corpus fast, reference record, llama.cpp baseline, automoe, and gate."""
    ap = argparse.ArgumentParser(prog='kld.py fast', description=step_fast.__doc__)
    _add_automoe_args(ap)
    ap.add_argument('--record', action='store_true', help='print the gate markdown table')
    args = ap.parse_args(raw_args)
    step_corpus(FAST)
    step_record(FAST)
    step_score(BASELINE_RUN, FAST)
    out_dir = args.out_dir if args.out_dir is not None else AUTOMOE_DIR
    _run_automoe_parts([FAST], ple_path=AUTOMOE_PLE, out_dir=out_dir, automoe_bin=args.automoe_bin,
                       gpus=args.gpus, kv_cache_type=args.kv_cache_type, resume=args.resume, cache_mib=args.cache_mib)
    baseline_path = BASELINES / f'{MODEL}.json'
    if baseline_path.is_file():
        baseline = _load_baseline(baseline_path, MODEL)
        if FAST in baseline.get('parts', {}):
            gate_args = [str(out_dir), '--parts', FAST]
            if args.record:
                gate_args.append('--record')
            step_gate(*gate_args)


def step_release(*raw_args):
    """Runs the release KLD gate (`fast` + 64k `long64k`): corpus, K=512 reference, llama.cpp baseline, automoe,
    and automatic gate against baselines/<family>.json."""
    ap = argparse.ArgumentParser(prog='kld.py release', description=step_release.__doc__)
    _add_automoe_args(ap)
    ap.add_argument('--record', action='store_true', help='print the gate markdown table')
    ap.add_argument('--update-baseline', action='store_true',
                    help='record/update fast and long64k metrics in tools/kld/baselines/<family>.json')
    args = ap.parse_args(raw_args)
    step_corpus(*RELEASE_PARTS)
    step_record(*RELEASE_PARTS)
    step_score(BASELINE_RUN, *RELEASE_PARTS)
    out_dir = args.out_dir if args.out_dir is not None else AUTOMOE_DIR
    _run_automoe_parts(list(RELEASE_PARTS), ple_path=AUTOMOE_PLE, out_dir=out_dir, automoe_bin=args.automoe_bin,
                       gpus=args.gpus, kv_cache_type=args.kv_cache_type, resume=args.resume, cache_mib=args.cache_mib)
    parts_csv = ','.join(RELEASE_PARTS)
    if args.update_baseline:
        step_gate(str(out_dir), '--parts', parts_csv, '--update-baseline')
        return
    baseline_path = BASELINES / f'{MODEL}.json'
    if baseline_path.is_file():
        baseline = _load_baseline(baseline_path, MODEL)
        if all(p in baseline.get('parts', {}) for p in RELEASE_PARTS):
            gate_args = [str(out_dir), '--parts', parts_csv]
            if args.record:
                gate_args.append('--record')
            step_gate(*gate_args)


# ---------------------------------------------------------------------------------------------------------- gate

METRICS = ('kld_mean', 'kld_p99', 'same_top', 'ppl')


def _load_baseline(path, family):
    if not path.is_file():
        print(f'kld gate: baseline file not found: {path}', file=sys.stderr)
        sys.exit(2)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        print(f'kld gate: {path}: {exc}', file=sys.stderr)
        sys.exit(2)
    if data.get('family', family) != family:
        print(f'kld gate: {path} is for family {data.get("family")!r}, not {family}', file=sys.stderr)
        sys.exit(2)
    return data


def _extract_metrics(d):
    return {k: float(d[k]) for k in METRICS if k in d}


def _mean_passes(mean, ref, gate, floor, use_slack):
    if ref > 0.0 and mean / ref <= gate:
        return True
    if use_slack and mean <= ref + 0.0005:
        return True
    return floor is not None and 0.0 < ref < floor and mean <= ref + floor


def _check_part_metrics(actual, ref, gate, floor, prefix, is_ratchet):
    failures = []
    has_extended = any(k in ref for k in ('kld_p99', 'same_top', 'ppl'))
    ref_mean = float(ref['kld_mean'])
    if is_ratchet:
        mean_ok = actual['kld_mean'] <= max(ref_mean * gate, ref_mean + 0.0005)
    else:
        mean_ok = _mean_passes(actual['kld_mean'], ref_mean, gate, floor, has_extended)
    if not mean_ok:
        failures.append(f'{prefix}.mean')
    if 'kld_p99' in ref and 'kld_p99' in actual:
        ref_p99 = float(ref['kld_p99'])
        if actual['kld_p99'] > max(ref_p99 * 1.5, ref_p99 + 0.02):
            failures.append(f'{prefix}.p99')
    if 'same_top' in ref and 'same_top' in actual:
        ref_same = float(ref['same_top'])
        bound = ref_same - 0.005 if is_ratchet else min(0.98, ref_same - 0.005)
        if actual['same_top'] < bound:
            failures.append(f'{prefix}.same_top')
    if 'ppl' in ref and 'ppl' in actual:
        ref_ppl = float(ref['ppl'])
        if abs(actual['ppl'] - ref_ppl) > max(0.005 * abs(ref_ppl), 0.02):
            failures.append(f'{prefix}.ppl')
    return failures, has_extended


def step_gate(*raw_args):
    """Checks a score directory against tools/kld/baselines/<family>.json."""
    ap = argparse.ArgumentParser(prog='kld.py gate', description=step_gate.__doc__)
    ap.add_argument('scores', nargs='?', type=Path, default=None,
                    help='directory of automoe_kld part JSONs (default: <OUT>/scores/automoe)')
    ap.add_argument('--parts', default='', help='comma-separated subset (default: every JSON present)')
    ap.add_argument('--baseline', type=Path, default=None,
                    help='baseline JSON (default: tools/kld/baselines/<family>.json)')
    ap.add_argument('--record', action='store_true', help='print the markdown table')
    ap.add_argument('--update-baseline', action='store_true',
                    help='update automoe (and llama if scored) metrics in the baseline JSON for gated parts')
    args = ap.parse_args(raw_args)

    scores_dir = args.scores if args.scores is not None else AUTOMOE_DIR
    if not scores_dir.is_dir():
        print(f'kld gate: {scores_dir} is not a directory', file=sys.stderr)
        sys.exit(2)
    wanted = [p.strip() for p in args.parts.split(',') if p.strip()] or None
    rows = []
    for path in sorted(scores_dir.glob('*.json')):
        if path.name == 'compare.json':
            continue
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            print(f'kld gate: {path}: {exc}', file=sys.stderr)
            sys.exit(2)
        part = data.get('part', path.stem)
        if wanted is not None and part not in wanted:
            continue
        rows.append((part, data))
    if not rows:
        print(f'kld gate: no part JSONs in {scores_dir} (wanted {wanted})', file=sys.stderr)
        sys.exit(2)

    baseline_path = args.baseline if args.baseline is not None else BASELINES / f'{MODEL}.json'
    baseline = _load_baseline(baseline_path, MODEL)
    gate = float(baseline.get('gate', 1.02))
    floor = baseline.get('absolute_floor')
    base_parts = baseline.get('parts', {})

    text_rows = [(p, d) for p, d in rows if p != 'vision']
    vision_rows = [(p, d) for p, d in rows if p == 'vision']

    if args.update_baseline:
        parts_obj = baseline.setdefault('parts', {})
        for part, data in text_rows:
            entry = parts_obj.setdefault(part, {})
            entry['n'] = int(data['all']['n'])
            entry['automoe'] = _extract_metrics(data['all'])
            llama_file = OUT / 'scores' / BASELINE_RUN / f'{part}.json'
            if llama_file.is_file():
                llama_data = json.loads(llama_file.read_text(encoding='utf-8'))
                entry['llama'] = _extract_metrics(llama_data['all'])
        write_atomic(baseline_path, (json.dumps(baseline, indent=2) + '\n').encode('utf-8'))
        log(f'updated baseline {baseline_path} for {[p for p, _ in text_rows]}')
        return

    failed = []
    pooled_n = 0
    pooled_sum = 0.0
    pooled_ref = 0.0
    all_extended = True

    if text_rows:
        unknown = [p for p, _ in text_rows if p not in base_parts]
        if unknown:
            print(f'kld gate: no {MODEL} baseline entry for {unknown}', file=sys.stderr)
            sys.exit(2)
        any_ext = any(
            any(k in base_parts[p].get(side, {}) for k in ('kld_p99', 'same_top', 'ppl'))
            for p, _ in text_rows
            for side in ('llama', 'automoe')
        )
        if args.record:
            if any_ext:
                print('| part | positions | automoe mean | llama mean | ratio | p99 | same top | PPL | gate |')
                print('|---|---:|---:|---:|---:|---:|---:|---:|---|')
            else:
                print('| part | positions | automoe | llama.cpp | ratio | gate |')
                print('|---|---:|---:|---:|---:|---|')

        for part, data in text_rows:
            base = base_parts[part]
            a = _extract_metrics(data['all'])
            n = int(data['all']['n'])
            if 'n' in base and int(base['n']) != n:
                print(f'kld gate: {part}: {n} positions, the baseline has {base["n"]}', file=sys.stderr)
                sys.exit(2)
            part_failures = []
            notes = []
            part_ext = False
            # Pooled fast+long64k is the main llama.cpp gate (larger corpus = less tail noise). Individual parts
            # ratchet against automoe's baseline when present, and only gate directly against llama.cpp if no
            # automoe baseline exists yet and a single part is being checked.
            if 'llama' in base:
                f, ext = _check_part_metrics(a, base['llama'], gate, floor, 'llama', is_ratchet=False)
                if len(text_rows) == 1 and 'automoe' not in base:
                    part_failures += f
                part_ext = part_ext or ext
                ref_m = float(base['llama']['kld_mean'])
                ratio = a['kld_mean'] / ref_m if ref_m else 0.0
                if ext:
                    notes.append(f'llama mean {ref_m:.6f} ratio {ratio:.4f}, p99 {base["llama"]["kld_p99"]:.6f}, '
                                 f'same_top {base["llama"]["same_top"]:.4f}, ppl {base["llama"]["ppl"]:.4f}')
                else:
                    notes.append(f'{a["kld_mean"]:.6f} / {ref_m:.6f} = {ratio:.4f}x')
            if 'automoe' in base:
                f, ext = _check_part_metrics(a, base['automoe'], gate, None, 'ratchet', is_ratchet=True)
                part_failures += f
                part_ext = part_ext or ext
                ref_m = float(base['automoe']['kld_mean'])
                ratio = a['kld_mean'] / ref_m if ref_m else 0.0
                notes.append(f'automoe baseline mean {ref_m:.6f} ratio {ratio:.4f}')
            if not part_ext:
                all_extended = False

            ok = not part_failures
            if not ok:
                failed.append(part)
            ref_obj = base.get('llama', base.get('automoe'))
            ref_mean = float(ref_obj['kld_mean']) if ref_obj else 0.0
            ratio_str = f'{a["kld_mean"] / ref_mean:.4f}' if ref_mean else '-'
            verdict = 'pass' if ok else 'FAIL'
            if args.record:
                if any_ext:
                    p99 = f'{a["kld_p99"]:.6f}' if 'kld_p99' in a else ''
                    same = f'{100 * a["same_top"]:.2f}%' if 'same_top' in a else ''
                    ppl = f'{a["ppl"]:.4f}' if 'ppl' in a else ''
                    print(f'| {part} | {n:,} | {a["kld_mean"]:.6f} | {ref_mean:.6f} | {ratio_str} | '
                          f'{p99} | {same} | {ppl} | {verdict} |')
                else:
                    print(f'| {part} | {n:,} | {a["kld_mean"]:.6f} | {ref_mean:.6f} | {ratio_str} | {verdict} |')
            else:
                if part_ext:
                    print(f'{part:>6}: mean {a["kld_mean"]:.6f} p99 {a.get("kld_p99", 0.0):.6f} '
                          f'same_top {100 * a.get("same_top", 0.0):.2f}% ppl {a.get("ppl", 0.0):.4f} '
                          f'({"; ".join(notes)})' + (f' FAIL {", ".join(part_failures)}' if part_failures else ''))
                else:
                    print(f'{part:>6}: {a["kld_mean"]:.6f} / {ref_mean:.6f} = {ratio_str}x'
                          + (f' FAIL {", ".join(part_failures)}' if part_failures else ''))
            pooled_n += n
            pooled_sum += n * a['kld_mean']
            pooled_ref += n * ref_mean

        if pooled_n > 0:
            pooled = pooled_sum / pooled_n
            pooled_ref_mean = pooled_ref / pooled_n
            ok_pooled = _mean_passes(pooled, pooled_ref_mean, gate, floor, all_extended)
            if not ok_pooled:
                failed.append('pooled')
            pratio = f'{pooled / pooled_ref_mean:.4f}' if pooled_ref_mean else '-'
            verdict = 'pass' if ok_pooled else 'FAIL'
            if args.record:
                if any_ext:
                    print(f'| **pooled** | {pooled_n:,} | {pooled:.6f} | {pooled_ref_mean:.6f} | '
                          f'{pratio} | | | | {verdict} |')
                else:
                    print(f'| **pooled** | {pooled_n:,} | {pooled:.6f} | {pooled_ref_mean:.6f} | {pratio} | {verdict} |')
            else:
                print(f'pooled: {pooled:.6f} / {pooled_ref_mean:.6f} = {pratio}x')

    vision_base = baseline.get('vision', {})
    for _, data in vision_rows:
        mmproj = Path(data.get('mmproj', '')).name
        if mmproj not in vision_base:
            print(f'kld gate: no {MODEL} vision reference for mmproj {mmproj!r}', file=sys.stderr)
            sys.exit(2)
        vref = vision_base[mmproj]
        ref_n, ref_mean = int(vref['all']['n']), float(vref['all']['kld_mean'])
        n, mean = int(data['all']['n']), float(data['all']['kld_mean'])
        if n != ref_n:
            print(f'kld gate: vision: {n} positions, the reference has {ref_n}', file=sys.stderr)
            sys.exit(2)
        ratio = mean / ref_mean
        ok = ratio <= gate
        if not ok:
            failed.append('vision')
        if args.record:
            print('\n| mmproj | positions | automoe | llama.cpp | ratio | gate |')
            print('|---|---:|---:|---:|---:|---|')
            print(f'| {mmproj} | {n:,} | {mean:.6f} | {ref_mean:.6f} | {ratio:.4f} | {"pass" if ok else "FAIL"} |')
        else:
            print(f'vision: {mean:.6f} / {ref_mean:.6f} = {ratio:.4f}x ({mmproj})')
        images = data.get('groups', {}).get('images', {})
        if args.record and images:
            print('\n| image | positions | automoe | llama.cpp | ratio | |')
            print('|---|---:|---:|---:|---:|---|')
        for image, stats in images.items():
            iref = vref.get('images', {}).get(image)
            if iref is None:
                print(f'kld gate: no vision reference for image {image}', file=sys.stderr)
                sys.exit(2)
            if int(stats['n']) != int(iref['n']):
                print(f'kld gate: image {image}: {stats["n"]} positions, reference has {iref["n"]}', file=sys.stderr)
                sys.exit(2)
            imean = float(stats['kld_mean'])
            iratio = imean / float(iref['kld_mean'])
            if args.record:
                print(f'| {image} | {int(stats["n"]):,} | {imean:.6f} | {float(iref["kld_mean"]):.6f} | '
                      f'{iratio:.4f} | |')
            else:
                print(f'vision/{image}: {imean:.6f} / {float(iref["kld_mean"]):.6f} = {iratio:.4f}x (recorded)')

    if text_rows and all_extended and not vision_rows:
        limit = 'baseline bounds (mean/p99/same-top/PPL and automoe ratchet)'
    else:
        limit = f'at most {gate:.2f}x llama.cpp, pooled and per part'
    if failed:
        print(f'kld gate: FAIL on {", ".join(failed)} ({limit})')
        sys.exit(1)
    print(f'kld gate: pass ({limit})')


# ------------------------------------------------------------------------------------------------------- compare

def step_compare(*raw_args):
    """Scores llama.cpp and automoe on the same GGUF and prints the per-part + pooled ratio table (1.02x gate)."""
    ap = argparse.ArgumentParser(prog='kld.py compare', description=step_compare.__doc__)
    ap.add_argument('--gguf', type=Path, required=True, help='main GGUF passed to both engines')
    ap.add_argument('--ple', type=Path, default=None, help='optional PLE GGUF (defaults to family PLE if set)')
    ap.add_argument('--no-ple', action='store_true', help='do not pass a PLE table')
    ap.add_argument('--parts', default=','.join(RELEASE_PARTS),
                    help='comma-separated parts or "release" (default: fast,long64k)')
    ap.add_argument('--gpus', default=None, help='comma-separated GPU indices passed to automoe_kld --gpus')
    ap.add_argument('--kv-cache-type', choices=('f16', 'q8_0'), default=None)
    ap.add_argument('--bin', dest='automoe_bin', type=Path, default=DEFAULT_AUTOMOE_BIN)
    ap.add_argument('--run', default=None, help='run directory name under <OUT>/scores/ (default: from GGUF name)')
    ap.add_argument('--cache-mib', default=None, help='VRAM expert cache in MiB for automoe_kld')
    ap.add_argument('--resume', action='store_true', help='skip already-scored automoe parts')
    args = ap.parse_args(raw_args)

    gguf = args.gguf
    if not gguf.is_file():
        print(f'kld compare: model not found: {gguf}', file=sys.stderr)
        sys.exit(2)
    ple = None if args.no_ple else (args.ple if args.ple is not None else AUTOMOE_PLE)
    if ple is not None and not Path(ple).is_file():
        print(f'kld compare: PLE table not found: {ple}', file=sys.stderr)
        sys.exit(2)
    parts = [p.strip() for p in args.parts.split(',') if p.strip()]
    if args.parts == 'release':
        parts = list(RELEASE_PARTS)
    if not parts or any(p not in RELEASE_PARTS for p in parts):
        print(f'kld compare: invalid --parts {args.parts!r}', file=sys.stderr)
        sys.exit(2)

    run_name = args.run
    if not run_name:
        stem = re.sub(r'-00001-of-\d+$', '', gguf.stem)
        run_name = re.sub(r'[^A-Za-z0-9._-]', '-', stem) or 'compare'
    run_dir = OUT / 'scores' / run_name
    llama_dir = run_dir / 'llama'
    automoe_dir = run_dir / 'automoe'
    llama_dir.mkdir(parents=True, exist_ok=True)
    automoe_dir.mkdir(parents=True, exist_ok=True)

    llama_base_flags = ['-m', gguf]
    if ple is not None:
        llama_base_flags += ['--ple', ple]
    llama_base_flags += ['-fa', 'on', '-t', '8']
    if MODEL == 'nemochonk':
        llama_base_flags += ['-ngl', '99', '-ot', 'exps=CPU', '-fit', 'off']
    elif MODEL == 'hy_v4_flash':
        llama_base_flags += ['-ngl', '99', '-cmoe', '--moe-cache-mib', '4096', '-lm', 'mmap', '-fit', 'off']

    for part in parts:
        out_json = llama_dir / f'{part}.json'
        if out_json.exists():
            log(f'compare llama {part}: done')
            continue
        prefix = REF / part
        if not Path(f'{prefix}.txt').exists():
            print(f'kld compare: missing reference {prefix}.txt', file=sys.stderr)
            sys.exit(2)
        ext = llama_dir / f'{part}.extract'
        if not Path(f'{ext}.txt').exists():
            ids = CORPUS / f'{part}.ids'
            if not ids.exists():
                print(f'kld compare: missing corpus {ids}', file=sys.stderr)
                sys.exit(2)
            tool('record', ['--corpus', ids, '--out', ext, '--k', TOPK_K],
                 [*llama_base_flags, *BATCH, '-c', context(ids)], {}, llama_dir / f'{part}.extract.log')
        compare_records(prefix, ext, out_json, llama_dir / f'{part}.compare.log')

    _run_automoe_parts(parts, model_path=gguf, ple_path=ple, out_dir=automoe_dir,
                       automoe_bin=args.automoe_bin, gpus=args.gpus,
                       kv_cache_type=args.kv_cache_type, resume=args.resume, cache_mib=args.cache_mib)

    gate = 1.02
    baseline_path = BASELINES / f'{MODEL}.json'
    floor = _load_baseline(baseline_path, MODEL).get('absolute_floor') if baseline_path.is_file() else None
    rows = []
    for part in parts:
        lj = json.loads((llama_dir / f'{part}.json').read_text(encoding='utf-8'))
        aj = json.loads((automoe_dir / f'{part}.json').read_text(encoding='utf-8'))
        nl, ml = int(lj['all']['n']), float(lj['all']['kld_mean'])
        na, ma = int(aj['all']['n']), float(aj['all']['kld_mean'])
        if nl != na or not math.isfinite(ml) or not math.isfinite(ma) or ml <= 0.0:
            print(f'kld compare: {part}: incompatible scores (llama n={nl} mean={ml}, automoe n={na} mean={ma})',
                  file=sys.stderr)
            sys.exit(2)
        ratio = ma / ml
        rows.append({'part': part, 'positions': nl, 'llama_cpp': ml, 'automoe': ma,
                     'ratio': ratio, 'pass': _mean_passes(ma, ml, gate, floor, use_slack=True)})

    total_n = sum(r['positions'] for r in rows)
    pooled_l = sum(r['positions'] * r['llama_cpp'] for r in rows) / total_n
    pooled_a = sum(r['positions'] * r['automoe'] for r in rows) / total_n
    pooled_ratio = pooled_a / pooled_l
    pooled = {'positions': total_n, 'llama_cpp': pooled_l, 'automoe': pooled_a,
              'ratio': pooled_ratio, 'pass': _mean_passes(pooled_a, pooled_l, gate, floor, use_slack=True)}
    passed = pooled['pass']

    print('\n| part | positions | llama.cpp | automoe | ratio | pass |')
    print('|---|---:|---:|---:|---:|---|')
    for r in rows:
        print(f'| {r["part"]} | {r["positions"]:,} | {r["llama_cpp"]:.6f} | {r["automoe"]:.6f} | '
              f'{r["ratio"]:.4f} | {"pass" if r["pass"] else "warn"} |')
    print(f'| **pooled** | {pooled["positions"]:,} | {pooled["llama_cpp"]:.6f} | {pooled["automoe"]:.6f} | '
          f'{pooled["ratio"]:.4f} | {"pass" if pooled["pass"] else "**FAIL**"} |')

    summary_path = run_dir / 'compare.json'
    summary = {
        'run': run_name,
        'model': MODEL,
        'gate': gate,
        'parts': rows,
        'pooled': pooled,
        'pass': passed,
        'generated': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    write_atomic(summary_path, (json.dumps(summary, indent=2) + '\n').encode('utf-8'))
    print(f'\nsummary: {summary_path}')
    if not passed:
        print(f'kld compare: FAIL (pooled must be at most {gate:.2f}x llama.cpp)')
        sys.exit(1)
    print('kld compare: PASS')


def fmt_stats(s):
    if not s.get('n'):
        return '| 0 | | | | | | | | |'
    ppl = f'{s["ppl"]:.4f}' if 'ppl' in s else ''
    return (f'| {s["n"]} | {s["kld_mean"]:.6f} +/- {s["kld_stderr"]:.6f} | {s["kld_median"]:.6f} | {s["kld_p90"]:.6f} | '
            f'{s["kld_p99"]:.6f} | {s["kld_p999"]:.6f} | {s["kld_max"]:.4f} | {100 * s["same_top"]:.2f}% | {ppl} |')


def step_table(*names):
    head = '| positions | mean KLD | median | p90 | p99 | p99.9 | max | same top | PPL |\n|---|---|---|---|---|---|---|---|---|'
    for name in names:
        print(f'\n### {name}\n')
        print('| part ' + head.replace('\n', '\n|---'))
        depth = None
        for part in RELEASE_PARTS:
            f = OUT / 'scores' / name / f'{part}.json'
            if not f.exists():
                continue
            j = json.loads(f.read_text())
            print(f'| {part} ' + fmt_stats(j['all']))
            depth = j.get('depth', depth)
        if depth:
            print('\n| long, depth ' + head.replace('\n', '\n|---'))
            for b, s in depth.items():
                print(f'| {b} ' + fmt_stats(s))
        vf = OUT / 'scores' / name / 'vision.json'
        if vf.exists():
            j = json.loads(vf.read_text())
            print('| vision ' + fmt_stats(j['all']))
            print('\n| vision image ' + head.replace('\n', '\n|---'))
            for image, s in j.get('groups', {}).get('images', {}).items():
                print(f'| {image} ' + fmt_stats(s))
            print('\n| vision kind ' + head.replace('\n', '\n|---'))
            for kind, s in j.get('groups', {}).get('kinds', {}).items():
                print(f'| {kind} ' + fmt_stats(s))


# ------------------------------------------------------------------------------------------------------------ main

STEPS = ['build', 'corpus', 'vision-generate', 'vision-corpus', 'record', 'score', 'automoe',
         'fast', 'release', 'gate', 'compare', 'table']


def parse_model(argv):
    """Strips an optional --model NAME / --model=NAME anywhere from argv, default qwen4."""
    model, rest, i = 'qwen4', [], 0
    while i < len(argv):
        a = argv[i]
        if a == '--model':
            if i + 1 >= len(argv):
                sys.exit('--model needs a value (qwen4, gemma4, nemochonk or hy_v4_flash)')
            model, i = argv[i + 1], i + 2
        elif a.startswith('--model='):
            model, i = a.split('=', 1)[1], i + 1
        else:
            rest.append(a)
            i += 1
    if model not in ('qwen4', 'gemma4', 'nemochonk', 'hy_v4_flash'):
        sys.exit(f'unknown model {model}; models: qwen4 gemma4 nemochonk hy_v4_flash')
    return model, rest


def main():
    raw = sys.argv[1:]
    model, argv = parse_model(raw)
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return
    if argv[0] not in STEPS:
        sys.exit(__doc__)
    configure(model, need_env=(argv[0] != 'gate' and '-h' not in argv[1:] and '--help' not in argv[1:]))
    verify_frozen()
    globals()[f'step_{argv[0].replace("-", "_")}'](*argv[1:])


if __name__ == '__main__':
    main()
