#!/usr/bin/env python3
"""The BF16 KLD reference: corpus, chat transcripts, top-K records, scores. See README.md.

Usage: python3 -I tools/kld/kld.py <step> [args]

Steps:
  build              configure and build the `kld` program against the llama.cpp build
  corpus [part ...]  download the sources, assemble the text and tokenize it into corpus/<part>.ids
                     (chat needs `generate` first); parts: wiki code text chat long
  generate           BF16 answers the prompts in prompts/*.json through llama-server (both GPUs, under the lock)
  vision-generate    writes the vision prompt files from vision_prompts.json, then BF16 answers them (greedy)
  vision-corpus      assembles corpus/vision.json from the answered vision prompt files
  kcheck             the K validation of step 2: full-logit KLD against the top-K bound for several K
  record [part ...]  the BF16 reference, unfused, into ref/<part>.{txt,bin} (both GPUs, under the lock)
  score RUN [part ...]
                     score a candidate (a key of RUNS) against the reference into scores/RUN/<part>.json
  table RUN ...      print the Markdown tables of finished score runs
  manifest           rewrite manifest.sha256 from the corpus and reference files

Every step skips what is already done (a finished part, a finished transcript), so a stopped run resumes where it
left off. Delete an output to redo it.

Environment: AUTOMOE_TEST_DATA (default <repo>/.temp-data), AUTOMOE_TEST_LLAMA_CPP (a llama.cpp checkout at the
pinned commit, built in build/), AUTOMOE_TEST_MODEL_DIR (the Qwen4-35B-A3B snapshot directory); for the vision
part also AUTOMOE_TEST_VISION_IMAGES (the images, see tools/fixtures/vision_fixtures.py fetch) and
AUTOMOE_TEST_VISION_Q8_MMPROJ.
"""
import concurrent.futures
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / 'tools' / 'kld'
sys.path.insert(0, str(REPO / 'tools'))
from dev_env import data_root, llama_cpp, model_dir, vision_images  # noqa: E402

DATA = data_root()
LLAMA = llama_cpp()
BIN = LLAMA / 'build' / 'bin'
AUTOMOE_TEST_MODEL_DIR = model_dir()
BF16 = AUTOMOE_TEST_MODEL_DIR / 'BF16' / 'Qwen4-35B-A3B-BF16-00001-of-00003.gguf'
Q4 = AUTOMOE_TEST_MODEL_DIR / 'UD-Q4_K_XL' / 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
ENGRAM = AUTOMOE_TEST_MODEL_DIR / 'engram' / 'Qwen4-35B-A3B-engram-Q8_0.gguf_file'

OUT = DATA / 'kld'
CORPUS = OUT / 'corpus'
CHAT = CORPUS / 'chat'
TOOL = REPO / 'build' / 'kld' / 'kld'
GPU_LOCK = '/tmp/automoe-gpu.lock'
SERVER_PORT = 18094

# Generation: the GGUF's general.sampling.* defaults (temp 1, top-k 20, top-p 0.95), every other sampler off.
SEED = 20
MAX_GEN = 4096
SAMPLING = {'temperature': 1.0, 'top_k': 20, 'top_p': 0.95, 'min_p': 0.0}
# BF16 on both GPUs, routed experts in RAM behind llama.cpp's GPU expert cache, 16 slots
GEN_ARGS = ['-m', BF16, '-fa', 'on', '-t', '8', '-fit', 'off', '-ngl', '99', '-cmoe', '--moe-cache-mib', '26000',
            '-c', str(16 * 6144), '-np', '16']

# Entries per position in the reference files, chosen by `kcheck` from KCHECK.
KCHECK = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
K = 2048
# Teacher-forced runs (record and score). The reference: BF16 on both GPUs with the inline BF16 PLE table, CUDA op
# fusion off. Candidates: UD-Q4_K_XL with the engram PLE table. llama.cpp's default placement (-fit on)
# was the fastest for BF16: it fills both GPUs with layers and keeps the rest of the routed experts
# in RAM, which it uploads per ubatch. For UD-Q4_K_XL it puts everything on the GPUs.
BATCH = ['-b', '4096', '-ub', '4096']  # added to the model arguments
BF16_ARGS = ['-m', BF16, '-fa', 'on', '-t', '8']
Q4_ARGS = ['-m', Q4, '--ple', ENGRAM, '-fa', 'on', '-t', '8']
UNFUSED = {'GGML_CUDA_DISABLE_FUSION': '1'}
REFERENCE = (BF16_ARGS, UNFUSED)
RUNS = {
    'bf16-unfused': REFERENCE,  # the reference against itself: KLD 0 up to the fp32 storage of the records
    'bf16-fused': (BF16_ARGS, {}),  # the noise floor of the reference
    'q4-fused': (Q4_ARGS, {}),  # llama.cpp's default
    'q4-unfused': (Q4_ARGS, UNFUSED),
    'q4-fused-repeat': (Q4_ARGS, {}),  # run-to-run spread
}

# Vision part: the 12 image prompts, the BF16 main + BF16 mmproj reference, and the same-quant runs.
# The questions are in vision_prompts.json; the prompt files built from them hold the absolute image path and the
# BF16 answer, so they live in the data root.
VISION_QUESTIONS = HERE / 'vision_prompts.json'
VISION_PROMPTS = OUT / 'vision-prompts'
# -fitt 3000: default -fit's 1 GiB margin is smaller than the tower's graph for a 4056-row image, which then fails
# to allocate on GPU 0; -ub 1024 keeps that graph and the text ubatch buffers small.
VISION_RUN_FLAGS = ['-c', '8192', '-b', '4096', '-ub', '1024', '-fit', 'on', '-fitt', '3000']
VISION_ARGS = [*BF16_ARGS, *VISION_RUN_FLAGS]
VISION_MMPROJS = {
    'bf16': AUTOMOE_TEST_MODEL_DIR / 'mmproj-BF16.gguf',
    'f16': AUTOMOE_TEST_MODEL_DIR / 'mmproj-F16.gguf',
    'q8_0': Path(os.environ.get('AUTOMOE_TEST_VISION_Q8_MMPROJ', '/nonexistent')),
}
VISION_RUNS = {
    'bf16-vision-bf16': (*REFERENCE, 'bf16'),  # the noise floor of the reference on the same positions
    'q4-vision-bf16': (Q4_ARGS, {}, 'bf16'),
    'q4-vision-f16': (Q4_ARGS, {}, 'f16'),
    'q4-vision-q8_0': (Q4_ARGS, {}, 'q8_0'),
}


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


def write_atomic(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def step_build():
    run(['cmake', '-S', HERE, '-B', TOOL.parent, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', f'-DLLAMA_CPP_DIR={LLAMA}'])
    run(['cmake', '--build', TOOL.parent])


# ---------------------------------------------------------------------------------------------------------- corpus

PARTS = ['wiki', 'code', 'text', 'chat', 'long']
SEQ_LEN = 4096


def fetch(name, src):
    """The downloaded file of a source, checked against its SHA-256."""
    path = DATA / 'downloads' / 'kld' / name / src['url'].rsplit('/', 1)[1]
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


def corpus_chat():
    prompts = sorted((HERE / 'prompts').glob('*.json'))
    seqs = []
    for p in prompts:
        f = CHAT / f'{p.stem}.json'
        if not f.exists():
            sys.exit(f'{f} is missing: run the generate step first')
        rec = json.loads(f.read_text(encoding='utf-8'))
        ids = rec['prompt_ids'] + rec['gen_ids']
        seqs.append((f'chat.{p.stem}', len(rec['prompt_ids']), ids))
    write_ids('chat', seqs)


def step_corpus(*parts):
    cfg = json.loads((HERE / 'sources.json').read_text(encoding='utf-8'))
    for part in parts or PARTS:
        if (CORPUS / f'{part}.ids').exists():
            log(f'corpus {part}: done')
            continue
        if part == 'chat':
            corpus_chat()
            continue
        (CORPUS / part).mkdir(parents=True, exist_ok=True)
        seqs = []
        for e in cfg['parts'][part]:
            files = source_files(fetch(e['source'], cfg['sources'][e['source']]), e.get('files'))
            if 'comment' in e:
                text = ''.join(f'{e["comment"]} {name}\n{body.rstrip()}\n\n' for name, body in files)
            else:
                text = ''.join(body for _, body in files)
            text = text.replace('\r\n', '\n').lstrip('\ufeff')
            if 'cut' in e:
                text = cut(text, e['cut'])
            n_seq, length = e['sequences'], e.get('length', SEQ_LEN)
            # tokenize only about what is needed (well over 1 token per 8 characters in every source)
            dst = CORPUS / part / f'{e["label"]}.txt'
            write_atomic(dst, text[:8 * n_seq * length].encode('utf-8'))
            ids = tokenize_file(dst)
            if len(ids) < n_seq * length:
                sys.exit(f'{dst}: {len(ids)} tokens, {n_seq} x {length} needed')
            for s in range(n_seq):
                seqs.append((f'{part}.{e["label"]}.{s}', length, ids[s * length:(s + 1) * length]))
        write_ids(part, seqs)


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


# -------------------------------------------------------------------------------------------------------- generate

def step_generate():
    CHAT.mkdir(parents=True, exist_ok=True)
    prompts = sorted((HERE / 'prompts').glob('*.json'))
    todo = [p for p in prompts if not (CHAT / f'{p.stem}.json').exists()]
    log(f'generate: {len(prompts) - len(todo)} of {len(prompts)} transcripts done')
    if not todo:
        return
    server = Server(GEN_ARGS, CHAT / 'server.log')

    def one(path):
        body = json.loads(path.read_text(encoding='utf-8'))
        prompt = post('/apply-template', body)['prompt']
        ids = post('/tokenize', {'content': prompt, 'add_special': True, 'parse_special': True})['tokens']
        t0 = time.time()
        req = {'prompt': ids, 'n_predict': MAX_GEN, **SAMPLING, 'seed': SEED, 'return_tokens': True,
               'cache_prompt': False}
        r = post('/completion', req)
        gen = r['tokens']
        rec = {'name': path.stem, 'request': {k: v for k, v in req.items() if k != 'prompt'}, 'prompt': prompt,
               'prompt_ids': ids, 'gen_ids': gen, 'stop_type': r['stop_type'], 'text': r['content'],
               'seconds': round(time.time() - t0, 1)}
        write_atomic(CHAT / f'{path.stem}.json', (json.dumps(rec, ensure_ascii=False) + '\n').encode())
        log(f'generate {path.stem}: {len(ids)} prompt + {len(gen)} generated tokens, stop {r["stop_type"]}, '
            f'{rec["seconds"]} s')

    t0 = time.time()
    with server:
        pool = concurrent.futures.ThreadPoolExecutor(16)
        try:
            for f in concurrent.futures.as_completed([pool.submit(one, p) for p in todo]):
                f.result()
        finally:
            # on a failed request, drop the queued ones; stopping the server ends the ones in flight
            pool.shutdown(wait=False, cancel_futures=True)
    log(f'generate: {time.time() - t0:.0f} s')
    (CHAT / 'run.txt').write_text(
        'command: ' + ' '.join(str(c) for c in server.cmd) + '\n'
        'requests: POST /apply-template with prompts/<name>.json as the body; POST /tokenize {"content": prompt, '
        '"add_special": true, "parse_special": true}; POST /completion with the ids and the "request" field of '
        '<name>.json, 16 requests at a time\n')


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


def step_vision_generate():
    """The BF16 answers of the 12 image prompts, greedy, at most 256 tokens each; fills the prompt JSONs in place."""
    mmproj = VISION_MMPROJS['bf16']
    if not mmproj.is_file():
        sys.exit(f'{mmproj} is missing')
    write_vision_prompts()
    tool('generate', ['--vision-corpus', VISION_PROMPTS, '--mmproj', mmproj, '--max-tokens', '256'],
         VISION_ARGS, {}, OUT / 'vision-generate.log')


def step_vision_corpus():
    """corpus/vision.json: the assembled prompt files, the record input and the manifest entry."""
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
    ref = OUT / 'ref'
    ref.mkdir(parents=True, exist_ok=True)
    args, env = REFERENCE
    for part in parts or PARTS:
        if (ref / f'{part}.txt').exists():
            log(f'record {part}: done')
            continue
        if part == 'vision':
            corpus = CORPUS / 'vision.json'
            if not corpus.exists():
                sys.exit(f'{corpus} is missing: run the vision-corpus step first')
            tool('record', ['--vision-corpus', corpus, '--out', ref / part, '--k', K,
                            '--mmproj', VISION_MMPROJS['bf16']], VISION_ARGS, env, ref / f'{part}.log')
            continue
        ids = CORPUS / f'{part}.ids'
        tool('record', ['--corpus', ids, '--out', ref / part, '--k', K], [*args, *BATCH, '-c', context(ids)], env,
             ref / f'{part}.log')


def step_score(name, *parts):
    out = OUT / 'scores' / name
    out.mkdir(parents=True, exist_ok=True)
    if name in VISION_RUNS:
        args, env, mmproj = VISION_RUNS[name]
        if (out / 'vision.json').exists():
            log(f'score {name} vision: done')
            return
        if not VISION_MMPROJS[mmproj].is_file():
            sys.exit(f'{VISION_MMPROJS[mmproj]} is missing')
        tool('score', ['--ref', OUT / 'ref' / 'vision', '--out', out / 'vision.json',
                       '--mmproj', VISION_MMPROJS[mmproj]], [*args, *VISION_RUN_FLAGS], env, out / 'vision.log')
        return
    args, env = RUNS[name]
    for part in parts or PARTS:
        if (out / f'{part}.json').exists():
            log(f'score {name} {part}: done')
            continue
        prefix = OUT / 'ref' / part
        tool('score', ['--ref', prefix, '--out', out / f'{part}.json'],
             [*args, *BATCH, '-c', context(Path(f'{prefix}.txt'))],
             env, out / f'{part}.log')


def step_kcheck():
    """The K validation: llama.cpp's full-logit KLD of UD-Q4_K_XL against BF16 on 20 x 512 wikitext tokens, and the
    top-K bound of the same positions for several K, from one full-vocabulary record (K = n_vocab) cut at score
    time. The full-logit files are deleted at the end."""
    kc = OUT / 'kcheck'
    kc.mkdir(parents=True, exist_ok=True)
    base = kc / 'bf16-full.kld'
    wiki = CORPUS / 'wiki' / 'wikitext.txt'
    ppl = ['-c', '512', '-b', '512', '-ub', '512', '--chunks', '20', '-f', wiki]
    bf16, q4 = REFERENCE[0], Q4_ARGS
    if not (kc / 'q4-full.log').exists():
        if not base.exists():
            with open(kc / 'bf16-base.log', 'w') as f:
                run(['flock', GPU_LOCK, BIN / 'llama-perplexity', *bf16, *ppl, '--kl-divergence-base', base],
                    env=REFERENCE[1], stdout=f, stderr=subprocess.STDOUT)
        # the tokens of llama.cpp's base file; it scores positions 256..510 of each 512-token chunk
        raw = base.read_bytes()
        n_ctx, n_chunk = (int.from_bytes(raw[o:o + 4], 'little') for o in (8, 16))
        toks = [int.from_bytes(raw[20 + 4 * i:24 + 4 * i], 'little', signed=True) for i in range(n_ctx * n_chunk)]
        lines = [f'kcheck.{c} {n_ctx // 2} {n_ctx} ' + ' '.join(map(str, toks[c * n_ctx:(c + 1) * n_ctx])) + '\n'
                 for c in range(n_chunk)]
        (kc / 'kcheck.ids').write_text(''.join(lines))
        with open(kc / 'q4-full.log.tmp', 'w') as f:
            run(['flock', GPU_LOCK, BIN / 'llama-perplexity', *q4, *ppl, '--kl-divergence-base', base,
                 '--kl-divergence'], stdout=f, stderr=subprocess.STDOUT)
        (kc / 'q4-full.log.tmp').replace(kc / 'q4-full.log')
    if not (kc / 'ref-full.txt').exists():
        if not base.exists():
            sys.exit(f'{base} was deleted after a finished check: delete {kc} to redo it')
        n_vocab = int.from_bytes(base.read_bytes()[12:16], 'little')
        tool('record', ['--corpus', kc / 'kcheck.ids', '--out', kc / 'ref-full', '--k', n_vocab],
             [*bf16, '-c', '512', '-b', '512', '-ub', '512'], REFERENCE[1], kc / 'ref-full.log')
    n_vocab = int(next(l.split()[1] for l in (kc / 'ref-full.txt').read_text().splitlines() if l.startswith('n_vocab')))
    for k in (*KCHECK, n_vocab):
        if not (kc / f'q4-k{k}.json').exists():
            tool('score', ['--ref', kc / 'ref-full', '--out', kc / f'q4-k{k}.json', '--k', k],
                 [*q4, '-c', '512', '-b', '512', '-ub', '512'], {}, kc / f'q4-k{k}.log')

    full = {}
    text = (kc / 'q4-full.log').read_text()
    for key, label in (('mean', 'Mean    KLD:'), ('p99', '99.0%   KLD:'), ('median', 'Median  KLD:'),
                       ('max', 'Maximum KLD:'), ('p999', '99.9%   KLD:')):
        full[key] = float(text.split(label, 1)[1].split()[0])
    full['same_top'] = float(text.split('Same top p:', 1)[1].split()[0]) / 100
    exact = json.loads((kc / f'q4-k{n_vocab}.json').read_text())['all']
    rel = lambda x, ref: f'{100 * (x / ref - 1):+.2f}%'
    rows = ['| K | mean KLD | vs exact | vs llama.cpp | median | p99 | vs exact | vs llama.cpp | p99.9 | max | same top |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
            f'| llama.cpp full logits | {full["mean"]:.6f} | {rel(full["mean"], exact["kld_mean"])} | | '
            f'{full["median"]:.6f} | {full["p99"]:.6f} | {rel(full["p99"], exact["kld_p99"])} | | {full["p999"]:.6f} | '
            f'{full["max"]:.4f} | {100 * full["same_top"]:.3f}% |']
    for k in (*KCHECK, n_vocab):
        a = json.loads((kc / f'q4-k{k}.json').read_text())['all']
        rows.append(f'| {"exact (all " + str(k) + ")" if k == n_vocab else k} | {a["kld_mean"]:.6f} | '
                    f'{rel(a["kld_mean"], exact["kld_mean"])} | {rel(a["kld_mean"], full["mean"])} | '
                    f'{a["kld_median"]:.6f} | {a["kld_p99"]:.6f} | {rel(a["kld_p99"], exact["kld_p99"])} | '
                    f'{rel(a["kld_p99"], full["p99"])} | {a["kld_p999"]:.6f} | {a["kld_max"]:.4f} | '
                    f'{100 * a["same_top"]:.3f}% |')
    (kc / 'kcheck.md').write_text('\n'.join(rows) + '\n')
    print('\n'.join(rows))
    # the header ref-full.txt stays: it is what tells a rerun that the record was done
    for f in (base, kc / 'ref-full.bin'):
        if f.exists():
            log(f'deleting {f} ({f.stat().st_size} B)')
            f.unlink()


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
        depth, chat = None, None
        for part in PARTS:
            f = OUT / 'scores' / name / f'{part}.json'
            if not f.exists():
                continue
            j = json.loads(f.read_text())
            print(f'| {part} ' + fmt_stats(j['all']))
            depth = j.get('depth', depth)
            chat = j if 'generated' in j else chat
        if chat:
            print(f'| chat prompts ' + fmt_stats(chat['prompt']))
            print(f'| chat generated ' + fmt_stats(chat['generated']))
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


def step_manifest():
    files = sorted(p for d in (CORPUS, OUT / 'ref') for p in d.rglob('*')
                   if p.is_file() and p.suffix not in ('.log', '.tmp'))
    lines = [f'{sha256(p)}  {p.relative_to(DATA)}' for p in files]
    (HERE / 'manifest.sha256').write_text('\n'.join(lines) + '\n')
    log(f'manifest: {len(lines)} entries')


# ------------------------------------------------------------------------------------------------------------ main

STEPS = ['build', 'corpus', 'generate', 'vision-generate', 'vision-corpus', 'kcheck', 'record', 'score', 'table',
         'manifest']


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in STEPS:
        sys.exit(__doc__)
    globals()[f'step_{sys.argv[1].replace("-", "_")}'](*sys.argv[2:])


if __name__ == '__main__':
    main()
