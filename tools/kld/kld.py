#!/usr/bin/env python3
"""The BF16 KLD reference: corpus, chat transcripts, top-K records, scores. See README.md.

Usage: python3 -I tools/kld/kld.py [--model qwen4|gemma4|nemochonk] <step> [args]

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
  automoe [part ...] [options]
                     score automoe_kld against the reference into scores/automoe/<part>.json (default: fast;
                     overwrites existing scores unless --resume is passed; non-vision parts run in one process)
  fast [options]     the Tier 3 stratified tier: corpus fast, reference record, llama.cpp baseline, automoe,
                     and automatic gate if `fast` exists in baselines/<family>.json
  gate [SCORES_DIR] [--parts p1,p2] [--record] [--update-baseline] [--baseline FILE]
                     check a score directory against tools/kld/baselines/<family>.json (exit 0 pass, 1 fail, 2 error)
  compare --gguf PATH [--ple PATH] [--no-ple] [--parts p1,p2] [--gpus LIST] [--kv-cache-type f16|q8_0] [--run NAME]
                     score llama.cpp and automoe on the same GGUF and print the per-part + pooled ratio table
  table RUN ...      print the Markdown tables of finished score runs
  manifest           rewrite the model's manifest from the corpus and reference files

Options for `automoe` and `fast`: --gpus LIST, --kv-cache-type f16|q8_0, --bin PATH, --out-dir DIR, --resume,
--cache-mib N (and --record for `fast`).

`fast` builds corpus/fast.ids from the same sources as the full parts: 2x2048 wiki, 2x2048 code, 2x1024 text,
8 chat prompts (<=512 tokens each, rendered with the model's template but no BF16 generation) and 4096 long
(past NemoChonk's 2048-token indexer), about 16k tokens; its reference uses K = 512 and is scored by llama.cpp's
`<baseline run>` and automoe (chunk 512 for NemoChonk). `--model` selects the model family (default qwen4). qwen4
uses $AUTOMOE_TEST_DATA/kld and all parts including vision; gemma4 uses $AUTOMOE_TEST_DATA/kld-gemma4, has the five
text parts only and rejects the vision and kcheck steps; nemochonk uses $AUTOMOE_TEST_DATA/kld-nemochonk with the
native BF16/F16 dense + packed MXFP4 GGUF (one native checkpoint file, no engram), has the five text parts only (vision
parity is covered by the vision fixtures, not this KLD runner) and rejects the vision and kcheck steps. Every step skips
what is already done (a finished part, a finished transcript), so a stopped run resumes where it left off. Delete an
output to redo it.

Environment: AUTOMOE_TEST_DATA (default <repo>/.temp-data), AUTOMOE_TEST_LLAMA_CPP (a llama.cpp checkout at the
pinned commit, built in build/), AUTOMOE_TEST_MODEL_DIR, AUTOMOE_TEST_GEMMA4_DIR or AUTOMOE_TEST_NEMOCHONK_DIR (the
model snapshot directory); for vision also AUTOMOE_TEST_VISION_IMAGES (the images, see
tools/fixtures/vision_fixtures.py fetch) and, for qwen4, AUTOMOE_TEST_VISION_Q8_MMPROJ.
"""
import argparse
import concurrent.futures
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

# Generation: the GGUF's general.sampling.* defaults (temp 1, top-k 20, top-p 0.95), every other sampler off.
SEED = 20
MAX_GEN = 4096
SAMPLING = {'temperature': 1.0, 'top_k': 20, 'top_p': 0.95, 'min_p': 0.0}

# Entries per position in the reference files, chosen by `kcheck` from KCHECK.
KCHECK = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
K = 2048
# The fast stratified tier: ~16k tokens in five parts from the same sources, chat prompts without BF16 answers,
# and K=512 (the KLD difference from K=2048 is negligible; the reference file is 4x smaller and the run fits a
# daily iteration window). Full parts stay at K=2048. See `corpus fast` / `record fast` / `score RUN fast` / `fast`.
FAST = 'fast'
FAST_K = 512
FAST_PLAN = {
    # part: [(source label, sequences, tokens per sequence), ...]
    'wiki': [('wikitext', 2, 2048)],
    'code': [('cpp', 1, 2048), ('python', 1, 2048)],
    'text': [('math-calculus', 1, 1024), ('zh-xiyouji', 1, 1024)],
    'long': [('prose', 1, 4096)],
}
FAST_CHAT_PROMPTS = 8
FAST_CHAT_KEEP = 512
BATCH = ['-b', '4096', '-ub', '4096']  # added to the model arguments
UNFUSED = {'GGML_CUDA_DISABLE_FUSION': '1'}

# Gemma 4 26B-A4B BF16 is 48 GB, more than the 40 GB of 2x RTX 3080 20 GB: -fit on with -ngl 99 places as many layers
# as fit on the GPUs and runs the rest from system RAM, uploading the CPU-resident layers per ubatch. To keep the
# routed experts in CPU RAM behind llama.cpp's GPU expert cache instead, add '-cmoe', '--moe-cache-mib', '26000' to
# GEMMA4_BF16_FLAGS / GEMMA4_GEN_FLAGS. The model paths are prepended in configure(); tune these lists here.
GEMMA4_BF16_FLAGS = ['-fa', 'on', '-t', '8', '-fit', 'on']
# UD-Q4_K_XL (16 GB) fits in VRAM; llama.cpp's default fusion.
GEMMA4_Q4_FLAGS = ['-fa', 'on', '-t', '8']
# 16 concurrent chat slots of 6144 tokens, like Qwen4.
GEMMA4_GEN_FLAGS = ['-fa', 'on', '-t', '8', '-fit', 'on', '-c', str(4 * 6144), '-np', '4']

# Vision part (qwen4 only): the 12 image prompts, the BF16 main + BF16 mmproj reference, and the same-quant runs.
# The questions are in vision_prompts.json; the prompt files built from them hold the absolute image path and the
# BF16 answer, so they live in the data root.
VISION_QUESTIONS = HERE / 'vision_prompts.json'

DATA = LLAMA = BIN = BF16 = Q4 = ENGRAM = OUT = CORPUS = CHAT = None
GEN_ARGS = BF16_ARGS = Q4_ARGS = REFERENCE = RUNS = None
HAS_VISION = False
VISION_PROMPTS = VISION_RUN_FLAGS = VISION_ARGS = VISION_MMPROJS = VISION_RUNS = None
MANIFEST = None
MODEL = 'qwen4'
AUTOMOE_MODEL = AUTOMOE_PLE = AUTOMOE_MMPROJ = None
AUTOMOE_CHUNK = 4096
AUTOMOE_DIR = None
BASELINE_RUN = None


def configure(name, need_env=True):
    """Resolves the paths and run tables of model family `name`."""
    global MODEL, DATA, LLAMA, BIN, BF16, Q4, ENGRAM, OUT, CORPUS, CHAT
    global GEN_ARGS, BF16_ARGS, Q4_ARGS, REFERENCE, RUNS, HAS_VISION
    global VISION_PROMPTS, VISION_RUN_FLAGS, VISION_ARGS, VISION_MMPROJS, VISION_RUNS, MANIFEST
    global AUTOMOE_MODEL, AUTOMOE_PLE, AUTOMOE_MMPROJ, AUTOMOE_CHUNK, AUTOMOE_DIR, BASELINE_RUN
    MODEL = name
    DATA = data_root()
    entry = model_entry(name)
    OUT = DATA / entry['kld']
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
        # BF16 on both GPUs, routed experts in RAM behind llama.cpp's GPU expert cache, 16 slots
        GEN_ARGS = ['-m', BF16, '-fa', 'on', '-t', '8', '-fit', 'off', '-ngl', '99', '-cmoe', '--moe-cache-mib',
                    '26000', '-c', str(16 * 6144), '-np', '16']
        # The reference: BF16 on both GPUs with the inline BF16 PLE table, CUDA op fusion off. Candidates:
        # UD-Q4_K_XL with the engram PLE table. llama.cpp's default placement (-fit on) was the fastest for BF16: it
        # fills both GPUs with layers and keeps the rest of the routed experts in RAM, which it uploads per ubatch.
        # For UD-Q4_K_XL it puts everything on the GPUs.
        BF16_ARGS = ['-m', BF16, '-fa', 'on', '-t', '8']
        Q4_ARGS = ['-m', Q4, '--ple', ENGRAM, '-fa', 'on', '-t', '8']
        REFERENCE = (BF16_ARGS, UNFUSED)
        RUNS = {
            'bf16-unfused': REFERENCE,  # the reference against itself: KLD 0 up to the fp32 storage of the records
            'bf16-fused': (BF16_ARGS, {}),  # the noise floor of the reference
            'q4-fused': (Q4_ARGS, {}),  # llama.cpp's default
            'q4-unfused': (Q4_ARGS, UNFUSED),
            'q4-fused-repeat': (Q4_ARGS, {}),  # run-to-run spread
        }
        HAS_VISION = True
        VISION_PROMPTS = OUT / 'vision-prompts'
        # -fitt 3000: default -fit's 1 GiB margin is smaller than the tower's graph for a 4056-row image, which then
        # fails to allocate on GPU 0; -ub 1024 keeps that graph and the text ubatch buffers small.
        VISION_RUN_FLAGS = ['-c', '8192', '-b', '4096', '-ub', '1024', '-fit', 'on', '-fitt', '3000']
        VISION_ARGS = [*BF16_ARGS, *VISION_RUN_FLAGS]
        VISION_MMPROJS = {
            'bf16': root / 'mmproj-BF16.gguf',
            'f16': root / 'mmproj-F16.gguf',
            'q8_0': Path(os.environ.get('AUTOMOE_TEST_VISION_Q8_MMPROJ', '/nonexistent')),
        }
        VISION_RUNS = {
            'bf16-vision-bf16': (*REFERENCE, 'bf16'),  # the noise floor of the reference on the same positions
            'q4-vision-bf16': (Q4_ARGS, {}, 'bf16'),
            'q4-vision-f16': (Q4_ARGS, {}, 'f16'),
            'q4-vision-q8_0': (Q4_ARGS, {}, 'q8_0'),
        }
        AUTOMOE_MODEL, AUTOMOE_PLE = Q4, ENGRAM
        AUTOMOE_MMPROJ = VISION_MMPROJS['bf16']
        AUTOMOE_CHUNK = 4096
        BASELINE_RUN = 'q4-fused'
        MANIFEST = HERE / 'manifest.sha256'
    elif name == 'gemma4':
        BF16 = root / entry['bf16']
        Q4 = root / entry['q4']
        ENGRAM = None
        GEN_ARGS = ['-m', BF16, *GEMMA4_GEN_FLAGS]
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
        MANIFEST = HERE / 'manifest_gemma4.sha256'
    elif name == 'nemochonk':
        NATIVE_FLAGS = ['-ngl', '99', '-ot', 'exps=CPU', '-fa', 'on', '-fit', 'off', '-t', '8']
        ENGRAM = None
        BF16 = root / entry['native']
        Q4 = BF16
        GEN_ARGS = ['-m', BF16, *NATIVE_FLAGS, '-c', str(4 * 6144), '-np', '4']
        # The reference is the native file itself, unfused. The candidate runs are the same native file with
        # llama.cpp's default fusions and repeats (there is no second converted quant in the family entry).
        BF16_ARGS = ['-m', BF16, *NATIVE_FLAGS]
        Q4_ARGS = BF16_ARGS
        REFERENCE = (BF16_ARGS, UNFUSED)
        RUNS = {
            'native-unfused': REFERENCE,
            'native-fused': (BF16_ARGS, {}),
            'native-fused-repeat': (BF16_ARGS, {}),
        }
        # Vision KLD is Qwen4-only: kld.cpp's vision reference builder expands the Qwen <|image_pad|> grid and M-RoPE
        # positions, while NemoChonk uses [IMG]/[IMG_BREAK]/[IMG_END] row-break cells without M-RoPE. Its tower and
        # prompt expansion are covered by nemochonk_vision_parity / nemochonk_server_e2e.
        HAS_VISION = False
        VISION_PROMPTS = VISION_RUN_FLAGS = VISION_ARGS = None
        VISION_MMPROJS = {}
        VISION_RUNS = {}
        AUTOMOE_MODEL, AUTOMOE_PLE = BF16, None
        AUTOMOE_MMPROJ = None
        AUTOMOE_CHUNK = 512
        BASELINE_RUN = 'native-fused'
        MANIFEST = HERE / 'manifest_nemochonk.sha256'
        # The native GGUF is 55 GiB with packed MXFP4 experts in CPU RAM; a 2048-token ubatch keeps the sparse-MQA
        # compute graph and the long 128k KV cache inside a 20 GB RTX 3080.
        BATCH[:] = ['-b', '2048', '-ub', '2048']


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
                prompt = post('/apply-template', body)['prompt']
                ids = post('/tokenize', {'content': prompt, 'add_special': True, 'parse_special': True})['tokens']
                ids = ids[:FAST_CHAT_KEEP]
                if len(ids) < 2:
                    sys.exit(f'fast corpus: rendered prompt {p.stem} has {len(ids)} tokens')
                seqs.append((f'fast.chat.{p.stem}', len(ids), ids))
    write_ids('fast', seqs)


def step_corpus(*parts):
    cfg = json.loads((HERE / 'sources.json').read_text(encoding='utf-8'))
    for part in parts or PARTS:
        if part not in (*PARTS, FAST):
            sys.exit(f'unknown part {part}; parts: {" ".join(PARTS)} {FAST}')
        if (CORPUS / f'{part}.ids').exists():
            log(f'corpus {part}: done')
            continue
        if part == FAST:
            corpus_fast()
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


def require_vision(step):
    if not HAS_VISION:
        if MODEL == 'gemma4':
            sys.exit(f'{step} is not supported for {MODEL}: only qwen4 has a vision KLD part')
        if MODEL == 'nemochonk':
            sys.exit(f'{step} is not supported for {MODEL}: the KLD gate covers the text parts; use '
                     'tools/fixtures/nemochonk_vision_fixtures.py and nemochonk_vision_parity for vision')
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
    ref = OUT / 'ref'
    ref.mkdir(parents=True, exist_ok=True)
    args, env = REFERENCE
    for part in parts or PARTS:
        if part == 'vision' and not HAS_VISION:
            require_vision('record vision')
        if part not in (*PARTS, FAST, 'vision'):
            sys.exit(f'unknown part {part}; parts: {" ".join(PARTS)} {FAST}{" vision" if HAS_VISION else ""}')
        if (ref / f'{part}.txt').exists():
            log(f'record {part}: done')
            continue
        if part == 'vision':
            corpus = CORPUS / 'vision.json'
            if not corpus.exists():
                sys.exit(f'{corpus} is missing: run the vision-corpus step first')
            tool('record', ['--vision-corpus', corpus, '--out', ref / part, '--k', K,
                            '--mmproj', vision_reference_mmproj()], VISION_ARGS, env, ref / f'{part}.log')
            continue
        ids = CORPUS / f'{part}.ids'
        if not ids.exists():
            sys.exit(f'{ids} is missing: run the corpus step first')
        k = FAST_K if part == FAST else K
        tool('record', ['--corpus', ids, '--out', ref / part, '--k', k], [*args, *BATCH, '-c', context(ids)], env,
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
        tool('score', ['--ref', OUT / 'ref' / 'vision', '--out', out / 'vision.json',
                       '--mmproj', VISION_MMPROJS[mmproj]], [*args, *VISION_RUN_FLAGS], env, out / 'vision.log')
        return
    args, env = RUNS[name]
    for part in parts or PARTS:
        if part not in (*PARTS, FAST):
            sys.exit(f'unknown part {part}; parts: {" ".join(PARTS)} {FAST}')
        if (out / f'{part}.json').exists():
            log(f'score {name} {part}: done')
            continue
        prefix = OUT / 'ref' / part
        if not Path(f'{prefix}.txt').exists():
            sys.exit(f'{prefix}.txt is missing: run the record step first')
        tool('score', ['--ref', prefix, '--out', out / f'{part}.json'],
             [*args, *BATCH, '-c', context(Path(f'{prefix}.txt'))],
             env, out / f'{part}.log')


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
    if ple_path is None:
        ple_path = AUTOMOE_PLE
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_mib or os.environ.get('AUTOMOE_KLD_CACHE_MIB')

    seen = []
    for part in parts:
        if part not in (*PARTS, FAST, 'vision'):
            sys.exit(f'unknown part {part}; parts: {" ".join(PARTS)} {FAST} vision')
        if part not in seen:
            seen.append(part)
    for part in seen:
        if part == 'vision':
            require_vision('automoe vision')
            if AUTOMOE_MMPROJ is None or not Path(AUTOMOE_MMPROJ).is_file():
                sys.exit(f'vision requires an mmproj for {MODEL}')
        prefix = OUT / 'ref' / part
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
    if text_todo:
        parts_csv = ','.join(text_todo)
        cmd = [automoe_bin, '--model', model_path, '--data-dir', OUT, '--out-dir', out_dir,
               '--parts', parts_csv, '--chunk', AUTOMOE_CHUNK, *extra]
        log(' '.join(str(c) for c in cmd))
        started = time.time()
        with open(out_dir / 'automoe.log', 'w') as logf:
            run(['flock', GPU_LOCK, *cmd], stdout=logf, stderr=subprocess.STDOUT)
        log(f'automoe {parts_csv}: {time.time() - started:.0f} s')

    if 'vision' in todo:
        cmd = [automoe_bin, '--model', model_path, '--ref', OUT / 'ref' / 'vision',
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
    _run_automoe_parts(args.parts, out_dir=args.out_dir, automoe_bin=args.automoe_bin, gpus=args.gpus,
                       kv_cache_type=args.kv_cache_type, resume=args.resume, cache_mib=args.cache_mib)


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
    _run_automoe_parts([FAST], out_dir=out_dir, automoe_bin=args.automoe_bin, gpus=args.gpus,
                       kv_cache_type=args.kv_cache_type, resume=args.resume, cache_mib=args.cache_mib)
    baseline_path = BASELINES / f'{MODEL}.json'
    if baseline_path.is_file():
        baseline = _load_baseline(baseline_path, MODEL)
        if FAST in baseline.get('parts', {}):
            gate_args = [str(out_dir), '--parts', FAST]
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
            if 'llama' in base:
                f, ext = _check_part_metrics(a, base['llama'], gate, floor, 'llama', is_ratchet=False)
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
    ap.add_argument('--parts', default=','.join(PARTS), help='comma-separated parts (default: wiki,code,text,chat,long)')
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
    if args.parts == 'all':
        parts = list(PARTS)
    if not parts or any(p not in (*PARTS, FAST) for p in parts):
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

    for part in parts:
        out_json = llama_dir / f'{part}.json'
        if out_json.exists():
            log(f'compare llama {part}: done')
            continue
        prefix = OUT / 'ref' / part
        if not Path(f'{prefix}.txt').exists():
            print(f'kld compare: missing reference {prefix}.txt', file=sys.stderr)
            sys.exit(2)
        tool('score', ['--ref', prefix, '--out', out_json],
             [*llama_base_flags, *BATCH, '-c', context(Path(f'{prefix}.txt'))], {}, llama_dir / f'{part}.log')

    _run_automoe_parts(parts, model_path=gguf, ple_path=ple, out_dir=automoe_dir,
                       automoe_bin=args.automoe_bin, gpus=args.gpus,
                       kv_cache_type=args.kv_cache_type, resume=args.resume, cache_mib=args.cache_mib)

    gate = 1.02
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
                     'ratio': ratio, 'pass': ratio <= gate})

    total_n = sum(r['positions'] for r in rows)
    pooled_l = sum(r['positions'] * r['llama_cpp'] for r in rows) / total_n
    pooled_a = sum(r['positions'] * r['automoe'] for r in rows) / total_n
    pooled_ratio = pooled_a / pooled_l
    pooled = {'positions': total_n, 'llama_cpp': pooled_l, 'automoe': pooled_a,
              'ratio': pooled_ratio, 'pass': pooled_ratio <= gate}
    passed = all(r['pass'] for r in rows) and pooled['pass']

    print('\n| part | positions | llama.cpp | automoe | ratio | pass |')
    print('|---|---:|---:|---:|---:|---|')
    for r in rows:
        print(f'| {r["part"]} | {r["positions"]:,} | {r["llama_cpp"]:.6f} | {r["automoe"]:.6f} | '
              f'{r["ratio"]:.4f} | {"pass" if r["pass"] else "**FAIL**"} |')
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
        print(f'kld compare: FAIL (at most {gate:.2f}x llama.cpp, pooled and per part)')
        sys.exit(1)
    print('kld compare: PASS')


def step_kcheck():
    """The K validation: llama.cpp's full-logit KLD of UD-Q4_K_XL against BF16 on 20 x 512 wikitext tokens, and the
    top-K bound of the same positions for several K, from one full-vocabulary record (K = n_vocab) cut at score
    time. The full-logit files are deleted at the end."""
    if MODEL != 'qwen4':
        sys.exit(f'kcheck is not supported for {MODEL}: it validates the qwen4 K')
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
        for part in (*PARTS, FAST):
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
    MANIFEST.write_text('\n'.join(lines) + '\n')
    log(f'manifest: {len(lines)} entries for {MODEL} in {MANIFEST.name}')


# ------------------------------------------------------------------------------------------------------------ main

STEPS = ['build', 'corpus', 'generate', 'vision-generate', 'vision-corpus', 'kcheck', 'record', 'score', 'automoe',
         'fast', 'gate', 'compare', 'table', 'manifest']


def parse_model(argv):
    """Strips an optional --model NAME / --model=NAME anywhere from argv, default qwen4."""
    model, rest, i = 'qwen4', [], 0
    while i < len(argv):
        a = argv[i]
        if a == '--model':
            if i + 1 >= len(argv):
                sys.exit('--model needs a value (qwen4, gemma4 or nemochonk)')
            model, i = argv[i + 1], i + 2
        elif a.startswith('--model='):
            model, i = a.split('=', 1)[1], i + 1
        else:
            rest.append(a)
            i += 1
    if model not in ('qwen4', 'gemma4', 'nemochonk'):
        sys.exit(f'unknown model {model}; models: qwen4 gemma4 nemochonk')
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
    globals()[f'step_{argv[0].replace("-", "_")}'](*argv[1:])


if __name__ == '__main__':
    main()
