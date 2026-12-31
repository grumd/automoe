#!/usr/bin/env python3
"""KLD reference and quality gates (daily part + `long-v4`, plus Qwen4 `vision`). See README.md.

Usage: python3 -I tools/kld/kld.py [--model qwen4|gemma4|nemochonk|hy_v4_flash] <step> [args]

Steps:
  build              configure and build the `kld` program against the llama.cpp build
  corpus [part ...]  check that corpus/<part>.ids exist
  vision-generate    writes the vision prompt files from vision_prompts.json, then BF16 answers them (greedy)
  vision-corpus      assembles corpus/vision.json from the answered vision prompt files
  record [part ...]  record the unfused reference into ref/<part>.{txt,bin} (both GPUs, under the lock)
  score RUN [part ...]
                     record a llama.cpp candidate's top-K extraction and compare it offline into scores/RUN/<part>.json
  automoe [part ...] [options]
                     record automoe's top-K extraction and compare it offline into scores/automoe/<part>.json (default:
                     the daily part; overwrites existing scores unless --resume is passed)
  fast [options]     daily tier (the daily part): corpus, reference, llama.cpp baseline, automoe, and automatic gate
  release [options]  release gate (daily part + `long-v4`): corpus, reference, llama.cpp baseline, automoe, and gate
                     against baselines/<family>.json (pooled over the parts, except `long-v4` for hy_v4_flash)
  gate [SCORES_DIR] [--parts p1,p2] [--record] [--update-baseline] [--baseline FILE]
                     check a score directory against tools/kld/baselines/<family>.json (exit 0 pass, 1 fail, 2 error)
  compare --gguf PATH [--ple PATH] [--no-ple] [--parts p1,p2|release] [--gpus LIST] [--kv-cache-type f16|q8_0] [--run NAME]
                     score llama.cpp and automoe on the same GGUF and print the per-part + pooled ratio table
  table RUN ...      print the Markdown tables of finished score runs

Options for `automoe`, `fast`, and `release`: --gpus LIST, --kv-cache-type f16|q8_0, --bin PATH, --out-dir DIR,
--resume, --cache-mib N (plus --record for `fast`/`release` and --update-baseline for `release`).

The daily part is `chat-hy4-1-flash-128k` for hy_v4_flash and `fast-v4` for the other families (docs/kld-corpus/,
K=2048). Each candidate run records a compact top-K extraction `<scores>/<run>/<part>.extract.{txt,bin}` and
`kld compare` scores it offline against `ref/<part>.{txt,bin}`.

Environment: AUTOMOE_TEST_DATA (default <repo>/.temp-data), AUTOMOE_TEST_LLAMA_CPP (a llama.cpp checkout at the
pinned commit, built in build/), AUTOMOE_TEST_MODEL_DIR, AUTOMOE_TEST_GEMMA4_DIR, AUTOMOE_TEST_NEMOCHONK_DIR or
AUTOMOE_TEST_HY_V4_FLASH_DIR; for Qwen4 vision also AUTOMOE_TEST_VISION_IMAGES and AUTOMOE_TEST_VISION_Q8_MMPROJ.
"""
import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / 'tools' / 'kld'
BASELINES = HERE / 'baselines'
sys.path.insert(0, str(REPO / 'tools'))
from dev_env import MODEL_NAMES, data_root, llama_cpp, model_dir, model_entry, vision_images  # noqa: E402
from server_harness import GPU_LOCK  # noqa: E402

TOOL = REPO / 'build' / 'kld' / 'kld'
DEFAULT_AUTOMOE_BIN = REPO / 'build' / 'release' / 'bin' / 'automoe_kld'

FAST = 'fast-v4'
LONG = 'long-v4'
CHAT = 'chat-hy4-1-flash-128k'  # Hy4.1-flash's own replies, only the reply tokens are scored
TOPK_K = 2048
VISION_K = 2048
UNFUSED = {'GGML_CUDA_DISABLE_FUSION': '1'}
METRICS = ('kld_mean', 'kld_p99', 'same_top', 'ppl')
VISION_QUESTIONS = HERE / 'vision_prompts.json'


@dataclass
class FamilyConfig:
    name: str
    out: Path
    ref: Path
    corpus: Path
    automoe_dir: Path
    baseline_run: str
    automoe_chunk: int
    batch: list
    llama_flags: list
    fast: str = FAST
    unpooled: tuple = ()  # parts gated on their own against llama.cpp, left out of the pooled KLD
    reference: tuple = ()
    part_references: dict = field(default_factory=dict)  # part -> (args, env), instead of `reference`
    runs: dict = field(default_factory=dict)
    automoe_model: Path = None
    automoe_ple: Path = None
    automoe_mmproj: Path = None
    has_vision: bool = False
    vision_prompts: Path = None
    vision_run_flags: list = field(default_factory=list)
    vision_args: list = field(default_factory=list)
    vision_mmprojs: dict = field(default_factory=dict)
    vision_runs: dict = field(default_factory=dict)

    @property
    def release_parts(self):
        return (self.fast, LONG)

    @property
    def text_parts(self):
        """Parts that can be named explicitly; fast-v4 stays available in every family."""
        return tuple(dict.fromkeys((self.fast, FAST, LONG)))


CFG: FamilyConfig = None


def configure(name, need_env=True):
    """Builds the active FamilyConfig for model family `name`."""
    global CFG
    entry = model_entry(name)
    out = data_root() / 'kld' / entry['kld']
    is_nemo = name == 'nemochonk'
    if is_nemo or name == 'hy_v4_flash':
        llama_flags = ['-ngl', '99', '--moe-cache-fit', '-lm', 'dio', '-fa', 'on', '-t', '8', '-tb', '8']
    else:
        llama_flags = ['-fa', 'on', '-t', '8']

    cfg = FamilyConfig(
        name=name,
        out=out,
        ref=out / 'ref',
        corpus=out / 'corpus',
        automoe_dir=out / 'scores' / 'automoe',
        baseline_run='native-fused' if is_nemo else 'q4-fused',
        automoe_chunk=512 if is_nemo else 4096,
        batch=['-b', '2048', '-ub', '2048'] if is_nemo else ['-b', '4096', '-ub', '4096'],
        llama_flags=llama_flags,
        fast=CHAT if name == 'hy_v4_flash' else FAST,
        # BF16 Hy4.1-flash has PPL 44 on long-v4, so its KLD there is large and would hide the chat part when pooled
        unpooled=(LONG,) if name == 'hy_v4_flash' else (),
    )
    if not need_env:
        CFG = cfg
        return cfg

    root = model_dir(name)
    if name == 'qwen4':
        bf16_args = ['-m', root / entry['bf16'], *llama_flags]
        q4_args = ['-m', root / entry['q4'], '--ple', root / entry['engram'], *llama_flags]
        cfg.reference = (bf16_args, UNFUSED)
        cfg.runs = {
            'bf16-unfused': cfg.reference,
            'bf16-fused': (bf16_args, {}),
            'q4-fused': (q4_args, {}),
            'q4-unfused': (q4_args, UNFUSED),
        }
        cfg.has_vision = True
        cfg.vision_prompts = out / 'vision-prompts'
        cfg.vision_run_flags = ['-c', '8192', '-b', '4096', '-ub', '1024', '-fit', 'on', '-fitt', '3000']
        cfg.vision_args = [*bf16_args, *cfg.vision_run_flags]
        cfg.vision_mmprojs = {
            'bf16': root / 'mmproj-BF16.gguf',
            'f16': root / 'mmproj-F16.gguf',
            'q8_0': Path(os.environ.get('AUTOMOE_TEST_VISION_Q8_MMPROJ', '/nonexistent')),
        }
        cfg.vision_runs = {
            'bf16-vision-bf16': (*cfg.reference, 'bf16'),
            'q4-vision-bf16': (q4_args, {}, 'bf16'),
            'q4-vision-f16': (q4_args, {}, 'f16'),
            'q4-vision-q8_0': (q4_args, {}, 'q8_0'),
        }
        cfg.automoe_model = root / entry['q4']
        cfg.automoe_ple = root / entry['engram']
        cfg.automoe_mmproj = cfg.vision_mmprojs['bf16']
    elif name == 'gemma4':
        bf16_args = ['-m', root / entry['bf16'], *llama_flags, '-fit', 'on']
        q4_args = ['-m', root / entry['q4'], *llama_flags]
        cfg.reference = (bf16_args, UNFUSED)
        cfg.runs = {
            'bf16-unfused': cfg.reference,
            'bf16-fused': (bf16_args, {}),
            'q4-fused': (q4_args, {}),
            'q4-unfused': (q4_args, UNFUSED),
        }
        cfg.automoe_model = root / entry['q4']
    elif name == 'nemochonk':
        native_args = ['-m', root / entry['native'], *llama_flags]
        cfg.reference = (native_args, UNFUSED)
        cfg.runs = {
            'native-unfused': cfg.reference,
            'native-fused': (native_args, {}),
        }
        cfg.automoe_model = root / entry['native']
    elif name == 'hy_v4_flash':
        bf16_args = ['-m', root / entry['ref'], *llama_flags]
        q4_args = ['-m', root / entry['q4'], *llama_flags]
        ref_env = {'LLAMA_MOE_CACHE_DIRECT_IO': '1'}
        cfg.reference = (bf16_args, {**UNFUSED, **ref_env})
        # F32 activations and KV; needs the llama.cpp patch described in docs/kld-corpus/chat-hy4-1-flash-128k.md
        cfg.part_references[CHAT] = (
            ['-m', root / entry['ref'], '-ngl', '99', '-cmoe', '--moe-cache-mib', '4096', '-lm', 'mmap', '-fit', 'off',
             '-t', '8', '-fa', 'off', '-ctk', 'f32', '-ctv', 'f32', '-b', '4096', '-ub', '2048'],
            {**UNFUSED, 'GGML_CUDA_CUBLAS_COMPUTE_TYPE': 'f32'})
        cfg.runs = {
            'bf16-unfused': cfg.reference,
            'bf16-fused': (bf16_args, ref_env),
            'q4-fused': (q4_args, {}),
            'q4-unfused': (q4_args, UNFUSED),
        }
        cfg.automoe_model = root / entry['q4']
    CFG = cfg
    return cfg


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
    run(['cmake', '-S', HERE, '-B', TOOL.parent, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
         f'-DLLAMA_CPP_DIR={llama_cpp()}'])
    run(['cmake', '--build', TOOL.parent])


# ---------------------------------------------------------------------------------------------------------- corpus

def step_corpus(*parts):
    """Checks that the tokenized corpus of each part exists in the family's durable storage."""
    for part in parts or CFG.release_parts:
        if part not in CFG.text_parts:
            sys.exit(f'unknown part {part}; parts: {" ".join(CFG.text_parts)}')
        ids = CFG.corpus / f'{part}.ids'
        if ids.exists():
            log(f'corpus {part}: done')
        else:
            sys.exit(f'{ids} is missing: see docs/kld-corpus/{part}.md (builders: kld-references/_corpora/{part}/)')


# ------------------------------------------------------------------------------------------------- record, score

def context(ids_or_header):
    """-c for a corpus part: its longest sequence, at least 4096."""
    n = 4096
    for line in ids_or_header.read_text().splitlines():
        if ids_or_header.suffix == '.ids':
            n = max(n, len(line.split()) - 3)
        else:
            f = line.split(' ', 4)
            if f[0] == 'seq':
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

def require_vision(step):
    if not CFG.has_vision:
        hint = ('; use tools/fixtures/nemochonk_vision_fixtures.py and nemochonk_vision_parity for vision'
                if CFG.name == 'nemochonk' else ': only qwen4 has a vision KLD part')
        sys.exit(f'{step} is not supported for {CFG.name}{hint}')


def vision_reference_mmproj():
    return CFG.vision_mmprojs.get('bf16') or next(iter(CFG.vision_mmprojs.values()))


def write_vision_prompts():
    """Writes vision-prompts/vision-<image>-<kind>.json for each missing question in vision_prompts.json."""
    sys.path.insert(0, str(REPO / 'tools' / 'fixtures'))
    from vision_fixtures import IMAGES  # noqa: E402
    images = {stem: (vision_images() / file, digest) for stem, file, _tokens, _url, digest in IMAGES}
    CFG.vision_prompts.mkdir(parents=True, exist_ok=True)
    for q in json.loads(VISION_QUESTIONS.read_text(encoding='utf-8')):
        path = CFG.vision_prompts / f'vision-{q["image"]}-{q["kind"]}.json'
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
    """Generates BF16 greedy answers (at most 256 tokens each) into the vision prompt JSONs in place."""
    require_vision('vision-generate')
    mmproj = vision_reference_mmproj()
    if not mmproj.is_file():
        sys.exit(f'{mmproj} is missing')
    write_vision_prompts()
    tool('generate', ['--vision-corpus', CFG.vision_prompts, '--mmproj', mmproj, '--max-tokens', '256'],
         CFG.vision_args, {}, CFG.out / 'vision-generate.log')


def step_vision_corpus():
    """Assembles corpus/vision.json from the answered vision prompt files."""
    require_vision('vision-corpus')
    files = sorted(CFG.vision_prompts.glob('vision-*.json'))
    entries = [json.loads(f.read_text(encoding='utf-8')) for f in files]
    missing = [e.get('label', f.name) for e, f in zip(entries, files) if not e.get('answer_ids')]
    if missing:
        sys.exit(f'no answer for {missing}: run vision-generate first')
    CFG.corpus.mkdir(parents=True, exist_ok=True)
    write_atomic(CFG.corpus / 'vision.json', (json.dumps(entries, ensure_ascii=False, indent=1) + '\n').encode())
    n = sum(len(e['prompt_ids']) + len(e['answer_ids']) for e in entries)
    log(f'corpus vision: {len(entries)} prompts, {n} tokens')


def step_record(*parts):
    CFG.ref.mkdir(parents=True, exist_ok=True)
    for part in parts or CFG.release_parts:
        own = CFG.part_references.get(part)
        args, env = own or CFG.reference
        if part == 'vision' and not CFG.has_vision:
            require_vision('record vision')
        if part not in (*CFG.text_parts, 'vision'):
            sys.exit(f'unknown part {part}; parts: {" ".join(CFG.text_parts)}{" vision" if CFG.has_vision else ""}')
        if (CFG.ref / f'{part}.txt').exists():
            log(f'record {part}: done')
            continue
        if part == 'vision':
            corpus = CFG.corpus / 'vision.json'
            if not corpus.exists():
                sys.exit(f'{corpus} is missing: run the vision-corpus step first')
            tool('record', ['--vision-corpus', corpus, '--out', CFG.ref / part, '--k', VISION_K,
                            '--mmproj', vision_reference_mmproj()], CFG.vision_args, env, CFG.ref / f'{part}.log')
            continue
        ids = CFG.corpus / f'{part}.ids'
        if not ids.exists():
            sys.exit(f'{ids} is missing: run the corpus step first')
        tool('record', ['--corpus', ids, '--out', CFG.ref / part, '--k', TOPK_K],
             [*args, *([] if own else CFG.batch), '-c', context(ids)], env, CFG.ref / f'{part}.log')


def step_score(name, *parts):
    if name not in CFG.runs and name not in CFG.vision_runs:
        runs = [*CFG.runs, *CFG.vision_runs]
        sys.exit(f'unknown run {name} for {CFG.name}; runs: {" ".join(runs)}')
    out = CFG.out / 'scores' / name
    out.mkdir(parents=True, exist_ok=True)
    if name in CFG.vision_runs:
        args, env, mmproj = CFG.vision_runs[name]
        if (out / 'vision.json').exists():
            log(f'score {name} vision: done')
            return
        if not CFG.vision_mmprojs[mmproj].is_file():
            sys.exit(f'{CFG.vision_mmprojs[mmproj]} is missing')
        tool('score', ['--ref', CFG.ref / 'vision', '--out', out / 'vision.json',
                       '--mmproj', CFG.vision_mmprojs[mmproj]], [*args, *CFG.vision_run_flags], env,
             out / 'vision.log')
        return
    args, env = CFG.runs[name]
    for part in parts or CFG.release_parts:
        if part not in CFG.text_parts:
            sys.exit(f'unknown part {part}; parts: {" ".join(CFG.text_parts)}')
        if (out / f'{part}.json').exists():
            log(f'score {name} {part}: done')
            continue
        prefix = CFG.ref / part
        if not Path(f'{prefix}.txt').exists():
            sys.exit(f'{prefix}.txt is missing: run the record step first')
        ext = out / f'{part}.extract'
        ids = CFG.corpus / f'{part}.ids'
        if not Path(f'{ext}.txt').exists():
            if not ids.exists():
                sys.exit(f'{ids} is missing: run the corpus step first')
            tool('record', ['--corpus', ids, '--out', ext, '--k', TOPK_K],
                 [*args, *CFG.batch, '-c', context(ids)], env, out / f'{part}.extract.log')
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
    """Records and scores requested parts with automoe_kld."""
    automoe_bin = Path(automoe_bin)
    if not automoe_bin.is_file():
        sys.exit(f'{automoe_bin} is missing: build the automoe_kld target first')
    out_dir = Path(out_dir) if out_dir is not None else CFG.automoe_dir
    model_path = Path(model_path) if model_path is not None else CFG.automoe_model
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_mib or os.environ.get('AUTOMOE_KLD_CACHE_MIB')

    seen = []
    for part in parts:
        if part not in (*CFG.text_parts, 'vision'):
            sys.exit(f'unknown part {part}; parts: {" ".join(CFG.text_parts)} vision')
        if part not in seen:
            seen.append(part)
    for part in seen:
        if part == 'vision':
            require_vision('automoe vision')
            if CFG.automoe_mmproj is None or not Path(CFG.automoe_mmproj).is_file():
                sys.exit(f'vision requires an mmproj for {CFG.name}')
        prefix = CFG.ref / part
        if not Path(f'{prefix}.txt').exists():
            sys.exit(f'{prefix}.txt is missing: run the record step first')

    todo = []
    for part in seen:
        if resume and (out_dir / f'{part}.json').exists():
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

    for part in [p for p in todo if p != 'vision']:
        ext = out_dir / f'{part}.extract'
        if not (resume and Path(f'{ext}.txt').exists()):
            ids = CFG.corpus / f'{part}.ids'
            if not ids.exists():
                sys.exit(f'{ids} is missing: run the corpus step first')
            cmd = [automoe_bin, '--model', model_path, '--corpus', ids, '--out', ext, '--k', TOPK_K,
                   '--chunk', CFG.automoe_chunk, *extra]
            log(' '.join(str(c) for c in cmd))
            started = time.time()
            with open(out_dir / f'{part}.extract.log', 'w') as logf:
                run(['flock', GPU_LOCK, *cmd], stdout=logf, stderr=subprocess.STDOUT)
            log(f'automoe extract {part}: {time.time() - started:.0f} s')
            (out_dir / f'{part}.json').unlink(missing_ok=True)
        compare_records(CFG.ref / part, ext, out_dir / f'{part}.json', out_dir / f'{part}.compare.log')

    if 'vision' in todo:
        cmd = [automoe_bin, '--model', model_path, '--ref', CFG.ref / 'vision',
               '--out', out_dir / 'vision.json', '--chunk', CFG.automoe_chunk, '--mmproj', CFG.automoe_mmproj, *extra]
        log(' '.join(str(c) for c in cmd))
        started = time.time()
        with open(out_dir / 'vision.log', 'w') as logf:
            run(['flock', GPU_LOCK, *cmd], stdout=logf, stderr=subprocess.STDOUT)
        log(f'automoe vision: {time.time() - started:.0f} s')


def step_automoe(*raw_args):
    """Scores automoe_kld against the recorded reference using the family's candidate model."""
    ap = argparse.ArgumentParser(prog='kld.py automoe', description=step_automoe.__doc__)
    ap.add_argument('parts', nargs='*', default=[CFG.fast], help=f'parts to score (default: {CFG.fast})')
    _add_automoe_args(ap)
    args = ap.parse_args(raw_args)
    _run_automoe_parts(args.parts, ple_path=CFG.automoe_ple, out_dir=args.out_dir, automoe_bin=args.automoe_bin,
                       gpus=args.gpus, kv_cache_type=args.kv_cache_type, resume=args.resume, cache_mib=args.cache_mib)


def _run_tier(parts, args, *, update_baseline=False):
    step_corpus(*parts)
    step_record(*parts)
    step_score(CFG.baseline_run, *parts)
    out_dir = args.out_dir if args.out_dir is not None else CFG.automoe_dir
    _run_automoe_parts(list(parts), ple_path=CFG.automoe_ple, out_dir=out_dir, automoe_bin=args.automoe_bin,
                       gpus=args.gpus, kv_cache_type=args.kv_cache_type, resume=args.resume, cache_mib=args.cache_mib)
    parts_csv = ','.join(parts)
    if update_baseline:
        step_gate(str(out_dir), '--parts', parts_csv, '--update-baseline')
        return
    baseline_path = BASELINES / f'{CFG.name}.json'
    if baseline_path.is_file():
        baseline = _load_baseline(baseline_path, CFG.name)
        if all(p in baseline.get('parts', {}) for p in parts):
            gate_args = [str(out_dir), '--parts', parts_csv]
            if args.record:
                gate_args.append('--record')
            step_gate(*gate_args)


def step_fast(*raw_args):
    """Runs the daily tier (the family's daily part): corpus, reference, llama.cpp baseline, automoe, and gate."""
    ap = argparse.ArgumentParser(prog='kld.py fast', description=step_fast.__doc__)
    _add_automoe_args(ap)
    ap.add_argument('--record', action='store_true', help='print the gate markdown table')
    _run_tier((CFG.fast,), ap.parse_args(raw_args))


def step_release(*raw_args):
    """Runs the release gate (daily part + `long-v4`): corpus, reference, llama.cpp baseline, automoe, and gate."""
    ap = argparse.ArgumentParser(prog='kld.py release', description=step_release.__doc__)
    _add_automoe_args(ap)
    ap.add_argument('--record', action='store_true', help='print the gate markdown table')
    ap.add_argument('--update-baseline', action='store_true',
                    help='record/update both parts in tools/kld/baselines/<family>.json')
    args = ap.parse_args(raw_args)
    _run_tier(CFG.release_parts, args, update_baseline=args.update_baseline)


# ---------------------------------------------------------------------------------------------------------- gate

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


def _mean_passes(actual, ref, gate):
    return actual <= max(ref * gate, ref + 0.0005)


def _check_part_metrics(actual, ref, gate, prefix, is_ratchet):
    failures = []
    if not _mean_passes(actual['kld_mean'], float(ref['kld_mean']), gate):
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
    return failures


def step_gate(*raw_args):
    """Checks a score directory against tools/kld/baselines/<family>.json."""
    ap = argparse.ArgumentParser(prog='kld.py gate', description=step_gate.__doc__)
    ap.add_argument('scores', nargs='?', type=Path, default=None,
                    help='directory of automoe_kld part JSONs (default: <OUT>/scores/automoe)')
    ap.add_argument('--parts', default='', help='comma-separated subset (default: the release parts and vision if present)')
    ap.add_argument('--baseline', type=Path, default=None,
                    help='baseline JSON (default: tools/kld/baselines/<family>.json)')
    ap.add_argument('--record', action='store_true', help='print the markdown table')
    ap.add_argument('--update-baseline', action='store_true',
                    help='update automoe (and llama if scored) metrics in the baseline JSON for gated parts')
    args = ap.parse_args(raw_args)

    scores_dir = args.scores if args.scores is not None else CFG.automoe_dir
    if not scores_dir.is_dir():
        print(f'kld gate: {scores_dir} is not a directory', file=sys.stderr)
        sys.exit(2)
    wanted = [p.strip() for p in args.parts.split(',') if p.strip()] or [*CFG.release_parts, 'vision']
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
        if part in wanted:
            rows.append((part, data))
    if not rows:
        print(f'kld gate: no part JSONs in {scores_dir} (wanted {wanted})', file=sys.stderr)
        sys.exit(2)

    baseline_path = args.baseline if args.baseline is not None else BASELINES / f'{CFG.name}.json'
    baseline = _load_baseline(baseline_path, CFG.name)
    gate = float(baseline.get('gate', 1.02))
    base_parts = baseline.get('parts', {})

    text_rows = [(p, d) for p, d in rows if p != 'vision']
    vision_rows = [(p, d) for p, d in rows if p == 'vision']

    if args.update_baseline:
        parts_obj = baseline.setdefault('parts', {})
        for part, data in text_rows:
            entry = parts_obj.setdefault(part, {})
            entry['n'] = int(data['all']['n'])
            entry['automoe'] = _extract_metrics(data['all'])
            llama_file = CFG.out / 'scores' / CFG.baseline_run / f'{part}.json'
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

    if text_rows:
        unknown = [p for p, _ in text_rows if p not in base_parts]
        if unknown:
            print(f'kld gate: no {CFG.name} baseline entry for {unknown}', file=sys.stderr)
            sys.exit(2)
        if args.record:
            print('| part | positions | automoe mean | llama mean | ratio | p99 | same top | PPL | gate |')
            print('|---|---:|---:|---:|---:|---:|---:|---:|---|')

        for part, data in text_rows:
            base = base_parts[part]
            a = _extract_metrics(data['all'])
            n = int(data['all']['n'])
            if 'n' in base and int(base['n']) != n:
                print(f'kld gate: {part}: {n} positions, the baseline has {base["n"]}', file=sys.stderr)
                sys.exit(2)
            part_failures = []
            notes = []
            # Pooled over parts is the main llama.cpp gate; individual parts ratchet against automoe's baseline
            # when present, and only gate directly against llama.cpp if no automoe baseline exists yet. Unpooled parts
            # also gate their own mean against llama.cpp.
            if 'llama' in base:
                f = _check_part_metrics(a, base['llama'], gate, 'llama', is_ratchet=False)
                if len(text_rows) == 1 and 'automoe' not in base:
                    part_failures += f
                elif part in CFG.unpooled and 'llama.mean' in f:
                    part_failures.append('llama.mean')
                ref_m = float(base['llama']['kld_mean'])
                ratio = a['kld_mean'] / ref_m if ref_m else 0.0
                notes.append(f'llama mean {ref_m:.6f} ratio {ratio:.4f}, p99 {base["llama"]["kld_p99"]:.6f}, '
                             f'same_top {base["llama"]["same_top"]:.4f}, ppl {base["llama"]["ppl"]:.4f}')
            if 'automoe' in base:
                part_failures += _check_part_metrics(a, base['automoe'], gate, 'ratchet', is_ratchet=True)
                ref_m = float(base['automoe']['kld_mean'])
                ratio = a['kld_mean'] / ref_m if ref_m else 0.0
                notes.append(f'automoe baseline mean {ref_m:.6f} ratio {ratio:.4f}')

            ok = not part_failures
            if not ok:
                failed.append(part)
            ref_obj = base.get('llama', base.get('automoe'))
            ref_mean = float(ref_obj['kld_mean']) if ref_obj else 0.0
            ratio_str = f'{a["kld_mean"] / ref_mean:.4f}' if ref_mean else '-'
            verdict = 'pass' if ok else 'FAIL'
            if args.record:
                p99 = f'{a["kld_p99"]:.6f}' if 'kld_p99' in a else ''
                same = f'{100 * a["same_top"]:.2f}%' if 'same_top' in a else ''
                ppl = f'{a["ppl"]:.4f}' if 'ppl' in a else ''
                print(f'| {part} | {n:,} | {a["kld_mean"]:.6f} | {ref_mean:.6f} | {ratio_str} | '
                      f'{p99} | {same} | {ppl} | {verdict} |')
            else:
                print(f'{part:>7}: mean {a["kld_mean"]:.6f} p99 {a.get("kld_p99", 0.0):.6f} '
                      f'same_top {100 * a.get("same_top", 0.0):.2f}% ppl {a.get("ppl", 0.0):.4f} '
                      f'({"; ".join(notes)})' + (f' FAIL {", ".join(part_failures)}' if part_failures else ''))
            if part not in CFG.unpooled:
                pooled_n += n
                pooled_sum += n * a['kld_mean']
                pooled_ref += n * ref_mean

        if pooled_n > 0:
            pooled = pooled_sum / pooled_n
            pooled_ref_mean = pooled_ref / pooled_n
            ok_pooled = _mean_passes(pooled, pooled_ref_mean, gate)
            if not ok_pooled:
                failed.append('pooled')
            pratio = f'{pooled / pooled_ref_mean:.4f}' if pooled_ref_mean else '-'
            verdict = 'pass' if ok_pooled else 'FAIL'
            if args.record:
                print(f'| **pooled** | {pooled_n:,} | {pooled:.6f} | {pooled_ref_mean:.6f} | '
                      f'{pratio} | | | | {verdict} |')
            else:
                print(f' pooled: {pooled:.6f} / {pooled_ref_mean:.6f} = {pratio}x')

    vision_base = baseline.get('vision', {})
    for _, data in vision_rows:
        mmproj = Path(data.get('mmproj', '')).name
        if mmproj not in vision_base:
            print(f'kld gate: no {CFG.name} vision reference for mmproj {mmproj!r}', file=sys.stderr)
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

    limit = (f'at most {gate:.2f}x llama.cpp' if vision_rows and not text_rows
             else 'baseline bounds (mean/p99/same-top/PPL and automoe ratchet)')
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
    ap.add_argument('--parts', default=','.join(CFG.release_parts),
                    help='comma-separated parts or "release" (default: both parts)')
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
    ple = None if args.no_ple else (args.ple if args.ple is not None else CFG.automoe_ple)
    if ple is not None and not Path(ple).is_file():
        print(f'kld compare: PLE table not found: {ple}', file=sys.stderr)
        sys.exit(2)
    parts = list(CFG.release_parts) if args.parts == 'release' else [p.strip() for p in args.parts.split(',') if p.strip()]
    if not parts or any(p not in CFG.text_parts for p in parts):
        print(f'kld compare: invalid --parts {args.parts!r}', file=sys.stderr)
        sys.exit(2)

    run_name = args.run
    if not run_name:
        stem = re.sub(r'-00001-of-\d+$', '', gguf.stem)
        run_name = re.sub(r'[^A-Za-z0-9._-]', '-', stem) or 'compare'
    run_dir = CFG.out / 'scores' / run_name
    llama_dir = run_dir / 'llama'
    automoe_dir = run_dir / 'automoe'
    llama_dir.mkdir(parents=True, exist_ok=True)
    automoe_dir.mkdir(parents=True, exist_ok=True)

    llama_args = ['-m', gguf, *(['--ple', ple] if ple is not None else []), *CFG.llama_flags]
    for part in parts:
        out_json = llama_dir / f'{part}.json'
        if out_json.exists():
            log(f'compare llama {part}: done')
            continue
        prefix = CFG.ref / part
        if not Path(f'{prefix}.txt').exists():
            print(f'kld compare: missing reference {prefix}.txt', file=sys.stderr)
            sys.exit(2)
        ext = llama_dir / f'{part}.extract'
        if not Path(f'{ext}.txt').exists():
            ids = CFG.corpus / f'{part}.ids'
            if not ids.exists():
                print(f'kld compare: missing corpus {ids}', file=sys.stderr)
                sys.exit(2)
            tool('record', ['--corpus', ids, '--out', ext, '--k', TOPK_K],
                 [*llama_args, *CFG.batch, '-c', context(ids)], {}, llama_dir / f'{part}.extract.log')
        compare_records(prefix, ext, out_json, llama_dir / f'{part}.compare.log')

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
        rows.append({'part': part, 'positions': nl, 'llama_cpp': ml, 'automoe': ma,
                     'ratio': ma / ml, 'pass': _mean_passes(ma, ml, gate)})

    failed = [r['part'] for r in rows if r['part'] in CFG.unpooled and not r['pass']]
    pooled = None
    pool = [r for r in rows if r['part'] not in CFG.unpooled]
    if pool:
        total_n = sum(r['positions'] for r in pool)
        pooled_l = sum(r['positions'] * r['llama_cpp'] for r in pool) / total_n
        pooled_a = sum(r['positions'] * r['automoe'] for r in pool) / total_n
        pooled = {'positions': total_n, 'llama_cpp': pooled_l, 'automoe': pooled_a,
                  'ratio': pooled_a / pooled_l, 'pass': _mean_passes(pooled_a, pooled_l, gate)}
        if not pooled['pass']:
            failed.append('pooled')

    print('\n| part | positions | llama.cpp | automoe | ratio | pass |')
    print('|---|---:|---:|---:|---:|---|')
    for r in rows:
        verdict = 'pass' if r['pass'] else '**FAIL**' if r['part'] in failed else 'warn'
        print(f'| {r["part"]} | {r["positions"]:,} | {r["llama_cpp"]:.6f} | {r["automoe"]:.6f} | '
              f'{r["ratio"]:.4f} | {verdict} |')
    if pooled:
        print(f'| **pooled** | {pooled["positions"]:,} | {pooled["llama_cpp"]:.6f} | {pooled["automoe"]:.6f} | '
              f'{pooled["ratio"]:.4f} | {"pass" if pooled["pass"] else "**FAIL**"} |')

    summary_path = run_dir / 'compare.json'
    summary = {
        'run': run_name,
        'model': CFG.name,
        'gate': gate,
        'parts': rows,
        'pooled': pooled,
        'pass': not failed,
        'generated': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    write_atomic(summary_path, (json.dumps(summary, indent=2) + '\n').encode('utf-8'))
    print(f'\nsummary: {summary_path}')
    if failed:
        print(f'kld compare: FAIL on {", ".join(failed)} (must be at most {gate:.2f}x llama.cpp)')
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
        for part in CFG.text_parts:
            f = CFG.out / 'scores' / name / f'{part}.json'
            if not f.exists():
                continue
            j = json.loads(f.read_text())
            print(f'| {part} ' + fmt_stats(j['all']))
            depth = j.get('depth', depth)
        if depth:
            print('\n| long, depth ' + head.replace('\n', '\n|---'))
            for b, s in depth.items():
                print(f'| {b} ' + fmt_stats(s))
        vf = CFG.out / 'scores' / name / 'vision.json'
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
                sys.exit(f'--model needs a value ({", ".join(MODEL_NAMES)})')
            model, i = argv[i + 1], i + 2
        elif a.startswith('--model='):
            model, i = a.split('=', 1)[1], i + 1
        else:
            rest.append(a)
            i += 1
    if model not in MODEL_NAMES:
        sys.exit(f'unknown model {model}; models: {" ".join(MODEL_NAMES)}')
    return model, rest


def main():
    model, argv = parse_model(sys.argv[1:])
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return
    if argv[0] not in STEPS:
        sys.exit(__doc__)
    need_env = argv[0] not in ('build', 'gate', 'table') and '-h' not in argv[1:] and '--help' not in argv[1:]
    configure(model, need_env=need_env)
    globals()[f'step_{argv[0].replace("-", "_")}'](*argv[1:])


if __name__ == '__main__':
    main()
