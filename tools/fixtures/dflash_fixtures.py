#!/usr/bin/env python3
"""DFlash2 fixtures: llama.cpp oracle dumps for the Qwen4-35B-A3B DFlash2 draft.

Usage: python3 -I tools/fixtures/dflash_fixtures.py [step ...] [filter ...]

Steps, in order (default: all): build run manifest doc
  build     configure and build dflash_dump against the llama.cpp build
  run       both draft quants x three prompts through dflash_dump (GPU 0, under flock /tmp/automoe-gpu.lock);
            an argument filters the pairs, for example `run q8_0/2k`
  manifest  rewrites tools/fixtures/dflash_manifest.sha256
  doc       rewrites the generated part of docs/reference/dflash2-qwen4-35b-a3b.md
Only the manifest step touches the manifest, so `run q8_0/short` then
`cd $AUTOMOE_TEST_DATA && sha256sum -c --ignore-missing <repo>/tools/fixtures/dflash_manifest.sha256` is a
reproducibility check.

Outputs: $AUTOMOE_TEST_DATA/dflash/<quant>/<prompt>/ with tensors.bin, index.txt, tokens.txt, prompt.txt,
proposals.txt, run.txt (llama_dump format plus the proposals) and models.txt (the input hashes).

Environment: AUTOMOE_TEST_DATA (default <repo>/.temp-data), AUTOMOE_TEST_MODEL_DIR (the unsloth snapshot with
UD-Q4_K_XL, engram and MTP/), AUTOMOE_TEST_LLAMA_CPP (a llama.cpp checkout at the pinned commit, built in build/).
The draft GGUFs live in the snapshot's MTP/ directory.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / 'tools' / 'fixtures'
sys.path.insert(0, str(REPO / 'tools'))
from dev_env import data_root, llama_cpp, model_dir  # noqa: E402

DATA = data_root()
LLAMA = llama_cpp()
MODEL_DIR = model_dir()
MODEL = MODEL_DIR / 'UD-Q4_K_XL' / 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
ENGRAM = MODEL_DIR / 'engram' / 'Qwen4-35B-A3B-engram-BF16.gguf_file'
DUMPER = REPO / 'build' / 'fixtures' / 'dflash_dump'
OUT = DATA / 'dflash'
MANIFEST = HERE / 'dflash_manifest.sha256'
GPU_LOCK = '/tmp/automoe-gpu.lock'

QUANTS = [
    ('q8_0', MODEL_DIR / 'MTP' / 'dflash-Qwen4-35B-A3B-Q8_0.gguf'),
    ('q4_k_m', MODEL_DIR / 'MTP' / 'dflash-Qwen4-35B-A3B-Q4_K_M.gguf'),
]
# name: (prompt file, n_ctx, n_batch, n_ubatch)
PROMPTS = [
    ('short', HERE / 'prompts' / 'dflash_chat.txt', 4096, 4096, 4096),
    ('2k', HERE / 'prompts' / 'code.txt', 4096, 4096, 4096),
    ('8k', HERE / 'prompts' / 'dflash_8k.txt', 16384, 4096, 2048),
]

# one GPU, routed experts in RAM, the BF16 engram PLE table (the reference config)
MODEL_ARGS = ['-m', str(MODEL), '--ple', str(ENGRAM), '-ngl', '99', '-ot', 'exps=CPU', '-fa', 'on', '-fit', 'off',
              '-t', '8']
# the callback stops the graph at every dumped node, which breaks fusions across it; the host feature path keeps
# llama_get_embeddings_layer_inp() available
GPU_ENV = {'CUDA_VISIBLE_DEVICES': '0', 'GGML_CUDA_DISABLE_FUSION': '1', 'LLAMA_DFLASH_DEV': '0'}

REQUIRED = ['layer_inp-20', 'layer_inp-24', 'layer_inp-28', 'layer_inp-32', 'layer_inp-36',
            'inp_target_features', 'inp_g_embeddings', 'inp_noise_embd', 'result_norm', 'result_output',
            'dflash2_lattice']
REQUIRED += [f'Kcur_injected-{i}' for i in range(5)] + [f'Vcur_injected-{i}' for i in range(5)]
REQUIRED += [f'{name}-{i}' for i in range(5) for name in
             ('noise_norm', 'attn_conv_in', 'Qcur', 'Kcur', 'Vcur', 'attn_conv_out', 'ffn_inp', 'ffn_norm',
              'ffn_conv_in', 'ffn_out', 'ffn_conv_out', 'l_out')]
REQUIRED += ['dflash2_lattice']

_sha = {}


def log(msg):
    print(f'[dflash] {msg}', flush=True)


def run(cmd, env=None, **kw):
    log(' '.join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, env={**os.environ, **(env or {})}, **kw)


def pairs(filters):
    out = []
    for quant, draft in QUANTS:
        for prompt, path, n_ctx, n_batch, n_ubatch in PROMPTS:
            key = f'{quant}/{prompt}'
            if filters and not any(f in key for f in filters):
                continue
            out.append((key, quant, draft, prompt, path, n_ctx, n_batch, n_ubatch))
    return out


def sha256(path: Path, cache=True) -> str:
    key = str(path)
    if cache and key in _sha:
        return _sha[key]
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    digest = h.hexdigest()
    _sha[key] = digest
    return digest


def step_build(_filters):
    run(['cmake', '-S', HERE, '-B', DUMPER.parent, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
         f'-DLLAMA_CPP_DIR={LLAMA}'])
    run(['cmake', '--build', DUMPER.parent, '--target', 'dflash_dump'])


def step_run(filters):
    if not ENGRAM.is_file():
        sys.exit(f'{ENGRAM} is missing (the BF16 engram PLE table of the reference config)')
    for key, quant, draft, prompt, path, n_ctx, n_batch, n_ubatch in pairs(filters):
        if not draft.is_file():
            sys.exit(f'{draft} is missing')
        out = OUT / quant / prompt
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        t0 = time.time()
        # repo-relative dumper path, so run.txt does not depend on the checkout location
        rel = lambda p: p.relative_to(REPO) if p.is_relative_to(REPO) else p
        cmd = ['flock', GPU_LOCK, rel(DUMPER), '--out', out, '--prompt', rel(path), '--', *MODEL_ARGS,
               '-md', draft, '--spec-type', 'draft-dflash2', '--spec-draft-n-max', '7',
               '-c', str(n_ctx), '-b', str(n_batch), '-ub', str(n_ubatch)]
        run(cmd, env=GPU_ENV, cwd=REPO)

        index = [line.split()[0] for line in (out / 'index.txt').read_text().splitlines() if line and line[0] != '#']
        missing = [name for name in REQUIRED if name not in index]
        if missing:
            sys.exit(f'{key}: missing tensors {missing}')
        proposals = (out / 'proposals.txt').read_text().splitlines()
        n_pos = len([line for line in proposals if re.match(r'# position \d+ ', line)])
        if n_pos != 7:
            sys.exit(f'{key}: {n_pos} proposals, expected 7')
        if (out / 'tensors.bin').stat().st_size == 0:
            sys.exit(f'{key}: empty tensors.bin')

        # the prompt and the input file hashes, so every directory is self-contained
        shard2 = MODEL.parent / MODEL.name.replace('00001-of-00002', '00002-of-00002')
        (out / 'models.txt').write_text(
            f'target {MODEL} {sha256(MODEL)}\n'
            f'target {shard2} {sha256(shard2)}\n'
            f'ple {ENGRAM} {sha256(ENGRAM)}\n'
            f'draft {draft} {sha256(draft)}\n'
            f'prompt {path} {sha256(path)}\n')

        run_txt = dict(line.split(': ', 1) for line in (out / 'run.txt').read_text().splitlines() if ': ' in line)
        size = (out / 'tensors.bin').stat().st_size / 2**20
        log(f'{key}: {run_txt["n_tokens"]} tokens, anchor {run_txt["anchor"].split()[0]}, '
            f'proposals {run_txt["proposals"].split()}, {size:.1f} MiB, {time.time() - t0:.1f} s')


def step_manifest(_filters):
    own = 'dflash/'
    keep = [l for l in MANIFEST.read_text().splitlines()
            if not l.split('  ', 1)[1].startswith(own)] if MANIFEST.exists() else []
    files = [p for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix != '.log']
    new = [f'{sha256(p, cache=False)}  {p.relative_to(DATA)}' for p in files]
    MANIFEST.write_text('\n'.join(keep + sorted(new, key=lambda l: l.split('  ', 1)[1])) + '\n')
    log(f'manifest: {len(new)} entries for dflash/')


def step_doc(_filters):
    run([sys.executable, '-I', REPO / 'tools' / 'dflash_inventory.py',
         *[str(path) for _, path in QUANTS]])


STEPS = ['build', 'run', 'manifest', 'doc']


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in STEPS]
    filters = [a for a in args if a not in STEPS]
    if not steps:
        steps = STEPS
    for s in steps:
        {'build': step_build, 'run': step_run, 'manifest': step_manifest, 'doc': step_doc}[s](filters)


if __name__ == '__main__':
    main()
