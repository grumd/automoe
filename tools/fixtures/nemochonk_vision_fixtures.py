#!/usr/bin/env python3
"""NemoChonk vision fixtures: llama.cpp mtmd reference dumps for the NemoChonk Pixtral mmproj.

Usage: python3 -I tools/fixtures/nemochonk_vision_fixtures.py [step ...] [filter ...]

Steps, in order (default: all): fetch build run manifest
  fetch     download the three open images into AUTOMOE_TEST_VISION_IMAGES (skipped when present) and check their
            SHA-256
  build     configure and build vision_dump against the llama.cpp build
  run       every mmproj under AUTOMOE_TEST_NEMOCHONK_DIR (mmproj-*.gguf) x 3 images through vision_dump (GPU 0,
            under flock /tmp/automoe-gpu.lock); an argument filters the pairs, for example `run mmproj-BF16/kinsey`
  manifest  rewrites tools/fixtures/nemochonk_vision_manifest.sha256

Outputs: $AUTOMOE_TEST_DATA/fixtures/nemochonk-nano/vision/<mmproj>/<image>/ with tensors.bin, index.txt, tokens.txt,
positions.txt, prompt.txt, manifest.txt and run.txt (format in tools/fixtures/README.md). The NemoChonk Pixtral output
keeps the row-break embeddings in llama.cpp's image_embd; the image grid is `target_size / (patch * merge)` from the
mmproj config (vision_dump's manifest grid is 0x0 for non-M-RoPE models).

Environment: AUTOMOE_TEST_DATA (default <repo>/.temp-data), AUTOMOE_TEST_NEMOCHONK_DIR (the native GGUF directory and
its mmproj-*.gguf projectors), AUTOMOE_TEST_VISION_IMAGES, AUTOMOE_TEST_LLAMA_CPP.
"""
import hashlib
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
from dev_env import data_root, llama_cpp, model_dir, model_entry, model_path, vision_images  # noqa: E402

DATA = data_root()
LLAMA = llama_cpp()
BIN = LLAMA / 'build' / 'bin'
MODEL = model_path('nemochonk', 'native')
FIX = f'fixtures/{model_entry("nemochonk")["fixture"]}'
OUT = DATA / FIX / 'vision'
DUMPER = REPO / 'build' / 'fixtures' / 'vision_dump'
MANIFEST = HERE / 'nemochonk_vision_manifest.sha256'
GPU_LOCK = '/tmp/automoe-gpu.lock'

IMAGES = [
    ('san_juan_valley', 'san_juan_valley.jpg',
     'https://upload.wikimedia.org/wikipedia/commons/5/5a/San_Juan_Valley.jpg',
     '9f0f4043dc944bdb2a32dd6bc86894516ecbe1339b9d21c4568c2f91b199c9fe'),
    ('tornado_count_2019', 'tornado_count_2019.png',
     'https://upload.wikimedia.org/wikipedia/commons/b/b7/2019_Tornado_count.png',
     '146145ef8cb765da99d98135ffa233f14699fe9916beec1d536f78ed51b41d94'),
    ('kinsey_mess_hall', 'kinsey_mess_hall.jpg',
     'https://upload.wikimedia.org/wikipedia/commons/d/d5/'
     'Mess_hall_crew%2C_Turvey_Brothers_Logging_Company%2C_Tenino%2C_ca_1930_%28KINSEY_706%29.jpg',
     'a0284df30c7f26b85703b5f3dd26f566baf22e5d750f5f6850cc159e6a7ebf9b'),
]
USER_AGENT = 'automoe-fixtures/1.0'

MODEL_ARGS = ['-m', str(MODEL), '-ngl', '99', '-ot', 'exps=CPU', '-fa', 'on', '-fit', 'off', '-t', '8']
CTX_ARGS = ['-c', '4608', '-b', '4096', '-ub', '4096']
GPU_ENV = {'CUDA_VISIBLE_DEVICES': '0', 'GGML_CUDA_DISABLE_FUSION': '1'}
NAMES = r'^(inp_raw|patch_bias|inp_pos_emb|layer_out-[0-9]+|norm_b-27|ffn_up_b|ffn_down|image_embd|result_output)$'


def log(msg):
    print(f'[nemochonk_vision_fixtures] {msg}', flush=True)


def run(cmd, env=None, **kw):
    log(' '.join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, env={**os.environ, **(env or {})}, **kw)


def mmprojs():
    root = model_dir('nemochonk')
    found = sorted(root.glob('mmproj*.gguf'))
    if not found:
        sys.exit(f'no mmproj-*.gguf in {root}')
    return [(p.name.removesuffix('.gguf'), p) for p in found]


def pairs(filters):
    out = []
    for mmproj, mmproj_path in mmprojs():
        for image, image_file, _url, _sha in IMAGES:
            key = f'{mmproj}/{image}'
            if filters and not any(f in key for f in filters):
                continue
            out.append((key, mmproj, mmproj_path, image, vision_images() / image_file))
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def step_fetch(_filters):
    root = vision_images()
    root.mkdir(parents=True, exist_ok=True)
    for _image, image_file, url, digest in IMAGES:
        path = root / image_file
        if not path.is_file():
            log(f'downloading {url}')
            req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
            with urllib.request.urlopen(req, timeout=600) as r:
                data = r.read()
            tmp = path.with_name(path.name + '.tmp')
            tmp.write_bytes(data)
            tmp.replace(path)
        got = sha256(path)
        if got != digest:
            sys.exit(f'{path}: SHA-256 {got}, expected {digest} (delete it to download it again)')
        log(f'{image_file}: SHA-256 ok')


def step_build(_filters):
    run(['cmake', '-S', HERE, '-B', DUMPER.parent, '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
         f'-DLLAMA_CPP_DIR={LLAMA}'])
    run(['cmake', '--build', DUMPER.parent, '--target', 'vision_dump'])


def step_run(filters):
    for key, mmproj, mmproj_path, image, image_path in pairs(filters):
        if not Path(image_path).is_file():
            sys.exit(f'{image_path} is missing (run the fetch step)')
        out = OUT / mmproj / image
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        t0 = time.time()
        rel = lambda p: p.relative_to(REPO) if p.is_relative_to(REPO) else p
        cmd = ['flock', GPU_LOCK, rel(DUMPER), '--out', out, '--mmproj', mmproj_path, '--image', image_path,
               '--names', NAMES, '--', *MODEL_ARGS, *CTX_ARGS]
        run(cmd, env=GPU_ENV, cwd=REPO)
        if (out / 'tensors.bin').stat().st_size == 0:
            sys.exit(f'{key}: empty tensors.bin')
        manifest = dict(l.split(' ', 1) for l in (out / 'manifest.txt').read_text().splitlines() if ' ' in l)
        log(f'{key}: target {manifest.get("target_size")}, {manifest.get("image_tokens")} image tokens, '
            f'{(out / "tensors.bin").stat().st_size / 2**20:.1f} MiB, {time.time() - t0:.1f} s')


def step_manifest(_filters):
    own = FIX + '/vision/'
    keep = [l for l in MANIFEST.read_text().splitlines()
            if not l.split('  ', 1)[1].startswith(own)] if MANIFEST.exists() else []
    files = [p for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix != '.log']
    new = [f'{sha256(p)}  {p.relative_to(DATA)}' for p in files]
    MANIFEST.write_text('\n'.join(keep + sorted(new, key=lambda l: l.split('  ', 1)[1])) + '\n')
    log(f'manifest: {len(new)} entries under {own}')


STEPS = ['fetch', 'build', 'run', 'manifest']


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in STEPS]
    filters = [a for a in args if a not in STEPS]
    if not steps:
        steps = STEPS
    for s in steps:
        {'fetch': step_fetch, 'build': step_build, 'run': step_run, 'manifest': step_manifest}[s](filters)


if __name__ == '__main__':
    main()
