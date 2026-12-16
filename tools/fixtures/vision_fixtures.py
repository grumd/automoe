#!/usr/bin/env python3
"""Vision fixtures: llama.cpp mtmd reference dumps for the Qwen4-35B-A3B vision projectors.

Usage: python3 -I tools/fixtures/vision_fixtures.py [step ...] [filter ...]

Steps, in order (default: all): fetch build run manifest doc
  fetch     download the three open images into AUTOMOE_TEST_VISION_IMAGES (skipped when present) and check
            their SHA-256
  build     configure and build vision_dump against the llama.cpp build
  run       all 3 mmprojs x 3 images through vision_dump (GPU 0, under flock /tmp/automoe-gpu.lock); an argument
            filters the pairs, for example `run mmproj-F16/san_juan_valley`
  manifest  rewrites tools/fixtures/vision_manifest.sha256
  doc       rewrites the generated part of docs/reference/qwen4-35b-a3b-vision.md
Only the manifest step touches the manifest, so `run <pair>` then
`cd $AUTOMOE_TEST_DATA && sha256sum -c --ignore-missing <repo>/tools/fixtures/vision_manifest.sha256` is a
reproducibility check.

Outputs: $AUTOMOE_TEST_DATA/vision/<mmproj>/<image>/ with tensors.bin, index.txt, tokens.txt, positions.txt,
prompt.txt, manifest.txt and run.txt (format in tools/fixtures/README.md).

Environment: AUTOMOE_TEST_DATA (default <repo>/.temp-data), AUTOMOE_TEST_MODEL_DIR (the unsloth snapshot with the
UD-Q4_K_XL weights, the engram and the BF16/F16 mmprojs), AUTOMOE_TEST_VISION_Q8_MMPROJ (the nokeepai Unbound Q8_0
mmproj), AUTOMOE_TEST_LLAMA_CPP (a llama.cpp checkout at the pinned commit, built in build/ with libmtmd).
The images are public domain or CC0 (sources and licences in tools/fixtures/README.md); the repository holds their
URLs and hashes, not the files: `fetch` downloads them and the other steps read them from AUTOMOE_TEST_VISION_IMAGES.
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
from dev_env import data_root, llama_cpp, model_dir, vision_images  # noqa: E402

DATA = data_root()
LLAMA = llama_cpp()
BIN = LLAMA / 'build' / 'bin'
MODEL_DIR = model_dir()
MODEL = MODEL_DIR / 'UD-Q4_K_XL' / 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
ENGRAM = MODEL_DIR / 'engram' / 'Qwen4-35B-A3B-engram-Q8_0.gguf_file'
DUMPER = REPO / 'build' / 'fixtures' / 'vision_dump'
OUT = DATA / 'vision'
MANIFEST = HERE / 'vision_manifest.sha256'
GPU_LOCK = '/tmp/automoe-gpu.lock'

# The Q8_0 projector is from the nokeepai Unbound repo; there is no default because it lives outside the reference
# snapshot. Point AUTOMOE_TEST_VISION_Q8_MMPROJ at it (see .env.example).
Q8_ENV = 'AUTOMOE_TEST_VISION_Q8_MMPROJ'

MMPROJS = [
    ('mmproj-BF16', MODEL_DIR / 'mmproj-BF16.gguf'),
    ('mmproj-F16', MODEL_DIR / 'mmproj-F16.gguf'),
    ('mmproj-Q8_0', Path(os.environ.get(Q8_ENV, '/nonexistent'))),
]

# The reference images: stem, file name under AUTOMOE_TEST_VISION_IMAGES, the image tokens it must produce, the
# Wikimedia Commons original it is downloaded from, and its SHA-256. Licences and authors: tools/fixtures/README.md.
IMAGES = [
    # 4288x2848 progressive RGB JPEG: hits the max-pixel clamp
    ('san_juan_valley', 'san_juan_valley.jpg', 4056,
     'https://upload.wikimedia.org/wikipedia/commons/5/5a/San_Juan_Valley.jpg',
     '9f0f4043dc944bdb2a32dd6bc86894516ecbe1339b9d21c4568c2f91b199c9fe'),
    # 1130x700 RGBA PNG chart with readable text
    ('tornado_count_2019', 'tornado_count_2019.png', 770,
     'https://upload.wikimedia.org/wikipedia/commons/b/b7/2019_Tornado_count.png',
     '146145ef8cb765da99d98135ffa233f14699fe9916beec1d536f78ed51b41d94'),
    # 768x619 greyscale JPEG photo
    ('kinsey_mess_hall', 'kinsey_mess_hall.jpg', 456,
     'https://upload.wikimedia.org/wikipedia/commons/d/d5/'
     'Mess_hall_crew%2C_Turvey_Brothers_Logging_Company%2C_Tenino%2C_ca_1930_%28KINSEY_706%29.jpg',
     'a0284df30c7f26b85703b5f3dd26f566baf22e5d750f5f6850cc159e6a7ebf9b'),
]
USER_AGENT = 'automoe-fixtures/1.0'

# one GPU, routed experts in RAM: the vision tower runs on the GPU, the text model only does the first step
MODEL_ARGS = ['-m', str(MODEL), '--ple', str(ENGRAM), '-ngl', '99', '-ot', 'exps=CPU', '-fa', 'on', '-fit', 'off',
              '-t', '8']
# a 4056-token image is decoded as one non-causal ubatch
CTX_ARGS = ['-c', '8192', '-b', '8192', '-ub', '8192']
# the callback stops the graph at every dumped node, which breaks the fusions across it
GPU_ENV = {'CUDA_VISIBLE_DEVICES': '0', 'GGML_CUDA_DISABLE_FUSION': '1'}


def log(msg):
    print(f'[vision] {msg}', flush=True)


def run(cmd, env=None, **kw):
    log(' '.join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, env={**os.environ, **(env or {})}, **kw)


def pairs(filters):
    out = []
    for mmproj, mmproj_path in MMPROJS:
        for image, image_file, tokens, _url, _sha in IMAGES:
            image_path = vision_images() / image_file
            key = f'{mmproj}/{image}'
            if filters and not any(f in key for f in filters):
                continue
            out.append((key, mmproj, mmproj_path, image, image_path, tokens))
    return out


def step_fetch(_filters):
    root = vision_images()
    root.mkdir(parents=True, exist_ok=True)
    for _image, image_file, _tokens, url, digest in IMAGES:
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


def require_q8():
    if not os.environ.get(Q8_ENV):
        sys.exit(f'{Q8_ENV} is not set: point it at the nokeepai Q8_0 mmproj (see .env.example)')


def step_run(filters):
    require_q8()
    for key, mmproj, mmproj_path, image, image_path, expected in pairs(filters):
        if not mmproj_path.is_file():
            sys.exit(f'{mmproj_path} is missing')
        if not Path(image_path).is_file():
            sys.exit(f'{image_path} is missing')
        out = OUT / mmproj / image
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        t0 = time.time()
        # repo-relative dumper path, so run.txt does not depend on the checkout location
        rel = lambda p: p.relative_to(REPO) if p.is_relative_to(REPO) else p
        cmd = ['flock', GPU_LOCK, rel(DUMPER), '--out', out, '--mmproj', mmproj_path, '--image', image_path, '--',
               *MODEL_ARGS, *CTX_ARGS]
        run(cmd, env=GPU_ENV, cwd=REPO)
        manifest = dict(l.split(' ', 1) for l in (out / 'manifest.txt').read_text().splitlines() if ' ' in l)
        got = int(manifest['image_tokens'])
        if got != expected:
            sys.exit(f'{key}: {got} image tokens, the plan says {expected}')
        if (out / 'tensors.bin').stat().st_size == 0:
            sys.exit(f'{key}: empty tensors.bin')
        log(f'{key}: {manifest["target_size"]} grid {manifest["grid"]} {got} tokens, '
            f'{(out / "tensors.bin").stat().st_size / 2**20:.1f} MiB, {time.time() - t0:.1f} s')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def step_manifest(_filters):
    own = 'vision/'
    keep = [l for l in MANIFEST.read_text().splitlines()
            if not l.split('  ', 1)[1].startswith(own)] if MANIFEST.exists() else []
    files = [p for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix != '.log']
    new = [f'{sha256(p)}  {p.relative_to(DATA)}' for p in files]
    MANIFEST.write_text('\n'.join(keep + sorted(new, key=lambda l: l.split('  ', 1)[1])) + '\n')
    log(f'manifest: {len(new)} entries for vision/')


def step_doc(_filters):
    require_q8()
    run([sys.executable, '-I', REPO / 'tools' / 'vision_inventory.py', *[p for _, p in MMPROJS]])


STEPS = ['fetch', 'build', 'run', 'manifest', 'doc']


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in STEPS]
    filters = [a for a in args if a not in STEPS]
    if not steps:
        steps = STEPS
    for s in steps:
        {'fetch': step_fetch, 'build': step_build, 'run': step_run, 'manifest': step_manifest,
         'doc': step_doc}[s](filters)


if __name__ == '__main__':
    main()