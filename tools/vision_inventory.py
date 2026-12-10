#!/usr/bin/env python3
"""Inventory of the Qwen4-35B-A3B vision projectors.

Usage: python3 -I tools/vision_inventory.py <mmproj-BF16.gguf> <mmproj-F16.gguf> <mmproj-Q8_0.gguf> [more...]

Writes docs/reference/qwen4-35b-a3b-vision.md with the metadata, tensors and the image plan of the vision fixtures.
Everything above HAND_MARKER is regenerated from the GGUF headers (read with llama.cpp's gguf-py, the same reader as
tools/gguf_dump.py) and from $AUTOMOE_TEST_DATA/vision/*/*/manifest.txt; everything below it is kept.

The image plan needs the fixtures of tools/fixtures/vision_fixtures.py; without them the table is left empty.
"""
import hashlib
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dev_env import data_root  # noqa: E402
from gguf_dump import escape, open_model  # noqa: E402 (also puts gguf-py on sys.path)
from gguf import GGUFValueType  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
HAND_MARKER = '<!-- Hand-written below this line. tools/vision_inventory.py regenerates everything above it. -->'
OUT = REPO / 'docs' / 'reference' / 'qwen4-35b-a3b-vision.md'

def natural_key(name: str):
    return [int(p) if p.isdigit() else p for p in re.split(r'(\d+)', name)]


def array_values(field):
    elem = GGUFValueType(int(field.parts[3][0]))
    n = int(field.parts[4][0])
    vals = []
    i = 5
    while i < len(field.parts) and len(vals) < n:
        if elem == GGUFValueType.STRING:
            length = int(field.parts[i][0])
            i += 1
            vals.append(escape(field.parts[i].tobytes()[:length]))
            i += 1
        else:
            vals.append(field.parts[i][0])
            i += 1
    return elem, vals


def fmt_value(field):
    kind = GGUFValueType(int(field.parts[2][0]))
    if kind == GGUFValueType.ARRAY:
        elem, vals = array_values(field)
        if elem == GGUFValueType.FLOAT32:
            return ', '.join('%.9g' % float(v) for v in vals)
        if elem == GGUFValueType.BOOL:
            return ''.join('1' if v else '0' for v in vals)
        if elem == GGUFValueType.STRING:
            return ', '.join(vals)
        return f'{len(vals)} values'
    v = field.parts[-1]
    if kind == GGUFValueType.STRING:
        return escape(v.tobytes())
    if kind == GGUFValueType.FLOAT32:
        return '%.9g' % float(v[0])
    if kind == GGUFValueType.FLOAT64:
        return '%.17g' % float(v[0])
    if kind == GGUFValueType.BOOL:
        return 'true' if v[0] else 'false'
    return str(int(v[0]))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def table(header, rows) -> list[str]:
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join('---' for _ in header) + '|']
    out += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return out + ['']


def load(path: Path):
    files, readers, arch, tensors = open_model([str(path)])
    return readers[0], arch, tensors


def section_files(paths) -> list[str]:
    rows = []
    for p in paths:
        reader, _, tensors = load(p)
        used = sum(int(t.n_bytes) for _, t in tensors.values())
        rows.append([f'`{p.name}`', f'{len(tensors)}', f'{p.stat().st_size / 2**30:.2f} GiB',
                     f'{used / 2**30:.2f} GiB', f'`{file_sha256(p)}`'])
    return ['## Files', '',
            'SHA-256 is over the whole file; "tensors" counts the 334 entries.', ''] + \
           table(['file', 'tensors', 'size on disk', 'tensor bytes', 'sha256'], rows)


def section_metadata(models) -> list[str]:
    keys = []
    for _, arch, _ in models:
        for k in list(arch.fields.keys())[3:]:
            if k not in keys:
                keys.append(k)
    rows = []
    for k in keys:
        cells = [f'`{k}`']
        for reader, arch, _ in models:
            f = arch.fields.get(k)
            cells.append(fmt_value(f) if f is not None else '-')
        rows.append(cells)
    return ['## Metadata', '',
            'Every key of the three files. Arrays print their values when short (mean, std, deepstack mask), a count '
            'otherwise.', ''] + table(['key', *[f'`{p.name}`' for p in models_paths]], rows)


def section_preprocess(models) -> list[str]:
    _, arch, _ = models[0]
    def get(k):
        return arch.fields[k]
    mean = array_values(get('clip.vision.image_mean'))[1]
    std = array_values(get('clip.vision.image_std'))[1]
    deep = array_values(get('clip.vision.is_deepstack_layers'))[1]
    ps = int(get('clip.vision.patch_size').parts[-1][0])
    merge = int(get('clip.vision.spatial_merge_size').parts[-1][0])
    image_size = int(get('clip.vision.image_size').parts[-1][0])
    rows = [
        ['pixels per patch', f'{ps} x {ps}'],
        ['spatial merge', f'{merge} x {merge} (2x2 patch blocks per image token)'],
        ['pixels per image token', f'{ps * merge} x {ps * merge}'],
        ['trained image size', f'{image_size} x {image_size} (not a resize limit: dynamic resolution)'],
        ['mean', ', '.join('%.9g' % float(v) for v in mean)],
        ['std', ', '.join('%.9g' % float(v) for v in std)],
        ['deepstack layers', f'{sum(bool(v) for v in deep)} of {len(deep)} '
                             f'(mask {"".join("1" if v else "0" for v in deep)}; none = the merger output is 2048 wide)'],
    ]
    return ['## Preprocessing', '',
            'The image preprocessor is llama.cpp mtmd\'s qwen3vl dyn-size path at the pinned commit. It is model '
            'metadata, not weights: all three files preprocess identically.', ''] + \
           table(['constant', 'value'], rows)


def section_tensors(models) -> list[str]:
    names = {}
    for i, (_, _, tensors) in enumerate(models):
        for name, (_, t) in tensors.items():
            names.setdefault(name, {})[i] = t
    rows = []
    for name in sorted(names, key=natural_key):
        cells = [f'`{name}`']
        by_file = names[name]
        ref = next(iter(by_file.values()))
        cells.append(','.join(str(int(d)) for d in ref.shape))
        for i in range(len(models)):
            t = by_file.get(i)
            if t is None:
                cells.append('-')
                continue
            head = models_readers[i].data[t.data_offset:t.data_offset + min(t.n_bytes, 4096)].tobytes()
            cells.append(f'{t.tensor_type.name} `{hashlib.sha256(head).hexdigest()}`')
        rows.append(cells)
    return ['## Tensors', '',
            'GGUF ne order (ne0 is the row length). Hash = SHA-256 of the first min(4096, bytes) bytes, as '
            'tools/gguf_dump.py writes it. The same tensor has the same data in the F32 cases across files; the '
            'quantized copies differ as expected.', ''] + \
           table(['tensor', 'ne', *[f'`{p.name}`' for p in models_paths]], rows)


def image_plan() -> list[str]:
    root = data_root() / 'vision'
    entries = {}
    for manifest in sorted(root.glob('*/*/manifest.txt')):
        mmproj, image = manifest.parts[-3], manifest.parts[-2]
        kv = dict(l.split(' ', 1) for l in manifest.read_text().splitlines() if ' ' in l)
        e = entries.setdefault(image, {'kv': kv, 'mmprojs': []})
        e['mmprojs'].append(mmproj)
        for k in ('image', 'image_sha256', 'image_size', 'target_size', 'grid', 'image_tokens', 'image_pos',
                  'prompt_rows'):
            if e['kv'].get(k) != kv.get(k):
                raise SystemExit(f'{manifest}: {k} differs between mmprojs: {e["kv"].get(k)} vs {kv.get(k)}')
    if not entries:
        return ['## Image plan', '', 'Run tools/fixtures/vision_fixtures.py to fill this table.', '']
    rows = []
    for image in sorted(entries):
        kv = entries[image]['kv']
        rows.append([image, f'`{kv["image"]}`', kv['image_size'], kv['target_size'], kv['grid'], kv['image_tokens'],
                     kv['image_pos'], kv['prompt_rows'], ', '.join(sorted(entries[image]['mmprojs']))])
    return ['## Image plan', '',
            'Identical for the three mmprojs (preprocessing is weight-independent); the generator checks that. '
            '"target" is the resized RGB image fed to the tower, "grid" the merged token grid (x by y), "pos" the '
            'M-RoPE position increment of the image chunk. prompt rows = text tokens + image tokens.', ''] + \
           table(['image', 'path', 'source pixels', 'target pixels', 'grid', 'image tokens', 'image pos',
                  'prompt rows', 'mmprojs'], rows)


models_paths = []
models_readers = []


def main() -> None:
    global models_paths, models_readers
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    models_paths = [Path(os.path.abspath(p)) for p in sys.argv[1:]]
    models = []
    for p in models_paths:
        reader, arch, tensors = load(p)
        models.append((reader, arch, tensors))
        models_readers.append(reader)

    args = ' '.join(f'<{p.name}>' for p in models_paths)
    lines = ['# Qwen4-35B-A3B: vision projectors', '',
             f'Generated by `python3 -I tools/vision_inventory.py {args}` from the GGUF headers and the vision '
             'fixtures. Everything above the hand-written marker is regenerated; the notes below it are kept.', '']
    for section in (section_files(models_paths), section_metadata(models), section_preprocess(models),
                    section_tensors(models), image_plan()):
        lines += section

    hand = '\n## Notes\n\n(to be written by hand)\n'
    if OUT.exists():
        old = OUT.read_text()
        if HAND_MARKER not in old:
            sys.exit(f'{OUT} has no hand-written marker; refusing to overwrite it')
        hand = old.split(HAND_MARKER, 1)[1]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text('\n'.join(lines) + '\n' + HAND_MARKER + hand)
    print(OUT)


if __name__ == '__main__':
    main()