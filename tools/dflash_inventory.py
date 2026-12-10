#!/usr/bin/env python3
"""Inventory of the Qwen4-35B-A3B DFlash2 draft GGUFs and their llama.cpp fixtures.

Usage: python3 -I tools/dflash_inventory.py <dflash-Q8_0.gguf> <dflash-Q4_K_M.gguf>

Writes docs/reference/dflash2-qwen4-35b-a3b.md: the metadata, every tensor with type/shape/bytes, the dflash.*
configuration, the exact fixture commands and the proposals of the dumps under $AUTOMOE_TEST_DATA/dflash/.
Everything above HAND_MARKER is regenerated from the GGUF headers (read with llama.cpp's gguf-py) and the run.txt /
proposals.txt files; everything below it is kept.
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
HAND_MARKER = '<!-- Hand-written below this line. tools/dflash_inventory.py regenerates everything above it. -->'
OUT = REPO / 'docs' / 'reference' / 'dflash2-qwen4-35b-a3b.md'
FIXTURES = data_root() / 'dflash'

models_paths = []
models_readers = []


def natural_key(name: str):
    return [int(p) if p.isdigit() else p for p in re.split(r'(\d+)', name)]


def array_values(field, limit=None):
    elem = GGUFValueType(int(field.parts[3][0]))
    n = int(field.parts[4][0])
    vals = []
    i = 5
    while i < len(field.parts) and len(vals) < n and (limit is None or len(vals) < limit):
        if elem == GGUFValueType.STRING:
            length = int(field.parts[i][0])
            i += 1
            vals.append(escape(field.parts[i].tobytes()[:length]))
            i += 1
        else:
            vals.append(field.parts[i][0])
            i += 1
    return elem, n, vals


def fmt_value(field):
    kind = GGUFValueType(int(field.parts[2][0]))
    if kind == GGUFValueType.ARRAY:
        elem, n, vals = array_values(field, limit=8)
        if n > len(vals):
            return f'arr[{elem.name.lower()}] {n} values'
        if elem == GGUFValueType.FLOAT32:
            return ', '.join('%.9g' % float(v) for v in vals)
        if elem == GGUFValueType.BOOL:
            return ''.join('1' if v else '0' for v in vals)
        if elem == GGUFValueType.STRING:
            return ', '.join(vals)
        return ', '.join(str(int(v)) for v in vals)
    v = field.parts[-1]
    if kind == GGUFValueType.STRING:
        s = escape(v.tobytes())
        return s if len(s) <= 200 else f'{s[:120]}... ({len(s)} chars)'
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
    _, readers, arch, tensors = open_model([str(path)])
    return readers[0], arch, tensors


def section_files(paths) -> list[str]:
    rows = []
    for p in paths:
        reader, _, tensors = load(p)
        used = sum(int(t.n_bytes) for _, t in tensors.values())
        rows.append([f'`{p.name}`', f'{len(tensors)}', f'{p.stat().st_size / 2**20:.1f} MiB',
                     f'{used / 2**20:.1f} MiB', f'`{file_sha256(p)}`'])
    return ['## Files', '', 'SHA-256 is over the whole file.', ''] + \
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
        for _, arch, _ in models:
            f = arch.fields.get(k)
            cells.append(fmt_value(f) if f is not None else '-')
        rows.append(cells)
    return ['## Metadata', '',
            'Every key of the two files. Long arrays (tokens, merges, the tokenizer and chat-template strings) print '
            'a count; the dflash.* arrays print their values.', ''] + \
           table(['key', *[f'`{p.name}`' for p in models_paths]], rows)


def get(arch, key):
    return fmt_value(arch.fields[key]) if key in arch.fields else '-'


def section_config(models) -> list[str]:
    keys = ['dflash.block_size', 'dflash.conv_kernel_size', 'dflash.conv_group_size', 'dflash.selector_rank',
            'dflash.selector_top_k', 'dflash.target_layers', 'dflash.attention.causal',
            'dflash.attention.sliding_window', 'dflash.attention.sliding_window_pattern',
            'dflash.rope.dimension_count', 'dflash.rope.dimension_sections', 'dflash.rope.freq_base',
            'dflash.logit_scale', 'dflash.final_logit_softcapping', 'dflash.context_length',
            'tokenizer.ggml.mask_token_id']
    rows = [[f'`{k}`'] + [get(arch, k) for _, arch, _ in models] for k in keys]
    return ['## DFlash2 configuration', '',
            'The keys llama.cpp reads in `src/models/dflash.cpp` / `dflash2.cpp`. The mask token is the target '
            'tokenizer\'s `<|MASK|>` id; block = anchor + (block_size - 1) MASK rows.', ''] + \
           table(['key', *[f'`{p.name}`' for p in models_paths]], rows)


def section_tensors(models) -> list[str]:
    names = {}
    for i, (_, _, tensors) in enumerate(models):
        for name, (_, t) in tensors.items():
            names.setdefault(name, {})[i] = t
    rows = []
    for name in sorted(names, key=natural_key):
        by_file = names[name]
        ref = next(iter(by_file.values()))
        cells = [f'`{name}`', ','.join(str(int(d)) for d in ref.shape)]
        for i in range(len(models)):
            t = by_file.get(i)
            cells.append(f'{t.tensor_type.name} {int(t.n_bytes):,}' if t is not None else '-')
        rows.append(cells)
    return ['## Tensors', '',
            'GGUF names and ne order (ne0 is the row length); type and bytes per file. Both files have the same '
            'shapes, the Q4_K_M mixes Q4_K/Q6_K where Q8_0 uses Q8_0; every norm and conv base is F32.',
            ''] + table(['tensor', 'ne', *[f'`{p.name}`' for p in models_paths]], rows)


def section_fixtures() -> list[str]:
    runs = sorted(FIXTURES.glob('*/*/run.txt'))
    if not runs:
        return ['## Fixtures', '', 'Run tools/fixtures/dflash_fixtures.py to fill this table.', '']
    rows = []
    for run_path in runs:
        kv = {}
        for line in run_path.read_text().splitlines():
            if ': ' in line:
                k, v = line.split(': ', 1)
                kv.setdefault(k, v)
        props = kv.get('proposals', '').split()
        size = (run_path.parent / 'tensors.bin').stat().st_size / 2**20
        rows.append([run_path.parent.parent.name, run_path.parent.name, kv.get('n_tokens', '?'),
                     kv.get('anchor', '?').split()[0] if kv.get('anchor') else '?', len(props),
                     ' '.join(props), f'{size:.1f} MiB'])
    return ['## Fixtures', '',
            'tools/fixtures/dflash_fixtures.py, both quants x three prompts. "proposals" are the greedy ids of '
            'llama.cpp\'s `common_speculative_impl_draft_dflash2` walk over the dumped `dflash2_lattice`; the '
            'per-position score tables and q are in each directory\'s `proposals.txt`.', ''] + \
           table(['quant', 'prompt', 'tokens', 'anchor', 'n', 'proposals', 'dump'], rows)


def section_commands(models) -> list[str]:
    p = models_paths[0]
    return ['## Reproducing a fixture', '',
            'Build once, then run one pair (the script passes the same arguments for every pair and quant):', '',
            '```',
            'python3 -I tools/fixtures/dflash_fixtures.py build',
            'python3 -I tools/fixtures/dflash_fixtures.py run q8_0/short',
            '```',
            '',
            'The dumper is the public speculative path with the pinned llama.cpp: `common_speculative_process()` '
            'injects the target taps after every target ubatch and `common_speculative_draft()` runs the noise '
            'block. `LLAMA_DFLASH_DEV=0` selects the host feature path, the one that keeps '
            '`llama_get_embeddings_layer_inp()` readable; `GGML_CUDA_DISABLE_FUSION=1` keeps the dumped nodes '
            'unfused. The exact command of every directory is in its `run.txt`.', '']


def main() -> None:
    global models_paths, models_readers
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    models_paths = [Path(os.path.abspath(p)) for p in sys.argv[1:]]
    models = []
    for p in models_paths:
        reader, arch, tensors = load(p)
        models.append((reader, arch, tensors))
        models_readers.append(reader)

    args = ' '.join(f'<{p.name}>' for p in models_paths)
    lines = ['# Qwen4-35B-A3B: DFlash2 draft', '',
             f'Generated by `python3 -I tools/dflash_inventory.py {args}` from the GGUF headers and the fixtures. '
             'Everything above the hand-written marker is regenerated; the notes below it are kept.', '']
    for section in (section_files(models_paths), section_metadata(models), section_config(models),
                    section_tensors(models), section_fixtures(), section_commands(models)):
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
