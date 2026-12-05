#!/usr/bin/env python3
"""Plain-text summary of a GGUF model, read with llama.cpp's gguf-py: the oracle for the gguf_parity test.

Usage: python3 -I tools/gguf_dump.py <name> <model.gguf | first split part> [companion ...]

Writes $AUTOMOE_TEST_DATA/fixtures/gguf/<name>.txt ($AUTOMOE_TEST_DATA defaults to $AUTOMOE_TEST_DATA). gguf-py comes
from $GGUF_PY (default $AUTOMOE_TEST_LLAMA_CPP/gguf-py). Files are combined like GgufModel::open does: a first split
part pulls in its siblings, other paths are companions, and a PLE-only companion replaces the main set's table.

One line each, fields separated by spaces:
  paths <input path>...                       absolute paths, as given
  file <index> <path>                         every file, split parts expanded
  kv <key> <type> <value>                     metadata of the file defining general.architecture, in file order;
                                              strings escaped (printable ASCII kept, \\ and \\xNN otherwise),
                                              f32 as %.9g, f64 as %.17g, bool as true/false
  kv <key> arr[<type>] <count> <sha256>       arrays: SHA-256 of the element payload as stored in the file
  tensor <name> <type> <ne0,ne1,...> <file> <offset> <bytes> <sha256>
                                              absolute data offset; SHA-256 of the first min(4096, bytes) bytes
"""
import hashlib
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.expanduser(os.environ.get('GGUF_PY', '$AUTOMOE_TEST_LLAMA_CPP/gguf-py')))
from gguf import GGUFReader, GGUFValueType  # noqa: E402

TYPE_NAMES = {
    GGUFValueType.UINT8: 'u8', GGUFValueType.INT8: 'i8', GGUFValueType.UINT16: 'u16', GGUFValueType.INT16: 'i16',
    GGUFValueType.UINT32: 'u32', GGUFValueType.INT32: 'i32', GGUFValueType.FLOAT32: 'f32',
    GGUFValueType.BOOL: 'bool', GGUFValueType.STRING: 'str', GGUFValueType.UINT64: 'u64',
    GGUFValueType.INT64: 'i64', GGUFValueType.FLOAT64: 'f64',
}
PLE_TENSOR = 'per_layer_token_embd.weight'


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def escape(data: bytes) -> str:
    return ''.join('\\\\' if c == 0x5c else chr(c) if 0x20 <= c < 0x7f else f'\\x{c:02x}' for c in data)


def value(field) -> str:
    # parts: key length, key, type, then the value: [element type, count, elements...] for arrays
    kind = GGUFValueType(int(field.parts[2][0]))
    if kind == GGUFValueType.ARRAY:
        elem = GGUFValueType(int(field.parts[3][0]))
        payload = b''.join(p.tobytes() for p in field.parts[5:])
        return f'arr[{TYPE_NAMES[elem]}] {int(field.parts[4][0])} {sha256(payload)}'
    v = field.parts[-1]
    if kind == GGUFValueType.STRING:
        text = escape(v.tobytes())
    elif kind == GGUFValueType.FLOAT32:
        text = '%.9g' % float(v[0])
    elif kind == GGUFValueType.FLOAT64:
        text = '%.17g' % float(v[0])
    elif kind == GGUFValueType.BOOL:
        text = 'true' if v[0] else 'false'
    else:
        text = str(int(v[0]))
    return f'{TYPE_NAMES[kind]} {text}'


def split_parts(path: str) -> list[str]:
    m = re.fullmatch(r'(.+)-00001-of-(\d{5})\.gguf', path)
    if not m or int(m[2]) == 0:
        return [path]
    n = int(m[2])
    return [f'{m[1]}-{i:05d}-of-{n:05d}.gguf' for i in range(1, n + 1)]


def open_model(paths: list[str]):
    """Opens absolute paths like GgufModel::open. Returns (files, readers, the reader defining
    general.architecture, tensors as {name: (file index, ReaderTensor)} in file order)."""
    files = split_parts(paths[0])
    n_main = len(files)
    files += paths[1:]
    readers = [GGUFReader(f) for f in files]

    arch = [r for r in readers if 'general.architecture' in r.fields]
    if len(arch) != 1:
        sys.exit(f'{len(arch)} files define general.architecture, expected 1')

    tensors = {}  # name -> (file index, tensor); a replacement keeps the original position
    for i, r in enumerate(readers):
        ple_only = i >= n_main and len(r.tensors) == 1 and r.tensors[0].name == PLE_TENSOR
        for t in r.tensors:
            if t.name in tensors and not (ple_only and tensors[t.name][0] < n_main):
                sys.exit(f'tensor {t.name} is in both {files[tensors[t.name][0]]} and {files[i]}')
            tensors[t.name] = (i, t)
    return files, readers, arch[0], tensors


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    name, paths = sys.argv[1], [os.path.abspath(p) for p in sys.argv[2:]]
    files, readers, arch, tensors = open_model(paths)

    lines = ['paths ' + ' '.join(paths)]
    lines += [f'file {i} {f}' for i, f in enumerate(files)]
    # The first three fields are the header (version, tensor count, kv count), not metadata.
    lines += [f'kv {key} {value(field)}' for key, field in list(arch.fields.items())[3:]]
    for i, t in tensors.values():
        head = readers[i].data[t.data_offset:t.data_offset + min(t.n_bytes, 4096)].tobytes()
        shape = ','.join(str(int(d)) for d in t.shape)
        lines.append(f'tensor {t.name} {t.tensor_type.name} {shape} {i} {t.data_offset} {t.n_bytes} {sha256(head)}')

    out = Path(os.environ.get('AUTOMOE_TEST_DATA', '$AUTOMOE_TEST_DATA')).expanduser() / 'fixtures' / 'gguf'
    out.mkdir(parents=True, exist_ok=True)
    out = out / f'{name}.txt'
    out.write_text('\n'.join(lines) + '\n')
    print(out)


if __name__ == '__main__':
    main()
