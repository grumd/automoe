#!/usr/bin/env python3
"""Independent numpy reference for one vision-tower block, against a vision_dump directory.

Usage: python3 -I tools/fixtures/vision_block_ref.py DUMP_DIR MMPROJ [--grid=NxM]

DUMP_DIR is a vision_dump output that includes the block-0 intermediates: run vision_dump with
  --names '^(Qcur_rope-0|Kcur_rope-0|Vcur-0|kqv_out-0|attn_out-0|layer_out-0|inp_pos_emb|patch_bias)$'
in addition to the default names. --grid defaults to the "grid NxM" line of DUMP_DIR/manifest.txt.
MMPROJ must be the BF16 projector: the reference's matmul inputs are rounded to bf16 as ggml's cuBLAS path does, which
matches the BF16 file only (the F16 and Q8_0 files compute differently, see the reference doc). The tool reads the
projector's F32/BF16/F16 tensors with gguf-py from $AUTOMOE_TEST_LLAMA_CPP/gguf-py.

Reads nothing from automoe and shares no code with it. It answers two questions the parity test cannot:

1. attention: exact fp32 attention over the *dumped* q/k/v. A large difference from the dump's kqv_out-0 means the
   reference's attention (llama.cpp's flash attention) is the imprecise side, not the tower. Prints the median cosine
   and norm ratio too: a preserved direction with a shrinking norm is the f16 accumulator's signature.
2. block0: one block computed from the dump's inp_pos_emb (LayerNorm, qkv + bias, vision RoPE, exact attention, out
   projection + bias, residual, LayerNorm, FFN up + bias, tanh GELU, FFN down + bias, residual), with the matmul
   inputs rounded to bf16 as ggml's cuBLAS path does. Compared against the dump's attn_out-0 and layer_out-0.

Needs numpy (developer-only; the other tools here are stdlib).
"""
import os
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    sys.exit('this tool needs numpy; the engine and its tests do not')


def load_dump(path):
    index = {}
    for line in (path / 'index.txt').read_text().splitlines():
        if not line or line[0] == '#':
            continue
        p = line.split()
        index[p[0]] = ([int(v) for v in p[2:6]], int(p[6]))
    data = (path / 'tensors.bin').read_bytes()

    def read(name):
        ne, off = index[name]
        a = np.frombuffer(data, dtype=np.float32, count=ne[0] * ne[1] * ne[2] * ne[3], offset=off)
        # ggml order: element (i0, i1, i2) at i0 + ne0*(i1 + ne1*i2); q/k/v dumps are [head_dim, heads, tokens].
        if ne[2] > 1:
            return a.reshape(ne[:3], order='F').transpose(1, 0, 2).reshape(ne[0] * ne[1], ne[2])
        return a.reshape((ne[0], ne[1]), order='F')

    return read, index


_readers = {}


def _reader(path):
    if path not in _readers:
        sys.path.insert(0, str(Path(os.environ['AUTOMOE_TEST_LLAMA_CPP']) / 'gguf-py'))
        import gguf
        _readers[path] = gguf.GGUFReader(str(path))
    return _readers[path]


def _reader_tensors(path):
    return _reader(path).tensors


def read_gguf(path):
    by_name = {t.name: t for t in _reader_tensors(path)}

    def tensor(name):
        t = by_name[name]
        ne = [int(x) for x in t.shape]
        raw = np.frombuffer(np.array(t.data, copy=False).tobytes(), dtype=np.uint8)
        if t.tensor_type == 0:      # F32
            a = raw.view(np.float32)
        elif t.tensor_type == 30:   # BF16
            a = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif t.tensor_type == 1:    # F16
            a = raw.view(np.float16).astype(np.float32)
        else:
            sys.exit(f'{name}: unsupported tensor type {t.tensor_type}')
        return np.ascontiguousarray(a.reshape(ne[0], -1, order='F'))

    return tensor


def rel_rms(a, b):
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt((d * d).sum() / (b.astype(np.float64) ** 2).sum())), float(np.abs(d).max())


def bf16(a):
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).copy()
    u += 0x7FFF + ((u >> 16) & 1)  # round to nearest even on the 16-bit boundary
    return (u & 0xFFFF0000).view(np.float32)


def layer_norm(x, w, b, eps=1e-6):
    mean = x.mean(axis=0)
    var = (x * x).mean(axis=0) - mean * mean
    return (x - mean) * np.reciprocal(np.sqrt(var + eps)) * w + b


def matmul(w, x, b=None):
    y = w.T @ bf16(x)
    return y + (b.reshape(-1)[:, None] if b is not None else np.float32(0))


def rope(y, cos_t, sin_t, rope_dims):
    out = y.copy()
    head_dim = 2 * rope_dims
    for h in range(y.shape[0] // head_dim):
        blk = y[h * head_dim:(h + 1) * head_dim]
        a0 = blk[:rope_dims].copy()
        a1 = blk[rope_dims:].copy()
        out[h * head_dim:h * head_dim + rope_dims] = a0 * cos_t - a1 * sin_t
        out[h * head_dim + rope_dims:(h + 1) * head_dim] = a0 * sin_t + a1 * cos_t
    return out


def main():
    positional = [a for a in sys.argv[1:] if not a.startswith('--')]
    options = {a.split('=')[0]: a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--') and '=' in a}
    if len(positional) != 2:
        sys.exit(__doc__.splitlines()[2])
    dump_dir, mmproj = Path(positional[0]), Path(positional[1])

    grid = options.get('--grid')
    if grid is None:
        for line in (dump_dir / 'manifest.txt').read_text().splitlines():
            if line.startswith('grid '):
                grid = line.split()[1]
    if grid is None:
        sys.exit('pass --grid=NxM: the dump has no manifest with a grid line')
    grid_x, grid_y = (int(v) for v in grid.split('x'))

    dump, index = load_dump(dump_dir)
    tensor = read_gguf(mmproj)
    qkv_type = next(t.tensor_type for t in _reader_tensors(mmproj) if t.name == 'v.blk.0.attn_qkv.weight')
    if qkv_type != 30:  # GGML_TYPE_BF16
        print(f'note: {mmproj.name} is not BF16 (attn_qkv type {qkv_type}); the bf16-rounded reference matches the '
              'BF16 file only')
    x = dump('inp_pos_emb')
    heads, head_dim = 16, 72
    hidden = heads * head_dim
    tokens = x.shape[1]
    rope_dims = head_dim // 2
    section_y = head_dim // 4
    scale = np.float32(1.0 / np.sqrt(head_dim))

    # RoPE angles in the merge order: image token i = ty*grid_x + tx, its four patches in (dy, dx) order. The exponent
    # restarts at the x section, as GGML_ROPE_TYPE_VISION does.
    p = np.arange(rope_dims, dtype=np.float32)
    exponent = np.where(p < section_y, p, p - section_y)
    base = np.float32(10000.0) ** (-2.0 * exponent / rope_dims)
    theta = np.empty((rope_dims, tokens), np.float32)
    for t in range(tokens):
        i = t // 4
        theta[:section_y, t] = (2 * (i // grid_x) + ((t >> 1) & 1)) * base[:section_y]
        theta[section_y:, t] = (2 * (i % grid_x) + (t & 1)) * base[section_y:]
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    def attention(q, k, v):
        out = np.empty_like(v)
        chunk = 1024
        for h in range(heads):
            kh = k[h * head_dim:(h + 1) * head_dim]
            vh = v[h * head_dim:(h + 1) * head_dim]
            for c0 in range(0, tokens, chunk):
                c1 = min(c0 + chunk, tokens)
                s = (q[h * head_dim:(h + 1) * head_dim, c0:c1].T @ kh) * scale
                s -= s.max(axis=1, keepdims=True)
                np.exp(s, out=s)
                s /= s.sum(axis=1, keepdims=True)
                out[h * head_dim:(h + 1) * head_dim, c0:c1] = vh @ s.T
        return out

    if 'kqv_out-0' in index:
        exact = attention(dump('Qcur_rope-0'), dump('Kcur_rope-0'), dump('Vcur-0'))
        dumped = dump('kqv_out-0')
        rel, mx = rel_rms(exact, dumped)
        an = exact / np.linalg.norm(exact, axis=0)
        bn = dumped / np.linalg.norm(dumped, axis=0)
        ratio = np.linalg.norm(dumped, axis=0) / np.linalg.norm(exact, axis=0)
        print(f'attention (exact fp32 over the dumped q/k/v) vs kqv_out-0: rel-rms {rel:.3e} max-abs {mx:.3e} '
              f'cosine(median) {np.median((an * bn).sum(axis=0)):.6f} norm ratio(median) {np.median(ratio):.4f}')

    ln1_w, ln1_b = tensor('v.blk.0.ln1.weight'), tensor('v.blk.0.ln1.bias')
    ln2_w, ln2_b = tensor('v.blk.0.ln2.weight'), tensor('v.blk.0.ln2.bias')
    qkv = matmul(tensor('v.blk.0.attn_qkv.weight'), layer_norm(x, ln1_w, ln1_b), tensor('v.blk.0.attn_qkv.bias'))
    q = rope(qkv[:hidden], cos_t, sin_t, rope_dims)
    k = rope(qkv[hidden:2 * hidden], cos_t, sin_t, rope_dims)
    v = np.ascontiguousarray(qkv[2 * hidden:])
    attn_out = matmul(tensor('v.blk.0.attn_out.weight'), attention(q, k, v), tensor('v.blk.0.attn_out.bias'))
    resid = x + attn_out
    up = matmul(tensor('v.blk.0.ffn_up.weight'), layer_norm(resid, ln2_w, ln2_b), tensor('v.blk.0.ffn_up.bias'))
    gelu = np.float32(0.5) * up * (1 + np.tanh(np.float32(np.sqrt(2 / np.pi)) *
                                              (up + np.float32(0.044715) * up ** 3)))
    block_out = resid + matmul(tensor('v.blk.0.ffn_down.weight'), gelu, tensor('v.blk.0.ffn_down.bias'))
    rel, mx = rel_rms(block_out, dump('layer_out-0'))
    print(f'block0 (independent numpy block) vs layer_out-0: rel-rms {rel:.3e} max-abs {mx:.3e}')
    if 'attn_out-0' in index:
        rel, mx = rel_rms(attn_out, dump('attn_out-0'))
        print(f'block0 attention projection vs attn_out-0: rel-rms {rel:.3e} max-abs {mx:.3e}')


if __name__ == '__main__':
    main()