#!/usr/bin/env python3
"""Inventory of a qwen4exp GGUF for the engine: metadata, tensors by role, expert pools, the sizes that drive
memory planning, and the op table.

Usage: python3 -I tools/gguf_inventory.py <model.gguf | first split part> [engram.gguf_file]

Writes docs/reference/<model file name, lowercase, without the split suffix and .gguf>.md. Files are combined like
gguf_dump.py does (an engram file replaces the inline PLE table). Only headers are read. Everything above the
HAND_MARKER line is regenerated; everything below it is kept, so the hand-written notes survive a rerun.

The op table's descriptions are written by hand from llama.cpp's src/models/qwen4exp.cpp at c59af87cb (OPS below);
its weight types come from the file, and its kernel column from src/kernels/quant/quant_types.h.
"""
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_dump import PLE_TENSOR, open_model  # noqa: E402 (also puts gguf-py on sys.path)
from gguf import GGUFValueType  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
HAND_MARKER = '<!-- Hand-written below this line. tools/gguf_inventory.py regenerates everything above it. -->'
CACHE_BYTES = 2  # K, V and indexer cache elements: F16, llama.cpp's default cache type
STATE_BYTES = 4  # GDN and conv states: F32 in llama.cpp

# Tensor groups, matched against the name without its blk.N. prefix.
GROUPS = [
    ('embeddings and head', r'token_embd\.weight|output\.weight|output_hc_\w+\.weight'),
    ('HC', r'hc_\w+\.weight'),
    ('GDN', r'attn_qkv_gate\.weight|ssm_\w+(\.weight|\.bias)?'),
    ('QSA', r'attn_(q|k|v|output|q_norm|k_norm)\.weight'),
    ('QSA indexer', r'indexer\.\w+\.weight'),
    ('PLE', r'ple_\w+\.weight|per_layer_token_embd\.weight'),
    ('router and shared expert', r'ffn_gate_inp(_shexp)?\.weight|ffn_(gate|up|down)_shexp\.weight'),
    ('routed experts', r'ffn_(gate|up|down|gate_up)_exps\.weight'),
    ('MTP (nextn)', r'nextn\.\w+\.weight'),
]

# What each architecture key means, by suffix after '<arch>.'.
MEANING = {
    'block_count': 'blocks in the file: trunk layers + MTP layers',
    'context_length': 'trained context',
    'embedding_length': 'hidden size of one residual stream',
    'attention.head_count': 'QSA query heads',
    'attention.head_count_kv': 'QSA KV heads',
    'attention.key_length': 'QSA head dim (K)',
    'attention.value_length': 'QSA head dim (V)',
    'attention.layer_norm_rms_epsilon': 'eps of every RMS norm (the GDN L2 norm uses it divided by state_size)',
    'rope.dimension_count': 'rotated dims per head (partial RoPE)',
    'rope.dimension_sections': 'IMRoPE sections (t, h, w, e), in dim pairs',
    'rope.freq_base': 'RoPE base',
    'expert_count': 'routed experts per layer',
    'expert_used_count': 'routed experts per token (top-k)',
    'expert_feed_forward_length': 'routed expert width',
    'expert_shared_feed_forward_length': 'shared expert width',
    'nextn_predict_layers': 'MTP blocks at the end of the block list',
    'ssm.conv_kernel': 'GDN causal conv width',
    'ssm.state_size': 'GDN head dim (K and V)',
    'ssm.group_count': 'GDN key heads',
    'ssm.time_step_rank': 'GDN value heads',
    'ssm.inner_size': 'GDN value dim (value heads x head dim)',
    'attention.recurrent_layers': 'per block: 1 = GDN, 0 = QSA',
    'full_attention_interval': 'fallback when recurrent_layers is absent; not used here',
    'hyper_connection.count': 'HC residual streams',
    'hyper_connection.low_rank': 'HC mixer rank',
    'attention.indexer.head_count': 'QSA indexer heads',
    'attention.indexer.key_length': 'QSA indexer head dim',
    'attention.indexer.top_k': 'QSA token budget per query (top_k / compress_ratio blocks)',
    'attention.compress_ratios': 'per block: indexer pool size, 0 on GDN blocks; one value for the model',
    'ple.layers': 'blocks that add the PLE embedding (llama.cpp supports exactly one)',
    'ple.ngram_size': 'PLE n-gram length (n-grams 2..n) and conv dilation',
    'ple.heads_per_ngram': 'PLE hash heads per n-gram length',
    'ple.conv_kernel': 'PLE causal conv width',
    'ple.eos_token_id': 'token that resets the PLE n-gram window',
    'ple.image_token_id': 'token hashed in place of image embeddings',
    'embedding_length_per_layer_input': 'PLE head dim (row length of the PLE table)',
    'ple.layer_multipliers': 'PLE hash multipliers, one per n-gram position',
    'ple.head_offsets': 'first PLE table row of each hash head',
    'ple.head_vocab_sizes': 'rows of each hash head (row = hash % size + offset)',
}

# Optional keys the loader reads that this family may omit: (suffix after '<arch>.', what llama.cpp uses if absent).
OPTIONAL = [
    ('vocab_size_out', 'the tokenizer vocab size'),
    ('embedding_length_out', 'qwen4exp sets it to hc x embedding_length (the MTP input)'),
    ('attention.causal', 'true'),
    ('feed_forward_length', '0 (needed only by a dense-FFN variant)'),
    ('expert_group_count', '0: no grouped routing'),
    ('expert_group_used_count', '0'),
    ('rope.scaling.type', 'linear'),
    ('rope.scaling.factor', 'none: freq_scale 1'),
    ('rope.scaling.original_context_length', 'context_length'),
    ('rope.scaling.attn_factor', '1'),
    ('rope.section_order', 'tyxz'),
]

# Not read by qwen4exp at all; the behaviour is fixed in qwen4exp.cpp.
FIXED = [
    ('expert_gating_func', 'softmax over all experts'),
    ('expert_weights_norm', 'always renormalized: top-k weights divided by their sum (sum clamped to >= 6.1e-5)'),
    ('expert_weights_scale', 'none'),
    ('attention.scale', '1/sqrt(key_length)'),
]

# The op table, in forward order: (step, tensors without blk.N., what llama.cpp does, ggml ops, kind).
# kind: 'mm' / 'mm_ids' (weight matmul; covered if every weight type has a GPU matmul kernel), 'host', 'other'.
OPS = [
    ('Input', None),
    ('token embedding', ['token_embd.weight'], 'gather one row per token, dequantized to f32', 'get_rows', 'other'),
    ('HC init', [], 'the residual starts as hc identical copies of the embedding: [n_embd, hc, T]', 'repeat_4d',
     'other'),
    ('PLE (ple.layers only; runs first in that layer, before the attention HC mix)', None),
    ('PLE hash', [], 'per token, (ngram_size - 1) x heads_per_ngram rows: for n = 2..ngram_size, '
     'mixed = xor of t[p-j] * multiplier[j]; row = mixed % head_vocab_size + head_offset. Missing predecessors and '
     'anything at or before an EOS read as EOS. Predecessor tokens come from the KV cells',
     'none (host code, uploaded as I32 rows)', 'host'),
    ('PLE gather', [PLE_TENSOR], 'gather the rows (table read lazily from disk), flatten heads: '
     'emb [heads x head_dim, T]; an optional per-tensor scale is absent here', 'get_rows', 'other'),
    ('PLE key/value', ['ple_key.weight', 'ple_value.weight'], 'key = ple_key . emb (to hc x n_embd); '
     'value = ple_value . emb (to n_embd)', 'mul_mat', 'mm'),
    ('PLE gate', ['ple_norm_key.weight', 'ple_norm_query.weight'], 'grouped RMS norm (per stream, gamma [n_embd, hc]) '
     'of key and of the residual (query); s = sum(key * query) / sqrt(n_embd) per stream; '
     'gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))',
     'rms_norm, mul, sum_rows, scale, abs, clamp, sqrt, sgn, sigmoid', 'other'),
    ('PLE conv', ['ple_norm_conv.weight', 'ple_conv1d.weight'], 'gated = value broadcast to hc streams x gate; '
     'grouped RMS norm (ple_norm_conv); depthwise causal conv over hc x n_embd channels, width ple.conv_kernel, '
     'dilation ngram_size, with a (kernel-1) x ngram history per sequence; silu; residual += gated + conv',
     'rms_norm, mul, concat (history), im2col, mul_mat (F16 weight per channel), permute, cont, silu, add', 'other'),
    ('HC mix (twice per layer: before the token mixer and before the FFN)', None),
    ('HC norm', ['hc_attn_norm.weight', 'hc_ffn_norm.weight'], 'grouped RMS norm: each stream normed alone, times '
     'gamma [n_embd, hc] (the converter folded it to 1 + w)', 'rms_norm, mul', 'other'),
    ('HC down + inject', ['hc_attn_down_inject.weight', 'hc_ffn_down_inject.weight', 'hc_attn_down.weight',
                          'hc_attn_inject.weight', 'hc_ffn_down.weight', 'hc_ffn_inject.weight'],
     'one matmul of the normed residual (hc x n_embd) to low_rank + hc rows, scaled by 1/hc; rows [0, low_rank) '
     '-> silu -> lo; the last hc rows are the inject logits (files without the merged weight: separate down and '
     'inject matmuls)', 'mul_mat, scale, view, silu', 'mm'),
    ('HC up', ['hc_attn_up.weight', 'hc_ffn_up.weight'], 'gate = hc_up . lo (low_rank to hc x n_embd)', 'mul_mat',
     'mm'),
    ('HC gated mean', [], 'mixed = mean over streams of normed residual x sigmoid(gate): the block input [n_embd, T]',
     'dsv4_hc_pre_gated (fused, default); unfused: sigmoid, mul, view, add, scale', 'other'),
    ('HC combine', [], 'residual[s] += block_out x 2 * sigmoid(inject[s]), for each stream s',
     'dsv4_hc_post (fused, default); unfused: sigmoid, scale, repeat_4d, mul, add', 'other'),
    ('GDN (attention.recurrent_layers = 1)', None),
    ('GDN in-proj', ['attn_qkv_gate.weight', 'attn_qkv.weight', 'attn_gate.weight'], 'one matmul to '
     '2 x key_dim + 2 x value_dim rows: qkv = [q | k | v] (the conv input; q and k have group_count heads, v has '
     'time_step_rank heads, all of state_size), then z (the output gate, like v) (files without the merged '
     'weight: separate qkv and gate matmuls)', 'mul_mat, view', 'mm'),
    ('GDN beta/alpha', ['ssm_beta_alpha.weight', 'ssm_beta.weight', 'ssm_alpha.weight'], 'one matmul to '
     '2 x time_step_rank rows: beta, then alpha (or separate beta and alpha matmuls)', 'mul_mat, view',
     'mm'),
    ('GDN gates', ['ssm_dt.bias', 'ssm_a'], 'beta = sigmoid(beta); g = softplus(alpha + ssm_dt) x ssm_a '
     '(ssm_a stores -exp(A_log))', 'sigmoid, add, softplus, mul', 'other'),
    ('GDN conv', ['ssm_conv1d.weight'], 'depthwise causal conv over the qkv channels, width ssm.conv_kernel, '
     'with a (kernel-1)-token history per sequence; silu', 'concat (history), transpose, ssm_conv, silu', 'other'),
    ('GDN q/k L2 norm', [], 'L2 norm of each q and k head: rms_norm(eps / state_size) x 1/sqrt(state_size)',
     'rms_norm, scale', 'other'),
    ('GDN core', [], 'gated delta rule, state [state_size, state_size] fp32 per value head; value head h reads q/k '
     'head h % group_count (tiled order); q scaled by 1/sqrt(state_size) inside the op; writes the new state back',
     'gated_delta_net_ext, cpy (state)', 'other'),
    ('GDN out norm', ['ssm_norm.weight'], 'RMS norm per value head (ssm_norm) x sigmoid(z) '
     '(sigmoid, not silu as in Qwen3.5)', 'rms_norm, mul, sigmoid', 'other'),
    ('GDN out-proj', ['ssm_out.weight'], 'value_dim to n_embd', 'mul_mat', 'mm'),
    ('QSA (attention.recurrent_layers = 0; also the MTP block)', None),
    ('indexer K', ['indexer.k_proj.weight'], 'raw key k_proj . x (one head of indexer.key_length); cached per cell '
     'as [raw | pooled] (no norm, no RoPE on the raw half)', 'mul_mat, fill, concat, set_rows (cache write)', 'mm'),
    ('indexer pooling', ['indexer.k_norm.weight'], 'for each block of compress_ratio cells completed this ubatch: '
     'mean of the raw keys, RMS norm (k_norm), RoPE at the block\'s first position, stored in the pooled half; '
     'then gather the pooled keys of all blocks', 'get_rows, add, scale, rms_norm, mul, rope_multi, set_rows',
     'other'),
    ('indexer Q', ['indexer.q_proj.weight'], 'q = q_proj . x (indexer.head_count heads of indexer.key_length)',
     'mul_mat', 'mm'),
    ('indexer Q norm', ['indexer.q_norm.weight'], 'RMS norm per head (q_norm), RoPE', 'rms_norm, mul, rope_multi',
     'other'),
    ('indexer select', [], 'score[block, t] = sum over heads of relu(q_h . k_block) / sqrt(indexer.key_length), '
     'masked to visible blocks; keep the top top_k / compress_ratio blocks plus the incomplete tail (up to '
     'compress_ratio - 1 cells): an additive 0 / -inf mask over the cells', 'lightning_indexer, top_k; then '
     'top_k_mask (fused, default) or get_rows/concat/cumsum/set_rows', 'other'),
    ('Q + gate proj', ['attn_q.weight'], 'to head_count x 2 x key_length: per head [q | gate] interleaved',
     'mul_mat, view', 'mm'),
    ('K, V proj', ['attn_k.weight', 'attn_v.weight'], 'to head_count_kv x key_length (value_length) each', 'mul_mat',
     'mm'),
    ('Q/K norm, RoPE', ['attn_q_norm.weight', 'attn_k_norm.weight'], 'RMS norm per head; IMRoPE on the first '
     'rope.dimension_count dims of each head, positions from the token position', 'rms_norm, mul, rope_multi',
     'other'),
    ('attention', [], 'K and V appended to the cache; GQA over the cells the indexer mask keeps; scale '
     '1/sqrt(key_length)', 'set_rows; flash_attn_ext (or mul_mat, soft_max_ext, mul_mat)', 'other'),
    ('output gate + proj', ['attn_output.weight'], 'attn x sigmoid(gate), then head_count x value_length to n_embd',
     'sigmoid, mul, mul_mat', 'mm'),
    ('MoE FFN (every layer)', None),
    ('router', ['ffn_gate_inp.weight'], 'logits for every expert', 'mul_mat', 'mm'),
    ('top-k', [], 'softmax over all experts, top expert_used_count, their probabilities divided by their sum '
     '(sum clamped to >= 6.1e-5), no scale', 'soft_max, argsort_top_k, get_rows, sum_rows, clamp, div '
     '(CUDA fuses these as topk-moe)', 'other'),
    ('routed gate/up', ['ffn_gate_up_exps.weight', 'ffn_gate_exps.weight', 'ffn_up_exps.weight'], 'per route, '
     'n_embd to expert width for gate and up: one merged [gate | up] bank, or two separate banks',
     'mul_mat_id (x2 if separate), view', 'mm_ids'),
    ('routed SwiGLU', [], 'silu(gate) x up', 'swiglu_split', 'other'),
    ('routed down', ['ffn_down_exps.weight'], 'per route, expert width to n_embd', 'mul_mat_id', 'mm_ids'),
    ('expert sum', [], 'sum over routes of weight x expert output', 'mul, view, add x (k-1)', 'other'),
    ('shared expert', ['ffn_gate_shexp.weight', 'ffn_up_shexp.weight', 'ffn_down_shexp.weight'],
     'down(silu(gate . x) x up . x), width expert_shared_feed_forward_length', 'mul_mat x3, swiglu_split', 'mm'),
    ('shared gate', ['ffn_gate_inp_shexp.weight'], 'sigmoid(w . x), one value per token, scales the shared expert; '
     'added to the routed sum', 'mul_mat (n_out = 1), sigmoid, mul, add', 'mm'),
    ('Head', None),
    ('final HC norm', ['output_hc_norm.weight'], 'the HC norm of the final mixer, which is the output norm (there '
     'is no output_norm)', 'rms_norm, mul', 'other'),
    ('final HC down/up', ['output_hc_down.weight', 'output_hc_up.weight'], 'the HC mix without inject: down '
     '(hc x n_embd to low_rank, scaled by 1/hc), silu, up, then the HC gated mean', 'mul_mat, scale, silu, mul_mat',
     'mm'),
    ('LM head', ['output.weight'], 'n_embd to vocab', 'mul_mat', 'mm'),
    ('MTP (nextn block, draft graph; its QSA, MoE and HC tensors are in the rows above)', None),
    ('MTP input norms', ['nextn.enorm.weight', 'nextn.hnorm.weight'], 'e = RMS norm (enorm) of the token embedding, '
     'repeated over hc streams; h = RMS norm per stream (hnorm) of the trunk residual before the final mixer',
     'get_rows, rms_norm, mul, repeat_4d, concat', 'other'),
    ('MTP eh_proj', ['nextn.eh_proj.weight'], 'per stream, [e ; h] (2 x n_embd) to n_embd: the MTP block\'s '
     'residual', 'mul_mat', 'mm'),
    ('MTP head norm', ['nextn.hc_head_norm.weight'], 'the HC norm of the MTP block\'s own final mixer',
     'rms_norm, mul', 'other'),
    ('MTP head down/up', ['nextn.hc_head_down.weight', 'nextn.hc_head_up.weight'], 'as the final HC down/up; then '
     'the shared LM head (`output.weight`)', 'mul_mat, scale, silu, mul_mat', 'mm'),
]


def split_name(name: str) -> tuple[int | None, str]:
    m = re.fullmatch(r'blk\.(\d+)\.(.+)', name)
    return (int(m[1]), m[2]) if m else (None, name)


def group_of(base: str) -> str:
    for group, pattern in GROUPS:
        if re.fullmatch(pattern, base):
            return group
    return 'other'


def gpu_matmul_types() -> set[str]:
    text = (REPO / 'src/kernels/quant/quant_types.h').read_text()
    # AM_GPU_QUANT_TYPES is AM_GPU_MMQ_TYPES(X) plus the mmvq-only types; parse both.
    types: set[str] = set()
    for macro in ('AM_GPU_MMQ_TYPES', 'AM_GPU_QUANT_TYPES'):
        m = re.search(rf'#define {macro}\(X\)(.*)', text)
        if m:
            types |= set(re.findall(r'X\((\w+)\)', m.group(1)))
    return types


def human(n: float) -> str:
    for unit, scale in (('GiB', 2**30), ('MiB', 2**20), ('KiB', 2**10)):
        if n >= scale:
            return f'{n / scale:.2f} {unit}'
    return f'{int(n)} B'


def exact(n: int) -> str:
    return f'{n:,} B ({human(n)})'


def ranges(xs) -> str:
    xs, out = sorted(xs), []
    for x in xs:
        if out and x == out[-1][1] + 1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return ','.join(str(a) if a == b else f'{a}-{b}' for a, b in out)


def text(s: str) -> str:
    return s.encode('ascii', 'backslashreplace').decode().replace('|', '\\|')


def fmt_value(field) -> str:
    kind = field.types[0]
    if kind == GGUFValueType.ARRAY:
        elem, n = field.types[-1], len(field.data)
        if elem == GGUFValueType.STRING or n > 64:
            return f'{n} x {elem.name.lower()}'
        vals = field.contents()
        if elem == GGUFValueType.BOOL:
            return '`' + ''.join('1' if v else '0' for v in vals) + '`'
        return '`' + ', '.join(str(v) for v in vals) + '`'
    v = field.contents()
    if kind == GGUFValueType.STRING:
        return f'{len(v)} chars' if len(v) > 60 or '\n' in v else f'`{text(v)}`'
    if kind == GGUFValueType.FLOAT32:
        return '`%.9g`' % v
    if kind == GGUFValueType.BOOL:
        return '`true`' if v else '`false`'
    return f'`{v}`'


def table(header: list[str], rows: list[list]) -> list[str]:
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return out + ['']


class Model:
    def __init__(self, paths: list[str]):
        self.paths = paths
        self.files, self.readers, self.meta_reader, tensors = open_model(paths)
        self.meta = dict(list(self.meta_reader.fields.items())[3:])
        self.arch = self.meta['general.architecture'].contents()
        if self.arch != 'qwen4exp':
            sys.exit(f'architecture {self.arch}, expected qwen4exp')
        self.tensors = []  # (layer, base, file index, ReaderTensor)
        for name, (i, t) in tensors.items():
            self.tensors.append((*split_name(name), i, t))
        # tensors that the engram file replaced: they stay in the main set's files but are not used
        self.replaced = [(i, t) for i, r in enumerate(self.readers) for t in r.tensors
                         if tensors[t.name][0] != i]

        self.n_all = self.kv('block_count')
        self.n_nextn = self.kv('nextn_predict_layers', 0)
        self.n_layer = self.n_all - self.n_nextn
        recurrent = self.kv('attention.recurrent_layers')
        self.gdn = {i for i in range(self.n_layer) if recurrent[i]}
        self.qsa = {i for i in range(self.n_layer) if not recurrent[i]}
        self.mtp = set(range(self.n_layer, self.n_all))
        self.ple_layers = set(self.kv('ple.layers', []))

    def kv(self, suffix: str, default=None):
        f = self.meta.get(f'{self.arch}.{suffix}')
        if f is None:
            if default is None:
                sys.exit(f'missing {self.arch}.{suffix}')
            return default
        return f.contents()

    def layers_label(self, layers: set[int], prefix: bool = False) -> str:
        named = {
            frozenset(range(self.n_all)): f'all {self.n_all}',
            frozenset(range(self.n_layer)): f'0-{self.n_layer - 1}',
            frozenset(self.gdn): f'GDN ({len(self.gdn)})',
            frozenset(self.qsa): f'QSA ({len(self.qsa)})',
            frozenset(self.qsa | self.mtp): f'QSA ({len(self.qsa)}) + MTP {ranges(self.mtp)}',
            frozenset(self.mtp): f'MTP {ranges(self.mtp)}',
        }
        if frozenset(layers) in named:
            return named[frozenset(layers)]
        word = ('layer ' if len(layers) == 1 else 'layers ') if prefix else ''
        return word + ranges(layers)

    def kind(self, il: int) -> str:
        if il in self.mtp:
            return 'MTP (QSA)'
        return 'GDN' if il in self.gdn else 'QSA'

    def by_base(self, base: str):
        return [(il, t) for il, b, _, t in self.tensors if b == base]

    def layer_tensors(self, il: int):
        return {b: t for layer, b, _, t in self.tensors if layer == il}


def section_files(m: Model) -> list[str]:
    rows = []
    n_main = len(m.files) - (len(m.paths) - 1)
    for i, f in enumerate(m.files):
        r = m.readers[i]
        used = sum(int(t.n_bytes) for _, _, fi, t in m.tensors if fi == i)
        if r is m.meta_reader:
            role = 'metadata and weights'
        elif used == 0:
            role = 'not read: its tensors are replaced by the engram file'
        else:
            role = 'companion (engram PLE table)' if i >= n_main else 'weights'
        rows.append([f'`{Path(f).name}`', role, len(r.tensors), human(os.path.getsize(f)), human(used)])
    return ['## Files', ''] + table(['file', 'role', 'tensors', 'size on disk', 'bytes used'], rows)


def section_metadata(m: Model) -> list[str]:
    rows = []
    for key, field in m.meta.items():
        suffix = key[len(m.arch) + 1:] if key.startswith(m.arch + '.') else None
        if suffix is not None:
            use = MEANING.get(suffix, 'read by the model loader')
        elif key.startswith('tokenizer.'):
            use = 'tokenizer / chat template (text module)'
        elif key.startswith('general.sampling.'):
            use = 'default sampling parameters'
        else:
            use = 'informational'
        rows.append([f'`{key}`', fmt_value(field), use])
    out = ['## Metadata', '',
           f'Every key of the file that defines `general.architecture`. Keys under `{m.arch}.` are what '
           '`llama_model_base::load_hparams` and `llama_model_qwen4exp::load_arch_hparams` read. Bool arrays are '
           'one digit per block.', '']
    out += table(['key', 'value', 'use'], rows)
    absent = [[f'`{m.arch}.{k}`', 'absent' if f'{m.arch}.{k}' not in m.meta else fmt_value(m.meta[f'{m.arch}.{k}']),
               d] for k, d in OPTIONAL]
    out += ['Optional keys the loader reads, and what it uses when they are absent:', '']
    out += table(['key', 'here', 'default'], absent)
    out += ['Not read by `qwen4exp`; fixed in `qwen4exp.cpp`:', '']
    out += table(['key', 'here', 'behaviour'],
                 [[f'`{m.arch}.{k}`', 'absent' if f'{m.arch}.{k}' not in m.meta else 'present, ignored', d]
                  for k, d in FIXED])
    return out


def section_tensors(m: Model) -> list[str]:
    rows_by_group = defaultdict(lambda: defaultdict(list))  # group -> (base, type, shape) -> [layer, tensor]
    for il, base, _, t in m.tensors:
        key = (base, t.tensor_type.name, tuple(int(d) for d in t.shape))
        rows_by_group[group_of(base)][key].append((il, t))
    out = ['## Tensors by role', '',
           'Shapes are in GGUF `ne` order: `ne0` (the row length, a matmul\'s input dim) first. "each" is one '
           'tensor; "total" covers the listed layers.', '']
    total = 0
    for group in [g for g, _ in GROUPS] + ['other']:
        if group not in rows_by_group:
            continue
        rows, sub = [], 0
        for (base, typ, shape), items in sorted(rows_by_group[group].items()):
            layers = {il for il, _ in items if il is not None}
            each = int(items[0][1].n_bytes)
            tot = sum(int(t.n_bytes) for _, t in items)
            sub += tot
            rows.append([f'`{base}`', m.layers_label(layers) if layers else '-', ' x '.join(map(str, shape)), typ,
                         human(each), human(tot)])
        total += sub
        out += [f'### {group}: {human(sub)}', ''] + table(['tensor', 'layers', 'shape', 'type', 'each', 'total'], rows)
    out += [f'All tensors in use: {exact(total)}.', '']
    if m.replaced:
        out += ['Replaced by the engram file (present in the main set, never read): ' +
                ', '.join(f'`{t.name}` {t.tensor_type.name} {human(int(t.n_bytes))}' for _, t in m.replaced) + '.', '']
    return out


def expert_banks(m: Model):
    banks = {}  # layer -> (gate type, up type, down type, bytes per expert, bank bytes)
    n_expert = m.kv('expert_count')
    for il in range(m.n_all):
        lt = m.layer_tensors(il)
        if 'ffn_down_exps.weight' not in lt:
            continue
        down = lt['ffn_down_exps.weight']
        if 'ffn_gate_up_exps.weight' in lt:
            gate = up = lt['ffn_gate_up_exps.weight']
            parts = [gate, down]
        elif 'ffn_gate_exps.weight' in lt and 'ffn_up_exps.weight' in lt:
            gate, up = lt['ffn_gate_exps.weight'], lt['ffn_up_exps.weight']
            parts = [gate, up, down]
        else:
            sys.exit(f'layer {il} has ffn_down_exps but neither ffn_gate_up_exps nor ffn_gate_exps + ffn_up_exps')
        bank = sum(int(t.n_bytes) for t in parts)
        banks[il] = (gate.tensor_type.name, up.tensor_type.name, down.tensor_type.name, bank // n_expert, bank)
    return banks


def section_layers(m: Model, banks) -> list[str]:
    rows = []
    for il in range(m.n_all):
        lt = m.layer_tensors(il)
        dense = sum(int(t.n_bytes) for b, t in lt.items() if not b.endswith('_exps.weight'))
        g, u, d, per, bank = banks.get(il, ('-', '-', '-', 0, 0))
        rows.append([il, m.kind(il), 'yes' if il in m.ple_layers else '', g if g == u else f'{g} / {u}', d,
                     f'{per:,}', human(bank), human(dense)])
    return (['## Layers', '', 'Dense = every tensor of the block except the routed experts.', ''] +
            table(['layer', 'kind', 'PLE', 'gate/up', 'down', 'bytes per expert', 'expert bank', 'dense'], rows))


def section_pools(m: Model, banks) -> list[str]:
    pools = defaultdict(list)
    for il, (g, u, d, per, bank) in banks.items():
        pools[(g if g == u else f'{g} / {u}', d, per)].append(il)
    n_expert = m.kv('expert_count')
    rows = [[gu, d, m.layers_label(set(ls)), exact(per), len(ls) * n_expert, human(per * len(ls) * n_expert)]
            for (gu, d, per), ls in sorted(pools.items(), key=lambda p: p[0][2])]
    return (['## Expert pools', '',
             'One slot pool per distinct (gate_up, down) layout (ARCHITECTURE.md section 4). A slot holds the gate, '
             'up and down matrices of one expert.', ''] +
            table(['gate_up', 'down', 'layers', 'bytes per expert', 'experts', 'total'], rows))


def section_sizes(m: Model, banks) -> list[str]:
    def bytes_where(pred):
        return sum(int(t.n_bytes) for il, b, _, t in m.tensors if pred(il, b))

    is_exps = lambda b: b.endswith('_exps.weight')  # noqa: E731
    trunk_dense = bytes_where(lambda il, b: il is not None and il < m.n_layer and not is_exps(b))
    glob = {b: int(t.n_bytes) for il, b, _, t in m.tensors if il is None and b != PLE_TENSOR}
    mtp_dense = bytes_where(lambda il, b: il in m.mtp and not is_exps(b))
    trunk_banks = [banks[il][4] for il in banks if il < m.n_layer]
    mtp_banks = sum(banks[il][4] for il in banks if il in m.mtp)

    rows = [['dense, per-layer tensors of the trunk', f'layers 0-{m.n_layer - 1}', exact(trunk_dense)]]
    rows += [[f'`{b}`', 'global', exact(n)] for b, n in glob.items()]
    rows += [['**dense trunk total**', 'VRAM, fixed at load (token_embd could stay in RAM: it is only gathered)',
              f'**{exact(trunk_dense + sum(glob.values()))}**']]
    rows += [['routed expert banks, trunk', f'{human(min(trunk_banks))} to {human(max(trunk_banks))} per layer',
              exact(sum(trunk_banks))]]
    if m.mtp:
        rows += [['MTP block, dense', f'layer {ranges(m.mtp)}', exact(mtp_dense)],
                 ['MTP block, routed experts', f'layer {ranges(m.mtp)}', exact(mtp_banks)]]

    out = ['## Sizes for memory planning', ''] + table(['what', 'where / note', 'bytes'], rows)

    ple = [t for il, b, _, t in m.tensors if b == PLE_TENSOR]
    if ple:
        t = ple[0]
        heads = (m.kv('ple.ngram_size') - 1) * m.kv('ple.heads_per_ngram')
        row = int(t.n_bytes) // int(t.shape[1])
        needed = max(o + s for o, s in zip(m.kv('ple.head_offsets'), m.kv('ple.head_vocab_sizes')))
        out += [f'PLE table in use: `{PLE_TENSOR}` {t.tensor_type.name}, {int(t.shape[1]):,} rows of '
                f'{int(t.shape[0])} ({needed:,} addressed by the hash heads, the rest is padding), '
                f'{exact(int(t.n_bytes))}. Each token reads {heads} rows of {row} B = {heads * row:,} B.', '']

    hkv, kl, vl = m.kv('attention.head_count_kv'), m.kv('attention.key_length'), m.kv('attention.value_length')
    k_b, v_b = hkv * kl * CACHE_BYTES, hkv * vl * CACHE_BYTES
    idx_b = 2 * m.kv('attention.indexer.key_length') * CACHE_BYTES  # one head, [raw | pooled]
    per_layer = k_b + v_b + idx_b
    n_qsa = len(m.qsa)
    ctx = m.kv('context_length')
    out += ['KV cache per token, at F16 (llama.cpp\'s default cache type):', '']
    out += table(['', 'bytes per token'], [
        ['K, one QSA layer', f'{k_b:,} ({hkv} heads x {kl})'],
        ['V, one QSA layer', f'{v_b:,} ({hkv} heads x {vl})'],
        ['indexer cache, one QSA layer', f'{idx_b:,} (raw and pooled key, 2 x {m.kv("attention.indexer.key_length")})'],
        ['**one QSA layer**', f'**{per_layer:,}**'],
        [f'trunk ({n_qsa} QSA layers)', f'{per_layer * n_qsa:,}: {human(per_layer * n_qsa * 262144)} at '
         f'262,144 tokens, {human(per_layer * n_qsa * ctx)} at {ctx:,}'],
        ['with the MTP layer', f'{per_layer * (n_qsa + len(m.mtp)):,}'],
    ])

    d_state, inner, groups = m.kv('ssm.state_size'), m.kv('ssm.inner_size'), m.kv('ssm.group_count')
    s_b = d_state * inner * STATE_BYTES
    conv_b = (m.kv('ssm.conv_kernel') - 1) * (inner + 2 * groups * d_state) * STATE_BYTES
    n_gdn = len(m.gdn)
    rows = [['GDN state, one layer', f'{s_b:,} ({m.kv("ssm.time_step_rank")} heads x {d_state} x {d_state} fp32)'],
            ['GDN conv history, one layer',
             f'{conv_b:,} ({m.kv("ssm.conv_kernel") - 1} x {inner + 2 * groups * d_state} channels fp32)']]
    total = (s_b + conv_b) * n_gdn
    if m.ple_layers:
        p_b = ((m.kv('ple.conv_kernel') - 1) * m.kv('ple.ngram_size') * m.kv('hyper_connection.count') *
               m.kv('embedding_length') * STATE_BYTES)
        hist = (m.kv('ple.conv_kernel') - 1) * m.kv('ple.ngram_size')
        channels = m.kv('hyper_connection.count') * m.kv('embedding_length')
        rows.append(['PLE conv history, one PLE layer', f'{p_b:,} ({hist} x {channels} channels fp32)'])
        total += p_b * len(m.ple_layers)
    rows.append([f'**per sequence** ({n_gdn} GDN layers{" + PLE" if m.ple_layers else ""})', f'**{exact(total)}**'])
    out += ['Recurrent state per sequence (fp32, as llama.cpp keeps it):', ''] + table(['', 'bytes'], rows)
    return out


def section_types(m: Model, gpu: set[str]) -> list[str]:
    by_type = defaultdict(lambda: [0, 0, set()])
    for _, base, _, t in m.tensors:
        e = by_type[t.tensor_type.name]
        e[0] += 1
        e[1] += int(t.n_bytes)
        e[2].add(group_of(base))
    rows = [[typ, n, human(b), 'yes' if typ in gpu else 'no', ', '.join(sorted(g))]
            for typ, (n, b, g) in sorted(by_type.items(), key=lambda kv: -kv[1][1])]
    return (['## Quant types', '',
             'GPU matmul = listed in `src/kernels/quant/quant_types.h`.', ''] +
            table(['type', 'tensors', 'bytes', 'GPU matmul', 'groups'], rows))


def section_ops(m: Model, gpu: set[str]) -> list[str]:
    out = ['## Op table', '',
           'From `src/models/qwen4exp.cpp` (and `build_moe_ffn`, `build_delta_net`, `build_attn` it calls) at '
           'llama.cpp `c59af87cb`, in forward order. Types list the layers that carry them. "kernels" says whether '
           '`src/kernels` covers the step today.', '']
    rows, seen = [], set()
    for op in OPS:
        if op[1] is None:
            rows.append([f'**{op[0]}**', '', '', '', '', ''])
            continue
        step, bases, what, ggml_ops, kind = op
        types, present = defaultdict(set), []  # a row may list alternative forms; show the ones in the file
        for base in bases:
            seen.add(base)
            for il, t in m.by_base(base):
                types[t.tensor_type.name].add(il)
                if base not in present:
                    present.append(base)
        if bases and not present:
            print(f'warning: no tensor of op table step "{step}" is in the file', file=sys.stderr)
        type_text = '; '.join(
            typ if None in ls else f'{typ} ({m.layers_label(ls, prefix=True)})' for typ, ls in sorted(types.items()))
        type_text = type_text or '-'
        if bases and not present:
            cover = '-'
        elif kind in ('mm', 'mm_ids'):
            missing = sorted(set(types) - gpu)
            name = 'matmul' if kind == 'mm' else 'matmul_ids'
            cover = f'yes: `{name}`' if not missing else f'no: {", ".join(missing)} {name}'
        else:
            cover = 'host code' if kind == 'host' else 'no'
        names = ', '.join(f'`{b}`' for b in present) or ('absent: ' if bases else '') + (
            ', '.join(f'`{b}`' for b in bases) or '-')
        rows.append([step, names, text(what), ggml_ops, type_text, cover])
    out += table(['step', 'tensors', 'what llama.cpp does', 'ggml ops', 'weight type', 'kernels'], rows)
    unlisted = sorted({b for _, b, _, _ in m.tensors} - seen)
    if unlisted:
        print(f'warning: tensors missing from the op table: {unlisted}', file=sys.stderr)
        out += ['Tensors in the file that the op table does not mention: ' + ', '.join(f'`{b}`' for b in unlisted),
                '']
    return out


def main() -> None:
    if not 2 <= len(sys.argv) <= 3:
        sys.exit(__doc__)
    paths = [os.path.abspath(p) for p in sys.argv[1:]]
    m = Model(paths)
    gpu = gpu_matmul_types()
    banks = expert_banks(m)

    stem = re.sub(r'\.gguf$', '', re.sub(r'-\d{5}-of-\d{5}\.gguf$', '', Path(paths[0]).name)).lower()
    out_path = REPO / 'docs' / 'reference' / f'{stem}.md'
    args = ' '.join(f'<{Path(p).name}>' for p in paths)
    lines = [f'# {m.meta["general.name"].contents()}: {Path(paths[0]).name}', '',
             f'Generated by `python3 -I tools/gguf_inventory.py {args}` from the GGUF headers. Everything above the '
             'hand-written marker is regenerated; the notes below it are kept.', '']
    for section in (section_files(m), section_metadata(m), section_tensors(m), section_layers(m, banks),
                    section_pools(m, banks), section_sizes(m, banks), section_types(m, gpu), section_ops(m, gpu)):
        lines += section

    hand = '\n## Notes\n\n(to be written by hand)\n'
    if out_path.exists():
        old = out_path.read_text()
        if HAND_MARKER not in old:
            sys.exit(f'{out_path} has no hand-written marker; refusing to overwrite it')
        hand = old.split(HAND_MARKER, 1)[1]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(lines) + '\n' + HAND_MARKER + hand)
    print(out_path)


if __name__ == '__main__':
    main()
