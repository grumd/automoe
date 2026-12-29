#!/usr/bin/env python3
"""Unified benchmark runner and A/B JSONL comparator.

Run mode:
  python3 -I tools/bench/run.py --model qwen4|gemma4|nemochonk|hy_v4_flash [--profile quick|full]
         [--benches decode,prefill,agent] [--gpus 0,1] [--bin build/release/bin/automoe]
         [--extra-args "..."] [--port 18096] [--out FILE.jsonl] [--compare BASELINE.jsonl]
         [--threshold 0.03]

Compare-only mode:
  python3 -I tools/bench/run.py --compare BASELINE.jsonl CANDIDATE.jsonl [--threshold 0.03]

Standard library only; runnable with `python3 -I`.
"""
import argparse
import collections
import json
import shlex
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import dev_env  # noqa: E402
from server_harness import ServerProcess, automoe_model_args, gpu_lock  # noqa: E402

BENCHES = {
    'decode': HERE / 'decode_depth.py',
    'prefill': HERE / 'prefill.py',
    'agent': HERE / 'agent_turns.py',
}

QUICK_ARGS = {
    'decode': ['--depths', '4096,65536', '--tokens', '256', '--repeat', '2'],
    'prefill': ['--sizes', '64,512,4096,16384', '--repeat', '2'],
    'agent': ['--turns', '10', '--repeat', '2'],
}

# metric -> higher_is_better
METRIC_DIRECTION = {
    'decode_tps': True,
    'prefill_tps': True,
    'prefill_tps_rest': True,
    'decode_tps_pooled': True,
    'wall_s': False,
    'ttft_mean_rest_s': False,
}


def _load_grouped(path):
    """Parse a JSONL file and group timed metrics by (bench, bucket, metric)."""
    groups = collections.defaultdict(list)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            run = rec.get('run', rec.get('session'))
            if not (isinstance(run, int) and not isinstance(run, bool)):
                continue
            bench = rec.get('bench')
            if bench == 'decode_depth':
                bucket = str(rec.get('depth'))
                metrics = ('decode_tps',)
            elif bench == 'prefill':
                bucket = str(rec.get('size'))
                metrics = ('prefill_tps', 'ttft_s')
            elif bench == 'agent_turns':
                if rec.get('turn') != 'total':
                    continue
                bucket = 'total'
                metrics = (
                    ('prefill_tps_rest', 'decode_tps_pooled')
                    if rec.get('prefill_tps_rest') is not None
                    else ('wall_s', 'ttft_mean_rest_s')
                )
            else:
                continue
            for m in metrics:
                val = rec.get(m)
                if val is not None:
                    groups[(bench, bucket, m)].append(float(val))
    return groups


def _fmt_val(metric, val):
    if metric.endswith('_s'):
        return f'{val:.3f}'
    return f'{val:.2f}'


def compare_jsonl(baseline_path, candidate_path, threshold=0.03):
    """Compare two benchmark JSONL files and print a Markdown table. Returns exit code."""
    base = _load_grouped(baseline_path)
    cand = _load_grouped(candidate_path)
    keys = sorted(set(base) & set(cand), key=lambda k: (k[0], (0, int(k[1])) if k[1].isdigit() else (1, 0), k[2]))
    if not keys:
        print('No overlapping timed metrics found to compare.', file=sys.stderr)
        return 1
    print('| metric | baseline | candidate | delta% | status |')
    print('|---|---:|---:|---:|---|')
    failed = 0
    for bench, bucket, metric in keys:
        if metric not in METRIC_DIRECTION:
            continue
        b_med = statistics.median(base[(bench, bucket, metric)])
        c_med = statistics.median(cand[(bench, bucket, metric)])
        delta = (c_med - b_med) / b_med if b_med else 0.0
        higher_is_better = METRIC_DIRECTION[metric]
        regressed = (delta < -threshold) if higher_is_better else (delta > threshold)
        if regressed:
            status = 'FAIL'
            failed += 1
        else:
            status = 'PASS'
        label = f'{bench}[{bucket}].{metric}'
        print(f'| `{label}` | {_fmt_val(metric, b_med)} | {_fmt_val(metric, c_med)} | {100 * delta:+.2f}% | {status} |')
    print(f'\nthreshold: {100 * threshold:.1f}%, {len(keys)} metrics, {failed} regressed')
    return 1 if failed else 0


def print_markdown_table(path):
    """Print the docs/models/<family>.md speed table from a benchmark JSONL file."""
    groups = _load_grouped(path)
    def fmt_k(n):
        return f'{n // 1024}k' if n >= 1024 and n % 1024 == 0 else str(n)
    print('| Metric | Median |')
    print('|---|---:|')
    decode_depths = sorted((int(b) for (bn, b, m) in groups if bn == 'decode_depth' and m == 'decode_tps' and b.isdigit()))
    for d in decode_depths:
        tps = statistics.median(groups[('decode_depth', str(d), 'decode_tps')])
        print(f'| Decode @ {fmt_k(d)} | {tps:.1f} tok/s |')
    prefill_sizes = sorted((int(b) for (bn, b, m) in groups if bn == 'prefill' and m == 'prefill_tps' and b.isdigit()))
    for sz in prefill_sizes:
        tps = statistics.median(groups[('prefill', str(sz), 'prefill_tps')])
        ttft = statistics.median(groups[('prefill', str(sz), 'ttft_s')]) if ('prefill', str(sz), 'ttft_s') in groups else None
        suffix = ' (warm)' if sz <= 512 else ''
        if ttft is not None:
            print(f'| Prefill {fmt_k(sz)}{suffix} | {ttft:.2f} s ({tps:,.0f} tok/s) |')
        else:
            print(f'| Prefill {fmt_k(sz)}{suffix} | {tps:,.0f} tok/s |')


def run_benchmarks(args):
    selected = [b.strip() for b in args.benches.split(',') if b.strip()]
    for b in selected:
        if b not in BENCHES:
            raise SystemExit(f'unknown bench {b!r} (known: {", ".join(BENCHES)})')
    binary = Path(args.bin).resolve()
    if not binary.is_file():
        raise SystemExit(f'no binary at {binary}')
    out = Path(args.out).resolve() if args.out else dev_env.data_root() / 'bench' / f'{args.model}_{args.profile}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.out is None:
        out.unlink(missing_ok=True)

    model_args = automoe_model_args(args.model)
    model_file = model_args[1] if len(model_args) > 1 else ''
    gpu_list = [g.strip() for g in args.gpus.split(',') if g.strip()]
    extra = shlex.split(args.extra_args) if args.extra_args else []
    cmd = [
        str(binary), *model_args,
        '--gpus', args.gpus,
        '--host', '127.0.0.1', '--port', str(args.port),
        *extra,
    ]
    cmd_str = shlex.join(cmd)

    with tempfile.NamedTemporaryFile(prefix='automoe_bench_', suffix='.log', delete=False) as tf:
        log_path = Path(tf.name)

    try:
        with gpu_lock():
            with ServerProcess(cmd, args.port, log_path=log_path) as srv:
                for b in selected:
                    profile_args = QUICK_ARGS[b] if args.profile == 'quick' else []
                    b_cmd = [
                        sys.executable, '-I', str(BENCHES[b]),
                        '--url', srv.base_url,
                        '--server', 'automoe',
                        '--model-file', model_file,
                        '--server-cmd', cmd_str,
                        '--gpus', str(len(gpu_list)),
                        '--out', str(out),
                        '--model', args.model,
                        *profile_args,
                    ]
                    print(f'==> running {b}: {shlex.join(b_cmd)}', flush=True)
                    r = subprocess.run(b_cmd)
                    if r.returncode != 0:
                        return r.returncode
    finally:
        log_path.unlink(missing_ok=True)

    print(f'wrote {out}', flush=True)
    if args.markdown:
        print_markdown_table(str(out))
    if args.compare:
        return compare_jsonl(args.compare[0], str(out), args.threshold)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', choices=dev_env.MODEL_NAMES, default='qwen4', help='model family (default qwen4)')
    p.add_argument('--profile', choices=('quick', 'full'), default='quick', help='benchmark profile (default quick)')
    p.add_argument('--benches', default=','.join(BENCHES), help='comma list of benches: decode,prefill,agent')
    p.add_argument('--gpus', default='0,1', help='GPU list passed to automoe --gpus (default 0,1)')
    p.add_argument('--bin', default='build/release/bin/automoe', help='path to automoe binary')
    p.add_argument('--extra-args', default='', help='extra CLI flags for automoe')
    p.add_argument('--port', type=int, default=18096, help='server port (default 18096)')
    p.add_argument('--out', help='JSONL output file (default $AUTOMOE_TEST_DATA/bench/<model>_<profile>.jsonl)')
    p.add_argument('--compare', nargs='+', metavar='JSONL',
                   help='BASELINE.jsonl (after running) or BASELINE.jsonl CANDIDATE.jsonl (compare-only)')
    p.add_argument('--threshold', type=float, default=0.03,
                   help='max allowed relative regression before exit 1 (default 0.03)')
    p.add_argument('--markdown', action='store_true',
                   help='print a docs/models/<family>.md Markdown speed table from the run')
    args = p.parse_args()

    if args.compare is not None:
        if len(args.compare) == 2:
            sys.exit(compare_jsonl(args.compare[0], args.compare[1], args.threshold))
        if len(args.compare) != 1:
            p.error('--compare takes 1 file (with run) or 2 files (compare-only)')
    sys.exit(run_benchmarks(args))


if __name__ == '__main__':
    main()
