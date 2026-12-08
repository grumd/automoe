#!/usr/bin/env python3
"""Summarize an nsys `cuda_gpu_trace` CSV: phases, per-device busy time, kernel totals, copy
directions, and how much copy time is exposed rather than hidden under kernels.

Usage: nsys_trace.py TRACE.csv [--top N] [--gap MS] [--phase largest|last|all|N]

The CSV is what `nsys stats --report cuda_gpu_trace --format csv` writes. nsys puts a
NOTICE/Processing preamble before the header, so the parser starts at the `Start (ns)` line.

A trace of a server contains model load before the measured request, so the file is split into
phases at GPU-activity gaps wider than --gap (default 200 ms). Loading, the warm-up request and
the measured request are then separate phases; by default the last phase (the measured request - the
benchmark scripts warm up first) is reported in full and the others get one line each.
"""
import argparse
import collections
import csv
import sys

MB = 1e6


def read_rows(path):
    with open(path, newline="") as f:
        lines = f.readlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Start (ns)"))
    return list(csv.DictReader(lines[start:]))


def device_of(row):
    name = row.get("Device") or ""
    if "(" in name and name.rstrip().endswith(")"):
        return name[name.rindex("(") + 1:-1].strip()
    return name.strip() or "-"


def union_len(intervals):
    """Total length covered by half-open [start, end) intervals."""
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_s is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    if cur_s is not None:
        total += cur_e - cur_s
    return total


def merged(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def overlap_with(intervals, union):
    """Sum of the parts of `intervals` covered by the merged `union` list."""
    total = 0
    j = 0
    for s, e in intervals:
        while j < len(union) and union[j][1] <= s:
            j += 1
        k = j
        while k < len(union) and union[k][0] < e:
            total += min(e, union[k][1]) - max(s, union[k][0])
            k += 1
    return total


class Op:
    __slots__ = ("s", "e", "dev", "is_kernel", "name", "kind", "nbytes")

    def __init__(self, s, e, dev, is_kernel, name, kind, nbytes):
        self.s, self.e, self.dev = s, e, dev
        self.is_kernel, self.name, self.kind, self.nbytes = is_kernel, name, kind, nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--gap", type=float, default=200.0, help="phase gap in ms")
    ap.add_argument("--phase", default="last", help="last|largest|all|N (1-based), default last")
    args = ap.parse_args()

    ops = []
    for r in read_rows(args.trace):
        try:
            s = int(r["Start (ns)"])
            dur = int(r["Duration (ns)"])
        except (KeyError, TypeError, ValueError):
            continue
        name = r.get("Name") or ""
        is_kernel = bool((r.get("GrdX") or "").strip())
        if is_kernel:
            kind, nbytes = "", 0.0
        else:
            src, dst = (r.get("SrcMemKd") or "").strip(), (r.get("DstMemKd") or "").strip()
            kind = name if name.startswith("[CUDA") else f"{src}->{dst}"
            try:
                nbytes = float(r.get("Bytes (MB)") or 0) * 1e6  # nsys writes MB as 1e6 bytes
            except ValueError:
                nbytes = 0.0
        ops.append(Op(s, s + dur, device_of(r), is_kernel, name, kind, nbytes))
    ops.sort(key=lambda o: o.s)

    gap = args.gap * 1e6
    phases, cur, end = [], [], None
    for op in ops:
        if cur and op.s - end > gap:
            phases.append(cur)
            cur = []
        cur.append(op)
        end = max(end, op.e) if end is not None else op.e
    if cur:
        phases.append(cur)

    def kern_ns(phase):
        return sum(o.e - o.s for o in phase if o.is_kernel)

    if args.phase == "all":
        chosen = list(range(len(phases)))
    elif args.phase == "last":
        chosen = [len(phases) - 1]
    elif args.phase == "largest":
        chosen = [max(range(len(phases)), key=lambda i: kern_ns(phases[i]))]
    else:
        chosen = [int(args.phase) - 1]

    for idx, phase in enumerate(phases):
        if idx not in chosen:
            span = (max(o.e for o in phase) - min(o.s for o in phase)) / 1e9
            union = union_len([(o.s, o.e) for o in phase if o.is_kernel]) / 1e9
            print(f"phase {idx + 1}: span {span:6.2f} s, kernel sum {kern_ns(phase) / 1e9:6.2f} s, "
                  f"union {union:6.2f} s")
    print()

    for idx in chosen:
        phase = phases[idx]
        win_s, win_e = min(o.s for o in phase), max(o.e for o in phase)
        window = win_e - win_s
        print(f"phase {idx + 1}: window {window / 1e9:.3f} s, "
              f"kernels {kern_ns(phase) / 1e9:.3f} s")
        for dev in sorted({o.dev for o in phase}):
            dop = [o for o in phase if o.dev == dev]
            d_s, d_e = min(o.s for o in dop), max(o.e for o in dop)
            busy = union_len([(o.s, o.e) for o in dop])
            kern_union = merged([(o.s, o.e) for o in dop if o.is_kernel])
            kern_t = sum(o.e - o.s for o in dop if o.is_kernel)
            print(f"  device {dev}: span {(d_e - d_s) / 1e9:.3f} s, "
                  f"busy {busy / 1e9:.3f} s ({100.0 * busy / (d_e - d_s):.0f}%), "
                  f"idle {(d_e - d_s - busy) / 1e9:.3f} s")
            print(f"    kernels {kern_t / 1e9:.3f} s, union {union_len([(o.s, o.e) for o in dop if o.is_kernel]) / 1e9:.3f} s")

            groups = collections.defaultdict(list)
            for o in dop:
                if not o.is_kernel:
                    groups[o.kind].append(o)
            if groups:
                print("    copies:")
            for kind, g in sorted(groups.items(), key=lambda kv: -sum(o.e - o.s for o in kv[1])):
                ns = sum(o.e - o.s for o in g)
                nbytes = sum(o.nbytes for o in g)
                exposed = ns - sum(overlap_with([(o.s, o.e)], kern_union) for o in g)
                rate = nbytes / (ns / 1e9) / 1e9 if ns else 0.0
                print(f"      {kind:34s} n={len(g):6d} {ns / MB:9.2f} ms {nbytes / 1e9:7.2f} GB "
                      f"{rate:6.2f} GB/s  exposed {exposed / MB:8.2f} ms ({100.0 * exposed / ns:.0f}%)")

            by_name = collections.Counter()
            for o in dop:
                if o.is_kernel:
                    by_name[o.name.split("(")[0].strip()] += o.e - o.s
            if by_name:
                print("    top kernels by total time:")
                for name, ns in by_name.most_common(args.top):
                    print(f"      {ns / MB:9.2f} ms  {100.0 * ns / window:5.1f}%  {name}")
        print()


if __name__ == "__main__":
    sys.exit(main())
