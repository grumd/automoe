#!/usr/bin/env python3
"""Check an automoe_kld score directory against the gate.

The gate is: automoe's mean KLD against the BF16 top-K reference is at most 1.02x llama.cpp's on the same
quant, pooled and in every corpus part. The llama.cpp means are the `q4-fused` run recorded in
docs/reference/kld.md; pass --llama-cpp-q4-k-xl to use another reference table.

Usage:
    tools/dev/kld_gate.py $AUTOMOE_TEST_DATA/kld/scores/automoe-0047
    tools/dev/kld_gate.py <dir> --parts wiki,code        # an iteration subset, pooled is then over those parts
    tools/dev/kld_gate.py <dir> --record                 # print the markdown table for the task Outcome

Exit status: 0 when every present part and the pooled mean pass, 1 otherwise, 2 on a usage or format error.
Python is a developer tool here, as AGENTS.md allows under tools/.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

# UD-Q4_K_XL fused (llama.cpp default), from docs/reference/kld.md: the `q4-fused` part means and n.
AUTOMOE_TEST_LLAMA_CPP = {
    "wiki": (0.033959, 49140),
    "code": (0.019843, 98280),
    "text": (0.067983, 102375),
    "chat": (0.049623, 92667),
    "long": (0.129854, 262142),
}
GATE = 1.02


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", type=pathlib.Path, help="directory of automoe_kld part JSONs")
    ap.add_argument("--parts", default="", help="comma-separated subset (default: every JSON present)")
    ap.add_argument("--record", action="store_true", help="print the markdown table instead of only the verdict")
    args = ap.parse_args()

    if not args.scores.is_dir():
        print(f"kld_gate: {args.scores} is not a directory", file=sys.stderr)
        return 2
    wanted = [p.strip() for p in args.parts.split(",") if p.strip()] or None

    rows = []
    for path in sorted(args.scores.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(f"kld_gate: {path}: {exc}", file=sys.stderr)
            return 2
        part = data.get("part", path.stem)
        if wanted is not None and part not in wanted:
            continue
        n = int(data["all"]["n"])
        mean = float(data["all"]["kld_mean"])
        rows.append((part, n, mean))

    if not rows:
        print(f"kld_gate: no part JSONs in {args.scores} (wanted {wanted})", file=sys.stderr)
        return 2
    unknown = [part for part, _, _ in rows if part not in AUTOMOE_TEST_LLAMA_CPP]
    if unknown:
        print(f"kld_gate: no llama.cpp reference for {unknown}", file=sys.stderr)
        return 2

    total_n = sum(n for _, n, _ in rows)
    pooled = sum(n * mean for _, n, mean in rows) / total_n
    pooled_ref = sum(AUTOMOE_TEST_LLAMA_CPP[part][1] * AUTOMOE_TEST_LLAMA_CPP[part][0] for part, _, _ in rows) / total_n
    # The pooled ratio compares automoe's pooled mean with llama.cpp's pooled mean over the same parts.
    pooled_ratio = pooled / pooled_ref

    if args.record:
        print("| part | positions | automoe | llama.cpp | ratio | gate |")
        print("|---|---:|---:|---:|---:|---|")
    failed = []
    for part, n, mean in rows:
        ref = AUTOMOE_TEST_LLAMA_CPP[part][0]
        ratio = mean / ref
        ok = ratio <= GATE
        if not ok:
            failed.append(part)
        if args.record:
            print(f"| {part} | {n:,} | {mean:.6f} | {ref:.6f} | {ratio:.4f} | {'pass' if ok else 'FAIL'} |")
    ok = pooled_ratio <= GATE
    if not ok:
        failed.append("pooled")
    if args.record:
        print(f"| **pooled** | {total_n:,} | {pooled:.6f} | {pooled_ref:.6f} | {pooled_ratio:.4f} | "
              f"{'pass' if ok else 'FAIL'} |")

    if not args.record:
        for part, n, mean in rows:
            ref = AUTOMOE_TEST_LLAMA_CPP[part][0]
            print(f"{part:>6}: {mean:.6f} / {ref:.6f} = {mean / ref:.4f}x")
        print(f"pooled: {pooled:.6f} / {pooled_ref:.6f} = {pooled_ratio:.4f}x")

    if failed:
        print(f"kld_gate: FAIL on {', '.join(failed)} (at most {GATE:.2f}x llama.cpp, pooled and per part)")
        return 1
    print(f"kld_gate: pass (at most {GATE:.2f}x llama.cpp, pooled and per part)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
