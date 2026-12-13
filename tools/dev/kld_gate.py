#!/usr/bin/env python3
"""Check an automoe_kld score directory against the KLD gate (at most 1.02x llama.cpp, pooled and per part).

The gate is: automoe's mean KLD against the BF16 top-K reference is at most 1.02x llama.cpp's on the same
quant, pooled and in every corpus part. The text parts compare with the `q4-fused` run below;
the vision part compares with the q4-vision-<mmproj> run of the same mmproj,
taken from the `mmproj` path in the JSON.

Usage:
    tools/dev/kld_gate.py .temp-data/kld/scores/automoe-candidate
    tools/dev/kld_gate.py <dir> --parts wiki,code        # an iteration subset, pooled is then over those parts
    tools/dev/kld_gate.py <dir> --parts vision           # the vision part of one mmproj run
    tools/dev/kld_gate.py <dir> --record                 # print the markdown table of the result

Exit status: 0 when every present part and the pooled mean pass, 1 otherwise, 2 on a usage or format error.
Python is a developer tool here, as AGENTS.md allows under tools/.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

# UD-Q4_K_XL fused (llama.cpp default), from `tools/kld/kld.py table q4-fused`: the `q4-fused` part means and n.
AUTOMOE_TEST_LLAMA_CPP = {
    "wiki": (0.033959, 49140),
    "code": (0.019843, 98280),
    "text": (0.067983, 102375),
    "chat": (0.049623, 92667),
    "long": (0.129854, 262142),
}
# Vision: llama.cpp on UD-Q4_K_XL + the engram PLE + each mmproj, mean KLD and n on the same 20
# prompts. Filled from tools/kld/kld.py table q4-vision-*; the mmproj basename selects the row.
VISION_LLAMA_CPP = {
    "mmproj-BF16.gguf": {
        "run": "q4-vision-bf16",
        "all": (0.044507490, 2140),
        "images": {
            "IMG_2986": (0.039540055, 606),
            "IMG_5210": (0.054514712, 512),
            "Screenshot_20251224_010306": (0.046813434, 288),
            "Screenshot_20260403_005959": (0.039289291, 481),
            "square_avatar": (0.043449821, 253),
        },
    },
    "mmproj-F16.gguf": {
        "run": "q4-vision-f16",
        "all": (0.051770227, 2140),
        "images": {
            "IMG_2986": (0.045392622, 606),
            "IMG_5210": (0.060217012, 512),
            "Screenshot_20251224_010306": (0.053566811, 288),
            "Screenshot_20260403_005959": (0.052661104, 481),
            "square_avatar": (0.046213495, 253),
        },
    },
    "mmproj-Q8_0.gguf": {
        "run": "q4-vision-q8_0",
        "all": (0.051570614, 2140),
        "images": {
            "IMG_2986": (0.046407172, 606),
            "IMG_5210": (0.059322568, 512),
            "Screenshot_20251224_010306": (0.053766460, 288),
            "Screenshot_20260403_005959": (0.047143516, 481),
            "square_avatar": (0.054167751, 253),
        },
    },
}
GATE = 1.02


def load_scores(scores: pathlib.Path, wanted: list[str] | None) -> list[tuple[str, dict]]:
    rows = []
    for path in sorted(scores.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"kld_gate: {path}: {exc}")
        part = data.get("part", path.stem)
        if wanted is not None and part not in wanted:
            continue
        rows.append((part, data))
    return rows


def vision_table(data: dict) -> dict:
    mmproj = pathlib.Path(data.get("mmproj", "")).name
    if mmproj not in VISION_LLAMA_CPP:
        raise SystemExit(f"kld_gate: no llama.cpp vision reference for mmproj '{mmproj}'")
    return VISION_LLAMA_CPP[mmproj]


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

    rows = load_scores(args.scores, wanted)
    if not rows:
        print(f"kld_gate: no part JSONs in {args.scores} (wanted {wanted})", file=sys.stderr)
        return 2

    failed: list[str] = []
    text_rows = [(part, data) for part, data in rows if part != "vision"]
    vision_rows = [(part, data) for part, data in rows if part == "vision"]

    if text_rows:
        unknown = [part for part, _ in text_rows if part not in AUTOMOE_TEST_LLAMA_CPP]
        if unknown:
            print(f"kld_gate: no llama.cpp reference for {unknown}", file=sys.stderr)
            return 2
        total_n = sum(int(d["all"]["n"]) for _, d in text_rows)
        pooled = sum(int(d["all"]["n"]) * float(d["all"]["kld_mean"]) for _, d in text_rows) / total_n
        pooled_ref = sum(AUTOMOE_TEST_LLAMA_CPP[part][1] * AUTOMOE_TEST_LLAMA_CPP[part][0]
                         for part, _ in text_rows) / total_n
        pooled_ratio = pooled / pooled_ref
        if args.record:
            print("| part | positions | automoe | llama.cpp | ratio | gate |")
            print("|---|---:|---:|---:|---:|---|")
        for part, data in text_rows:
            n = int(data["all"]["n"])
            mean = float(data["all"]["kld_mean"])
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
        else:
            for part, data in text_rows:
                mean = float(data["all"]["kld_mean"])
                ref = AUTOMOE_TEST_LLAMA_CPP[part][0]
                print(f"{part:>6}: {mean:.6f} / {ref:.6f} = {mean / ref:.4f}x")
            print(f"pooled: {pooled:.6f} / {pooled_ref:.6f} = {pooled_ratio:.4f}x")

    for _, data in vision_rows:
        table = vision_table(data)
        ref_mean, ref_n = table["all"]
        n = int(data["all"]["n"])
        mean = float(data["all"]["kld_mean"])
        if (ref_mean, ref_n) == (0.0, 0):
            print(f"kld_gate: VISION_LLAMA_CPP for {pathlib.Path(data['mmproj']).name} is not recorded yet",
                  file=sys.stderr)
            return 2
        if n != ref_n:
            print(f"kld_gate: {n} positions, the reference table has {ref_n}", file=sys.stderr)
            return 2
        if args.record:
            print("\n| mmproj | positions | automoe | llama.cpp | ratio | gate |")
            print("|---|---:|---:|---:|---:|---|")
        ratio = mean / ref_mean
        ok = ratio <= GATE
        if not ok:
            failed.append("vision")
        name = pathlib.Path(data["mmproj"]).name
        if args.record:
            print(f"| {name} | {n:,} | {mean:.6f} | {ref_mean:.6f} | {ratio:.4f} | "
                  f"{'pass' if ok else 'FAIL'} |")
        else:
            print(f"vision: {mean:.6f} / {ref_mean:.6f} = {ratio:.4f}x ({name})")
        images = data.get("groups", {}).get("images", {})
        # The gate is the vision part (pooled); per-image rows are recorded diagnostics:
        # the worst image/question, not an extra sub-part gate.
        if args.record and images:
            print("\n| image | positions | automoe | llama.cpp | ratio | |")
            print("|---|---:|---:|---:|---:|---|")
        for image, stats in images.items():
            imean = float(stats["kld_mean"])
            iref, in_ref = table["images"].get(image, (None, None))
            if iref is None:
                print(f"kld_gate: no llama.cpp vision reference for image {image}", file=sys.stderr)
                return 2
            if int(stats["n"]) != in_ref:
                print(f"kld_gate: image {image}: {stats['n']} positions, the reference has {in_ref}",
                      file=sys.stderr)
                return 2
            iratio = imean / iref
            if args.record:
                print(f"| {image} | {int(stats['n']):,} | {imean:.6f} | {iref:.6f} | {iratio:.4f} | |")
            else:
                print(f"vision/{image}: {imean:.6f} / {iref:.6f} = {iratio:.4f}x (recorded)")

    if failed:
        print(f"kld_gate: FAIL on {', '.join(failed)} (at most {GATE:.2f}x llama.cpp, pooled and per part)")
        return 1
    print(f"kld_gate: pass (at most {GATE:.2f}x llama.cpp, pooled and per part)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
