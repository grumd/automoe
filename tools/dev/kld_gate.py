#!/usr/bin/env python3
"""Check an automoe_kld score directory against the KLD gate.

The gate has two forms:

- Quantized/reference-table families (qwen4, gemma4): automoe's mean KLD against the BF16 top-K reference is at
  most 1.02x llama.cpp's on the same quant, pooled and in every corpus part. The text parts compare with the
  family's llama.cpp table below (selected from the `model`/`reference_model` paths in the score JSONs, or with
  --model); the vision part (qwen4) compares with the q4-vision-<mmproj> run of the same mmproj.
- Native/fast baselines (`tools/dev/baselines/<family>.json` or --baseline FILE): each part listed in the baseline
  JSON is checked against the recorded llama.cpp and automoe metrics. This is the clean gate for native models
  (NemoChonk BF16/F16 dense + packed MXFP4), where llama.cpp has no separate quant and its self-KLD is near zero so
  a ratio is ill-conditioned. It also carries the Tier 3 stratified `fast` part (~16k tokens, K=512).

For baseline parts the checks are:
  - vs llama.cpp: mean <= max(1.02 * llama_mean, llama_mean + 0.0005);
    p99 <= max(1.5 * llama_p99, llama_p99 + 0.02) (the fast corpus has chat template/special-token tail spikes,
    so p99 is noisy across ~15k positions); same_top >= min(0.98, llama_same_top - 0.005);
    |PPL - llama_PPL| <= max(0.005 * llama_PPL, 0.02).
  - ratchet vs the recorded automoe baseline: mean <= max(1.02 * baseline_mean, baseline_mean + 0.0005);
    p99 <= max(1.5 * baseline_p99, baseline_p99 + 0.02);
    same_top >= baseline_same_top - 0.005;
    |PPL - baseline_PPL| <= max(0.005 * baseline_PPL, 0.02).

Usage:
    tools/dev/kld_gate.py .temp-data/kld/scores/automoe
    tools/dev/kld_gate.py <dir> --parts wiki,code        # an iteration subset, pooled is then over those parts
    tools/dev/kld_gate.py <dir> --parts fast             # the fast stratified tier
    tools/dev/kld_gate.py <dir> --parts vision           # the vision part of one mmproj run
    tools/dev/kld_gate.py <dir> --model gemma4           # force the gemma4 reference table
    tools/dev/kld_gate.py <dir> --model nemochonk        # the NemoChonk native baseline
    tools/dev/kld_gate.py <dir> --baseline FILE          # explicit baseline JSON
    tools/dev/kld_gate.py <dir> --record                 # print the markdown table of the result

Exit status: 0 when every present part and the pooled mean pass, 1 otherwise, 2 on a usage or format error.
Python is a developer tool here, as AGENTS.md allows under tools/.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
BASELINE_DIR = HERE / "baselines"

# UD-Q4_K_XL fused (llama.cpp default), from `tools/kld/kld.py table q4-fused`: the `q4-fused` part means and n.
AUTOMOE_TEST_LLAMA_CPP = {
    "wiki": (0.033959, 49140),
    "code": (0.019843, 98280),
    "text": (0.067983, 102375),
    "chat": (0.049623, 92667),
    "long": (0.129854, 262142),
}
# Gemma 4 UD-Q4_K_XL fused (llama.cpp default), from `tools/kld/kld.py --model gemma4 table q4-fused`: the
# `q4-fused` part means and n.
GEMMA4_LLAMA_CPP = {
    "wiki": (0.582403, 49140),
    "code": (0.511136, 98280),
    "text": (0.719990, 102375),
    "chat": (0.028471, 84616),
    "long": (0.664903, 262142),
}
# NemoChonk native BF16/F16 dense + packed MXFP4 GGUF: the full-corpus table stays unrecorded (the Tier 3 fast
# baseline in baselines/nemochonk.json is the routine gate; `tools/kld/kld.py --model nemochonk table native-fused`
# fills the full means when a release run is recorded).
NEMOCHONK_LLAMA_CPP = {
    "wiki": (0.0, 49140),
    "code": (0.0, 98280),
    "text": (0.0, 102375),
    "chat": (0.0, 0),
    "long": (0.0, 262142),
}
TEXT_TABLES = {
    "qwen4": ("AUTOMOE_TEST_LLAMA_CPP", AUTOMOE_TEST_LLAMA_CPP),
    "gemma4": ("GEMMA4_LLAMA_CPP", GEMMA4_LLAMA_CPP),
    "nemochonk": ("NEMOCHONK_LLAMA_CPP", NEMOCHONK_LLAMA_CPP),
}
# Native-vs-native KLD is near zero in llama.cpp, so its ratio to llama.cpp is ill-conditioned. A part passes when
# either the 1.02x ratio passes or (for nemochonk when llama.cpp < floor) automoe <= llama.cpp + floor.
ABSOLUTE_KLD_FLOOR = {"nemochonk": 0.010}
# Vision: llama.cpp on UD-Q4_K_XL + the engram PLE + each mmproj, mean KLD and n on the same 12
# prompts (3 open images x 4 questions). Filled from tools/kld/kld.py table q4-vision-*; the mmproj basename selects the row.
VISION_LLAMA_CPP = {
    "mmproj-BF16.gguf": {
        "run": "q4-vision-bf16",
        "all": (0.042106603, 2330),
        "images": {
            "kinsey_mess_hall": (0.056951612, 690),
            "san_juan_valley": (0.048013623, 800),
            "tornado_count_2019": (0.024286755, 840),
        },
    },
    "mmproj-F16.gguf": {
        "run": "q4-vision-f16",
        "all": (0.039944706, 2330),
        "images": {
            "kinsey_mess_hall": (0.055283334, 690),
            "san_juan_valley": (0.043485510, 800),
            "tornado_count_2019": (0.023972926, 840),
        },
    },
    "mmproj-Q8_0.gguf": {
        "run": "q4-vision-q8_0",
        "all": (0.046231274, 2330),
        "images": {
            "kinsey_mess_hall": (0.062104054, 690),
            "san_juan_valley": (0.052418916, 800),
            "tornado_count_2019": (0.027299926, 840),
        },
    },
}
GATE = 1.02


def passes(mean: float, ref: float, family: str) -> bool:
    """The 1.02x gate with the family's absolute KLD floor when llama.cpp's own mean is tiny."""
    if ref > 0.0 and mean / ref <= GATE:
        return True
    floor = ABSOLUTE_KLD_FLOOR.get(family)
    return floor is not None and 0.0 < ref < floor and mean <= ref + floor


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


def score_family(data: dict) -> str | None:
    """Model family from the score JSON's model/reference_model paths, or None when neither names one."""
    paths = " ".join(str(data.get(k, "")) for k in ("model", "reference_model")).lower()
    if "nemochonk" in paths or "nemochonk" in str(data.get("arch", "")).lower():
        return "nemochonk"
    if "gemma" in paths:
        return "gemma4"
    if "qwen" in paths:
        return "qwen4"
    return None


def select_family(rows: list[tuple[str, dict]], explicit: str | None) -> str:
    """The family table to use: --model if given, else the families the score JSONs name, default qwen4."""
    if explicit:
        return explicit
    found = {f for f in (score_family(data) for _, data in rows) if f}
    if len(found) > 1:
        print(f"kld_gate: the score JSONs mix model families {sorted(found)}; pass --model", file=sys.stderr)
        raise SystemExit(2)
    return found.pop() if found else "qwen4"


def vision_table(data: dict) -> dict:
    mmproj = pathlib.Path(data.get("mmproj", "")).name
    if mmproj not in VISION_LLAMA_CPP:
        raise SystemExit(f"kld_gate: no llama.cpp vision reference for mmproj '{mmproj}'")
    return VISION_LLAMA_CPP[mmproj]


def load_baseline(path: pathlib.Path | None, family: str) -> dict | None:
    if path is not None:
        if not path.is_file():
            raise SystemExit(f"kld_gate: baseline file not found: {path}")
    else:
        path = BASELINE_DIR / f"{family}.json"
        if not path.is_file():
            return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"kld_gate: {path}: {exc}")
    if data.get("family", family) != family:
        raise SystemExit(f"kld_gate: {path} is for family {data.get('family')!r}, not {family}")
    return data


def _metrics(d: dict) -> dict[str, float]:
    return {k: float(d[k]) for k in ("kld_mean", "kld_p99", "same_top", "ppl") if k in d}


def gate_baseline(part: str, data: dict, base: dict, record: bool) -> bool:
    """Checks one baseline part against its recorded llama.cpp and automoe metrics; returns the verdict."""
    a = _metrics(data["all"])
    n = int(data["all"]["n"])
    if "n" in base and int(base["n"]) != n:
        print(f"kld_gate: {part}: {n} positions, the baseline has {base['n']}", file=sys.stderr)
        raise SystemExit(2)
    failures: list[str] = []
    notes: list[str] = []

    if "llama" in base:
        ref = base["llama"]
        mean, ref_mean = a["kld_mean"], float(ref["kld_mean"])
        mean_ok = mean <= max(ref_mean * GATE, ref_mean + 0.0005)
        p99_ok = a["kld_p99"] <= max(float(ref["kld_p99"]) * 1.5, float(ref["kld_p99"]) + 0.02)
        same_ok = a["same_top"] >= min(0.98, float(ref["same_top"]) - 0.005)
        ppl_ok = abs(a["ppl"] - float(ref["ppl"])) <= max(0.005 * abs(float(ref["ppl"])), 0.02)
        for ok, name in ((mean_ok, "mean"), (p99_ok, "p99"), (same_ok, "same_top"), (ppl_ok, "ppl")):
            if not ok:
                failures.append(f"llama.{name}")
        notes.append(f"llama mean {ref_mean:.6f} ratio {mean / ref_mean:.4f}, p99 {ref['kld_p99']:.6f}, "
                     f"same_top {ref['same_top']:.4f}, ppl {ref['ppl']:.4f}")

    if "automoe" in base:
        ref = base["automoe"]
        mean, ref_mean = a["kld_mean"], float(ref["kld_mean"])
        mean_ok = mean <= max(ref_mean * GATE, ref_mean + 0.0005)
        p99_ok = a["kld_p99"] <= max(float(ref["kld_p99"]) * 1.5, float(ref["kld_p99"]) + 0.02)
        same_ok = a["same_top"] >= float(ref["same_top"]) - 0.005
        ppl_ok = abs(a["ppl"] - float(ref["ppl"])) <= max(0.005 * abs(float(ref["ppl"])), 0.02)
        for ok, name in ((mean_ok, "mean"), (p99_ok, "p99"), (same_ok, "same_top"), (ppl_ok, "ppl")):
            if not ok:
                failures.append(f"ratchet.{name}")
        notes.append(f"automoe baseline mean {ref_mean:.6f} ratio {mean / ref_mean:.4f}")

    ok = not failures
    if record:
        llama = base.get("llama", base.get("automoe"))
        ref_mean = float(llama["kld_mean"]) if llama else 0.0
        ratio = f"{a['kld_mean'] / ref_mean:.4f}" if ref_mean else "-"
        print(f"| {part} | {n:,} | {a['kld_mean']:.6f} | {ref_mean:.6f} | {ratio} | {a['kld_p99']:.6f} | "
              f"{100 * a['same_top']:.2f}% | {a['ppl']:.4f} | {'pass' if ok else 'FAIL'} |")
    else:
        print(f"{part:>6}: mean {a['kld_mean']:.6f} p99 {a['kld_p99']:.6f} same_top {100 * a['same_top']:.2f}% "
              f"ppl {a['ppl']:.4f} ({'; '.join(notes)})" + (f" FAIL {', '.join(failures)}" if failures else ""))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", type=pathlib.Path, help="directory of automoe_kld part JSONs")
    ap.add_argument("--parts", default="", help="comma-separated subset (default: every JSON present)")
    ap.add_argument("--model", choices=("qwen4", "gemma4", "nemochonk"), default=None,
                    help="model family of the reference/baseline (default: infer from the score JSONs)")
    ap.add_argument("--baseline", type=pathlib.Path, default=None,
                    help="baseline JSON (default: tools/dev/baselines/<family>.json when present)")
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
    family = select_family(rows, args.model)
    baseline = load_baseline(args.baseline, family)
    base_parts = baseline.get("parts", {}) if baseline else {}
    table_name, table = TEXT_TABLES[family]

    baseline_rows = [(part, data) for part, data in text_rows if part in base_parts]
    table_rows = [(part, data) for part, data in text_rows if part not in base_parts]

    pooled_n = 0
    pooled_sum = 0.0
    pooled_ref = 0.0

    if baseline_rows:
        if args.record:
            print("| part | positions | automoe mean | llama mean | ratio | p99 | same top | PPL | gate |")
            print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for part, data in baseline_rows:
            ok = gate_baseline(part, data, base_parts[part], args.record)
            if not ok:
                failed.append(part)
            n = int(data["all"]["n"])
            pooled_n += n
            pooled_sum += n * float(data["all"]["kld_mean"])
            b = base_parts[part].get("llama", base_parts[part].get("automoe"))
            pooled_ref += n * float(b["kld_mean"])

    if table_rows:
        unknown = [part for part, _ in table_rows if part not in table]
        if unknown:
            print(f"kld_gate: no {family} llama.cpp reference for {unknown}", file=sys.stderr)
            return 2
        for part, data in table_rows:
            ref_mean, ref_n = table[part]
            if ref_mean == 0.0 or ref_n == 0:
                hint = (f"`tools/kld/kld.py --model {family} fast` (baseline) or "
                        f"`tools/kld/kld.py --model {family} table native-fused` (full parts)")
                print(f"kld_gate: {table_name} for {part} is not recorded yet: {hint}", file=sys.stderr)
                return 2
            n = int(data["all"]["n"])
            if n != ref_n:
                print(f"kld_gate: {part}: {n} positions, the {family} reference table has {ref_n}", file=sys.stderr)
                return 2
        total_n = sum(int(d["all"]["n"]) for _, d in table_rows)
        if args.record:
            print("| part | positions | automoe | llama.cpp | ratio | gate |")
            print("|---|---:|---:|---:|---:|---|")
        for part, data in table_rows:
            n = int(data["all"]["n"])
            mean = float(data["all"]["kld_mean"])
            ref = table[part][0]
            ratio = mean / ref
            ok = passes(mean, ref, family)
            if not ok:
                failed.append(part)
            if args.record:
                print(f"| {part} | {n:,} | {mean:.6f} | {ref:.6f} | {ratio:.4f} | {'pass' if ok else 'FAIL'} |")
            else:
                print(f"{part:>6}: {mean:.6f} / {ref:.6f} = {ratio:.4f}x")
            pooled_n += n
            pooled_sum += n * mean
            pooled_ref += n * ref

    if pooled_n > 0:
        pooled = pooled_sum / pooled_n
        pooled_ref_mean = pooled_ref / pooled_n
        # Native baseline parts are gated per part above; pooled uses the same relative rule with the native slack.
        if baseline_rows and not table_rows:
            ok_pooled = pooled <= max(pooled_ref_mean * GATE, pooled_ref_mean + 0.0005)
        else:
            ok_pooled = passes(pooled, pooled_ref_mean, family)
        if not ok_pooled:
            failed.append("pooled")
        if args.record:
            if baseline_rows and not table_rows:
                print(f"| **pooled** | {pooled_n:,} | {pooled:.6f} | {pooled_ref_mean:.6f} | "
                      f"{pooled / pooled_ref_mean:.4f} | | | | {'pass' if ok_pooled else 'FAIL'} |")
            else:
                print(f"| **pooled** | {pooled_n:,} | {pooled:.6f} | {pooled_ref_mean:.6f} | "
                      f"{pooled / pooled_ref_mean:.4f} | {'pass' if ok_pooled else 'FAIL'} |")
        else:
            print(f"pooled: {pooled:.6f} / {pooled_ref_mean:.6f} = {pooled / pooled_ref_mean:.4f}x")

    for _, data in vision_rows:
        if family != "qwen4":
            print(f"kld_gate: {family} has no vision reference table", file=sys.stderr)
            return 2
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

    if baseline_rows and not table_rows and not vision_rows:
        limit = "native/fast baseline bounds (mean/p99/same-top/PPL and automoe ratchet)"
    else:
        limit = f"at most {GATE:.2f}x llama.cpp, pooled and per part"
    if failed:
        print(f"kld_gate: FAIL on {', '.join(failed)} ({limit})")
        return 1
    print(f"kld_gate: pass ({limit})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
