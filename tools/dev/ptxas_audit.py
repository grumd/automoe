#!/usr/bin/env python3
"""Audit CUDA kernel register usage, spilling, and smem across GPU architectures via ptxas.

Usage:
  tools/dev/ptxas_audit.py [--build-dir DIR] [--archs 86,89,120] [--jobs 4]
                           [--reg-delta 32] [--json PATH] [--files PAT ...] [PAT ...]

Cross-compiles matching CUDA translation units from compile_commands.json into a
temporary directory with `-Xptxas=-v` for each target architecture and compares
register counts, spills, stack frames, and shared memory against the baseline
(first) architecture.
"""
import argparse
import concurrent.futures
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

DEFAULT_TUS = [
    "src/kernels/float/gemm.cu",
    "src/kernels/float/mmf.cu",
    "src/kernels/float/mmvf.cu",
    "src/kernels/quant/mmq.cu",
    "src/kernels/quant/mmq_few.cu",
    "src/kernels/quant/mmvq.cu",
    "src/kernels/quant/mxfp4.cu",
]

ENTRY_RE = re.compile(r"Compiling entry function '([^']+)'")
PROPS_RE = re.compile(r"Function properties for (\S+)")
SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+"
    r"(\d+)\s+bytes\s+spill\s+stores,\s+"
    r"(\d+)\s+bytes\s+spill\s+loads"
)
USED_RE = re.compile(r"Used\s+(\d+)\s+registers")
SMEM_RE = re.compile(r"(\d+)\s+bytes\s+smem")

FLAGS_WITH_VALUE = {
    "-o",
    "--output-file",
    "-arch",
    "--gpu-architecture",
    "-code",
    "--gpu-code",
    "-gencode",
    "--generate-code",
    "-MF",
    "-MT",
    "-MQ",
}

FLAGS_STRIP_PREFIX = (
    "-o",
    "--output-file=",
    "-arch=",
    "--gpu-architecture=",
    "-code=",
    "--gpu-code=",
    "-gencode=",
    "--generate-code=",
)

FLAGS_NO_VALUE = {"-c", "--compile", "-MD", "-MMD", "-MP"}


def resolve_build_dir(raw: str) -> Path:
    p = Path(raw)
    if p.exists():
        return p.resolve()
    candidate = REPO_ROOT / raw
    if candidate.exists():
        return candidate.resolve()
    return p.resolve()


def parse_archs(raw: str) -> list[str]:
    archs = []
    for tok in raw.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok.startswith("sm_"):
            tok = tok[3:]
        if not (tok.isdigit() or (len(tok) > 1 and tok[:-1].isdigit() and tok[-1] in ("a", "f"))):
            raise ValueError(f"invalid architecture: {tok!r}")
        if tok not in archs:
            archs.append(tok)
    if not archs:
        raise ValueError("at least one architecture must be specified")
    return archs


def select_entries(cc: list[dict], filters: list[str]) -> list[dict]:
    cu_entries: dict[str, dict] = {}
    for entry in cc:
        f = entry.get("file", "")
        if not f.endswith(".cu"):
            continue
        real = os.path.realpath(f)
        cu_entries.setdefault(real, entry)

    if not filters:
        selected = []
        missing = []
        for rel in DEFAULT_TUS:
            real = os.path.realpath(REPO_ROOT / rel)
            if real in cu_entries:
                selected.append(cu_entries[real])
            else:
                missing.append(rel)
        if missing:
            raise FileNotFoundError(
                "missing default TU(s) in compile_commands.json: " + ", ".join(missing)
            )
        return selected

    src_root = os.path.realpath(REPO_ROOT / "src") + os.sep
    repo_prefix = os.path.realpath(REPO_ROOT) + os.sep
    src_entries = [(p, e) for p, e in cu_entries.items() if p.startswith(src_root)]
    repo_entries = [(p, e) for p, e in cu_entries.items() if p.startswith(repo_prefix)]
    all_entries = list(cu_entries.items())

    for pool in (src_entries, repo_entries, all_entries):
        matched = []
        for path, entry in sorted(pool, key=lambda item: item[0]):
            rel = os.path.relpath(path, REPO_ROOT) if path.startswith(repo_prefix) else path
            if any(pat in path or pat in rel for pat in filters):
                matched.append(entry)
        if matched:
            return matched

    raise FileNotFoundError("no CUDA TUs matched filter(s): " + ", ".join(filters))


def build_nvcc_command(entry: dict, arch: str, out_obj: Path) -> list[str]:
    if "arguments" in entry:
        argv = list(entry["arguments"])
    else:
        argv = shlex.split(entry["command"])

    if argv and os.path.basename(argv[0]) == "ccache" and len(argv) > 1:
        argv = argv[1:]
    cleaned = [argv[0]]
    i = 1
    while i < len(argv):
        arg = argv[i]
        if arg in FLAGS_NO_VALUE:
            i += 1
            continue
        if arg in FLAGS_WITH_VALUE:
            i += 2
            continue
        if any(arg.startswith(pref) for pref in FLAGS_STRIP_PREFIX):
            i += 1
            continue
        cleaned.append(arg)
        i += 1

    cleaned.extend([f"-arch=sm_{arch}", "-Xptxas=-v", "-c", "-o", str(out_obj)])
    return cleaned


def parse_ptxas_output(output: str) -> list[dict]:
    kernels = []
    current = None
    expect_spill_for = None

    for line in output.splitlines():
        m = ENTRY_RE.search(line)
        if m:
            if current is not None:
                kernels.append(current)
            current = {
                "mangled": m.group(1),
                "regs": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "stack_frame": 0,
                "smem": 0,
            }
            expect_spill_for = None
            continue

        if current is None:
            continue

        m = PROPS_RE.search(line)
        if m:
            expect_spill_for = m.group(1)
            continue

        if expect_spill_for == current["mangled"]:
            m = SPILL_RE.search(line)
            if m:
                current["stack_frame"] = int(m.group(1))
                current["spill_stores"] = int(m.group(2))
                current["spill_loads"] = int(m.group(3))
                expect_spill_for = None
                continue

        m = USED_RE.search(line)
        if m:
            current["regs"] = int(m.group(1))
            sm = SMEM_RE.search(line)
            if sm:
                current["smem"] = int(sm.group(1))

    if current is not None:
        kernels.append(current)
    return kernels


def demangle_names(mangled_names: list[str]) -> dict[str, str]:
    unique = sorted(set(mangled_names))
    if not unique:
        return {}
    try:
        proc = subprocess.run(
            ["c++filt"],
            input="\n".join(unique) + "\n",
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            lines = proc.stdout.splitlines()
            if len(lines) == len(unique):
                return dict(zip(unique, lines))
    except OSError:
        pass
    return {name: name for name in unique}


def shorten_kernel_name(demangled: str) -> str:
    s = demangled.strip()
    # Strip trailing parameter list "(...)" while ignoring "(anonymous namespace)".
    if s.endswith(")"):
        depth = 0
        for idx in range(len(s) - 1, -1, -1):
            if s[idx] == ")":
                depth += 1
            elif s[idx] == "(":
                depth -= 1
                if depth == 0:
                    s = s[:idx].strip()
                    break

    # Strip leading return type outside template/paren nesting.
    angle = 0
    paren = 0
    split_at = -1
    for idx, ch in enumerate(s):
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        elif ch == " " and angle == 0 and paren == 0:
            split_at = idx
    if split_at != -1:
        s = s[split_at + 1 :].strip()

    s = s.replace("(anonymous namespace)::", "")
    if s.startswith("am::kernels::"):
        s = s[len("am::kernels::") :]
    return s


def display_tu_path(file_path: str) -> str:
    real = os.path.realpath(file_path)
    repo = os.path.realpath(REPO_ROOT) + os.sep
    if real.startswith(repo):
        return os.path.relpath(real, REPO_ROOT)
    return file_path


def compile_one(task: tuple[int, dict, str, Path]) -> tuple[str, str, list[dict], str | None]:
    idx, entry, arch, tmpdir = task
    out_obj = tmpdir / f"{idx}_sm_{arch}.o"
    cmd = build_nvcc_command(entry, arch, out_obj)
    proc = subprocess.run(
        cmd,
        cwd=entry["directory"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    tu = display_tu_path(entry["file"])
    if proc.returncode != 0:
        return tu, arch, [], proc.stdout.strip() or f"nvcc exited with {proc.returncode}"
    return tu, arch, parse_ptxas_output(proc.stdout), None


def is_spilling(k: dict) -> bool:
    return k["spill_stores"] > 0 or k["spill_loads"] > 0


def format_table(headers: list[str], rows: list[list[str]], right_align: set[int]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cols: list[str]) -> str:
        parts = []
        for i, col in enumerate(cols):
            parts.append(col.rjust(widths[i]) if i in right_align else col.ljust(widths[i]))
        return "  ".join(parts).rstrip()

    lines = [fmt_row(headers), fmt_row(["-" * w for w in widths])]
    lines.extend(fmt_row(row) for row in rows)
    return "\n".join(lines)


def build_report(
    tu_order: list[str],
    archs: list[str],
    results: dict[tuple[str, str], list[dict]],
    reg_delta: int,
) -> tuple[dict, list[dict], list[dict]]:
    all_mangled = [
        k["mangled"] for kernels in results.values() for k in kernels
    ]
    demangled_map = demangle_names(all_mangled)

    for kernels in results.values():
        for k in kernels:
            dem = demangled_map[k["mangled"]]
            k["demangled"] = dem
            k["name"] = shorten_kernel_name(dem)

    base_arch = archs[0]
    summary = []
    flagged = []

    for tu in tu_order:
        per_arch = {}
        base_kernels = {k["demangled"]: k for k in results[(tu, base_arch)]}
        all_names: list[str] = []
        seen_names: set[str] = set()
        for arch in archs:
            for k in results[(tu, arch)]:
                if k["demangled"] not in seen_names:
                    seen_names.add(k["demangled"])
                    all_names.append(k["demangled"])

        for arch in archs:
            kernels = results[(tu, arch)]
            regs = [k["regs"] for k in kernels]
            spills = [k for k in kernels if is_spilling(k)]
            new_spills = [
                k
                for k in spills
                if k["demangled"] not in base_kernels or not is_spilling(base_kernels[k["demangled"]])
            ]
            per_arch[arch] = {
                "kernel_count": len(kernels),
                "min_regs": min(regs) if regs else 0,
                "max_regs": max(regs) if regs else 0,
                "spilling_count": len(spills),
                "new_spills": len(new_spills),
            }
        summary.append({"tu": tu, "archs": per_arch})

        by_arch_name = {
            arch: {k["demangled"]: k for k in results[(tu, arch)]} for arch in archs
        }
        for dem in all_names:
            base_k = by_arch_name[base_arch].get(dem)
            base_regs = base_k["regs"] if base_k else None
            any_spill = any(
                dem in by_arch_name[a] and is_spilling(by_arch_name[a][dem]) for a in archs
            )
            max_jump = 0
            if base_regs is not None:
                for a in archs[1:]:
                    if dem in by_arch_name[a]:
                        max_jump = max(max_jump, by_arch_name[a][dem]["regs"] - base_regs)
            if any_spill or max_jump >= reg_delta:
                reasons = []
                if any_spill:
                    if base_k is not None and not is_spilling(base_k):
                        reasons.append("NEW_SPILL")
                    else:
                        reasons.append("SPILL")
                if max_jump >= reg_delta:
                    reasons.append(f"REG+{max_jump}")
                sample = next(by_arch_name[a][dem] for a in archs if dem in by_arch_name[a])
                flagged.append(
                    {
                        "tu": tu,
                        "kernel": sample["name"],
                        "demangled": dem,
                        "reasons": reasons,
                        "max_reg_delta": max_jump,
                        "archs": {
                            a: by_arch_name[a][dem]
                            for a in archs
                            if dem in by_arch_name[a]
                        },
                    }
                )

    raw_json = {
        "baseline_arch": base_arch,
        "archs": archs,
        "reg_delta_threshold": reg_delta,
        "summary": summary,
        "flagged": flagged,
        "tus": {
            tu: {arch: results[(tu, arch)] for arch in archs} for tu in tu_order
        },
    }
    return raw_json, summary, flagged


def print_report(
    tu_order: list[str],
    archs: list[str],
    summary: list[dict],
    flagged: list[dict],
    reg_delta: int,
) -> None:
    base_arch = archs[0]
    arch_list = ", ".join(f"sm_{a}" for a in archs)
    print(
        f"ptxas_audit: {len(tu_order)} TU(s) x {len(archs)} arch(es) "
        f"({arch_list}; baseline sm_{base_arch}, reg-delta >= {reg_delta})\n"
    )

    headers = ["TU", "Kernels"]
    for a in archs:
        headers.append(f"sm_{a} (base)" if a == base_arch else f"sm_{a}")

    rows = []
    for item in summary:
        counts = [item["archs"][a]["kernel_count"] for a in archs]
        k_str = str(counts[0]) if len(set(counts)) == 1 else "/".join(str(c) for c in counts)
        row = [item["tu"], k_str]
        for a in archs:
            st = item["archs"][a]
            reg_rng = f"{st['min_regs']}-{st['max_regs']}r" if st["kernel_count"] else "-"
            if a == base_arch:
                cell = f"{reg_rng:<8} {st['spilling_count']:>2}sp"
            else:
                cell = f"{reg_rng:<8} {st['spilling_count']:>2}sp (+{st['new_spills']} new)"
            row.append(cell)
        rows.append(row)

    print("=== Summary ===")
    print(format_table(headers, rows, right_align={1}))
    print()

    print(f"=== Spilling Kernels & Register Jumps (>= +{reg_delta} vs sm_{base_arch}) ===")
    if not flagged:
        print(f"None (0 spilling kernels, 0 register jumps >= +{reg_delta}).")
        return

    det_headers = ["TU", "Kernel", "Reason"]
    for a in archs:
        det_headers.append(f"sm_{a}")
    det_rows = []
    for item in flagged:
        base_k = item["archs"].get(base_arch)
        base_regs = base_k["regs"] if base_k else None
        row = [item["tu"], item["kernel"], ",".join(item["reasons"])]
        for a in archs:
            k = item["archs"].get(a)
            if k is None:
                row.append("-")
                continue
            parts = [f"{k['regs']}r"]
            if a != base_arch and base_regs is not None:
                delta = k["regs"] - base_regs
                parts[0] = f"{k['regs']}r({delta:+d})"
            if is_spilling(k):
                parts.append(f"sp={k['spill_stores']}/{k['spill_loads']}B")
            if k["stack_frame"] > 0:
                parts.append(f"stk={k['stack_frame']}B")
            if k["smem"] > 0:
                parts.append(f"smem={k['smem']}B")
            row.append(" ".join(parts))
        det_rows.append(row)

    print(format_table(det_headers, det_rows, right_align=set()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--build-dir",
        default="build/release",
        help="CMake build directory containing compile_commands.json (default: build/release)",
    )
    ap.add_argument(
        "--archs",
        default="86,89,120",
        help="comma-separated SM architectures, first is baseline (default: 86,89,120)",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="parallel nvcc jobs (default: 4)",
    )
    ap.add_argument(
        "--reg-delta",
        type=int,
        default=32,
        help="register increase threshold vs baseline arch to flag (default: 32)",
    )
    ap.add_argument(
        "--files",
        nargs="+",
        default=[],
        help="substring filters for CUDA TUs (defaults to matmul TUs)",
    )
    ap.add_argument(
        "patterns",
        nargs="*",
        help="optional positional substring filters for CUDA TUs",
    )
    ap.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="write full machine-readable results to JSON file",
    )
    args = ap.parse_args()

    try:
        archs = parse_archs(args.archs)
    except ValueError as exc:
        ap.error(str(exc))

    build_dir = resolve_build_dir(args.build_dir)
    cc_path = build_dir / "compile_commands.json"
    if not cc_path.is_file():
        print(f"error: compile_commands.json not found at {cc_path}", file=sys.stderr)
        return 1

    with open(cc_path, encoding="utf-8") as f:
        cc = json.load(f)

    filters = list(args.files) + list(args.patterns)
    try:
        entries = select_entries(cc, filters)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    tu_order = [display_tu_path(e["file"]) for e in entries]
    results: dict[tuple[str, str], list[dict]] = {}
    errors: list[tuple[str, str, str]] = []

    with tempfile.TemporaryDirectory(prefix="ptxas_audit_") as tmp:
        tmpdir = Path(tmp)
        tasks = [
            (idx, entry, arch, tmpdir)
            for idx, entry in enumerate(entries)
            for arch in archs
        ]
        jobs = max(1, min(args.jobs, len(tasks)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            for tu, arch, kernels, err in pool.map(compile_one, tasks):
                if err is not None:
                    errors.append((tu, arch, err))
                else:
                    results[(tu, arch)] = kernels

    if errors:
        for tu, arch, err in errors:
            print(f"error: {tu} [sm_{arch}] failed:\n{err}", file=sys.stderr)
        return 1

    raw_json, summary, flagged = build_report(tu_order, archs, results, args.reg_delta)
    print_report(tu_order, archs, summary, flagged, args.reg_delta)

    if args.json_path:
        out_path = Path(args.json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(raw_json, f, indent=2)
            f.write("\n")
        print(f"\nWrote JSON report to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
