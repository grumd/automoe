#!/usr/bin/env python3
"""One-command GPU matmul benchmark & regression-triage harness.

Runs `kernels_matmul_bench` suites under `/tmp/automoe-gpu.lock`, optionally runs
`ctest --preset fast` first, collects GPU/CUDA/git metadata, summarizes per-suite
ratios against ggml, and prints a concise Markdown triage report (with optional
JSON + Markdown output files).

Standard library only; runnable with `python3 -I`.
"""

import argparse
import contextlib
import datetime
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

SUITES = {
    "float": "float matmul speed vs ggml",
    "float_crossover": "float matmul crossover",
    "quant": "matmul speed vs ggml",
    "quant_crossover": "quant matmul crossover",
    "few_row": "few-row matmul speed vs ggml",
    "mxfp4": "mxfp4 matmul speed vs ggml",
}

DEFAULT_SUITES = ["float", "mxfp4", "quant", "quant_crossover"]
DEFAULT_TYPES = ["Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_XS"]
DEFAULT_LOCK_FILE = "/tmp/automoe-gpu.lock"

STANDARD_ROW_RE = re.compile(
    r"^\s*(matmul(?:_ids)?)\s+(\S+)\s+(\d+)->(\d+)\s+(\d+)\s+"
    r"([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s*$"
)
CROSSOVER_ROW_RE = re.compile(
    r"^\s*([A-Za-z0-9_]+)\s+(\d+)->(\d+)\s+(\d+)\s+"
    r"([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)\s*$"
)
CTEST_SUMMARY_RE = re.compile(
    r"(\d+)% tests passed,\s+(\d+) tests failed out of (\d+)"
)
CTEST_FAILED_RE = re.compile(r"^\s*\d+\s+-\s+(\S+)\s+\((?!Not Run\))", re.MULTILINE)


@contextlib.contextmanager
def gpu_lock(lock_path: Path):
    """Acquire an exclusive flock on `lock_path`, notifying stderr if waiting."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"waiting for {lock_path}", file=sys.stderr, flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def resolve_build_dir(raw: str) -> Path:
    p = Path(raw)
    if p.exists():
        return p.resolve()
    candidate = REPO_ROOT / raw
    if candidate.exists():
        return candidate.resolve()
    return p.resolve()


def run_capture(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except OSError as exc:
        return 127, "", str(exc)


def make_gpu_slug(gpu_name: str) -> str:
    s = gpu_name.lower()
    for prefix in ("nvidia geforce ", "nvidia "):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    slug = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return slug or "unknown_gpu"


def parse_cc_major(compute_cap: str) -> int | None:
    m = re.match(r"^\s*(\d+)", compute_cap or "")
    return int(m.group(1)) if m else None


def collect_gpu_metadata() -> dict:
    rc, out, err = run_capture([
        "nvidia-smi",
        "--query-gpu=name,compute_cap,memory.total,driver_version",
        "--format=csv,noheader",
    ])
    gpus = []
    if rc == 0:
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpus.append({
                    "name": parts[0],
                    "compute_cap": parts[1],
                    "vram": parts[2],
                    "driver_version": parts[3],
                })
    # kernels_matmul_bench targets device 0 (within CUDA_VISIBLE_DEVICES if set).
    idx = 0
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        first = cvd.split(",")[0].strip()
        if first.isdigit():
            cand = int(first)
            if 0 <= cand < len(gpus):
                idx = cand
    primary = dict(gpus[idx]) if gpus else {
        "name": "unknown",
        "compute_cap": "unknown",
        "vram": "unknown",
        "driver_version": "unknown",
    }
    if rc != 0 and err.strip():
        primary["error"] = err.strip()
    primary["slug"] = make_gpu_slug(primary["name"])
    primary["cc_major"] = parse_cc_major(primary["compute_cap"])
    primary["all_gpus"] = gpus
    return primary


def collect_cuda_version() -> str:
    rc, out, err = run_capture(["nvcc", "--version"])
    text = out + "\n" + err
    if rc != 0:
        return "unknown"
    m = re.search(r"release\s+([\d.]+),\s*V([\d.]+)", text)
    if m:
        return f"{m.group(1)} (V{m.group(2)})"
    m = re.search(r"release\s+([\d.]+)", text)
    return m.group(1) if m else "unknown"


def collect_git_metadata() -> dict:
    rc_sha, sha, _ = run_capture(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT)
    rc_branch, branch, _ = run_capture(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT)
    rc_stat, status, _ = run_capture(["git", "status", "--porcelain"], cwd=REPO_ROOT)
    return {
        "sha": sha.strip() if rc_sha == 0 and sha.strip() else "unknown",
        "branch": branch.strip() if rc_branch == 0 and branch.strip() else "unknown",
        "dirty": bool(status.strip()) if rc_stat == 0 else None,
    }


def collect_metadata(build_dir: Path, suites: list[str], types_filter: list[str] | None, threshold: float) -> dict:
    gpu = collect_gpu_metadata()
    cuda_version = collect_cuda_version()
    git = collect_git_metadata()
    ts_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "timestamp_utc": ts_utc,
        "gpu": gpu,
        "cuda_version": cuda_version,
        "git": git,
        "build_dir": str(build_dir),
        "suites": suites,
        "types_filter": types_filter,
        "regress_threshold": threshold,
    }


def is_f32_tf32_vs_fp32(row: dict, cc_major: int | None) -> bool:
    """True for F32 dense matmuls >= 4 tokens where ggml uses TF32 and automoe stays FP32."""
    if row.get("type") != "F32" or row.get("tok", 0) < 4:
        return False
    # TF32 tensor cores exist on Ampere+ (SM >= 8.0); if CC is unknown, still flag conservatively.
    return cc_major is None or cc_major >= 8


def parse_standard_rows(output: str, suite: str, cc_major: int | None) -> list[dict]:
    rows = []
    for line in output.splitlines():
        m = STANDARD_ROW_RE.match(line)
        if not m:
            continue
        op, qtype, n_in, n_out, tok, ggml_us, ours_us, ratio = m.groups()
        row = {
            "suite": suite,
            "op": op,
            "type": qtype,
            "shape": f"{n_in}->{n_out}",
            "n_in": int(n_in),
            "n_out": int(n_out),
            "tok": int(tok),
            "ggml_us": float(ggml_us),
            "ours_us": float(ours_us),
            "ratio": float(ratio),
        }
        row["f32_tf32_vs_fp32"] = is_f32_tf32_vs_fp32(row, cc_major)
        rows.append(row)
    return rows


def parse_crossover_rows(output: str, suite: str) -> list[dict]:
    rows = []
    for line in output.splitlines():
        m = CROSSOVER_ROW_RE.match(line)
        if not m:
            continue
        qtype, n_in, n_out, tok, mmvf_us, mmf_us, gemm_us = m.groups()
        rows.append({
            "suite": suite,
            "type": qtype,
            "shape": f"{n_in}->{n_out}",
            "n_in": int(n_in),
            "n_out": int(n_out),
            "tok": int(tok),
            "mmvf_us": float(mmvf_us),
            "mmf_us": float(mmf_us),
            "gemm_us": float(gemm_us),
        })
    return rows


def run_fast_tests() -> dict:
    t0 = time.monotonic()
    proc = subprocess.run(
        ["ctest", "--preset", "fast"],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - t0
    out = proc.stdout or ""
    m = CTEST_SUMMARY_RE.search(out)
    summary_line = m.group(0) if m else f"exit code {proc.returncode}"
    failed_tests = CTEST_FAILED_RE.findall(out) if proc.returncode != 0 else []
    return {
        "ran": True,
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "duration_s": round(elapsed, 2),
        "summary": summary_line,
        "failed_tests": failed_tests,
    }


def run_suite(
    bench_bin: Path,
    suite: str,
    types_filter: list[str] | None,
    cc_major: int | None,
) -> dict:
    case_name = SUITES[suite]
    env = os.environ.copy()
    if types_filter is None:
        env.pop("AUTOMOE_BENCH_TYPES", None)
    else:
        env["AUTOMOE_BENCH_TYPES"] = ",".join(types_filter)

    cmd = [str(bench_bin), f"-tc={case_name}"]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - t0
    output = proc.stdout or ""
    if suite == "float_crossover":
        rows = parse_crossover_rows(output, suite)
    else:
        rows = parse_standard_rows(output, suite, cc_major)

    result = {
        "suite": suite,
        "test_case": case_name,
        "returncode": proc.returncode,
        "duration_s": round(elapsed, 2),
        "kind": "crossover" if suite == "float_crossover" else "comparison",
        "rows": rows,
    }
    if proc.returncode != 0:
        tail = "\n".join(output.splitlines()[-20:])
        result["error_tail"] = tail
    return result


def geomean(values: list[float]) -> float | None:
    pos = [v for v in values if v > 0.0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def summarize_suite(suite_res: dict, threshold: float) -> dict:
    rows = suite_res["rows"]
    if suite_res["kind"] == "crossover":
        return {
            "suite": suite_res["suite"],
            "kind": "crossover",
            "count": len(rows),
            "excluded_f32_tf32": 0,
            "geomean_ratio": None,
            "min_ratio": None,
            "max_ratio": None,
            "regress_count": None,
            "duration_s": suite_res["duration_s"],
            "returncode": suite_res["returncode"],
        }
    excluded_tf32 = [r for r in rows if r.get("f32_tf32_vs_fp32")]
    active = [r for r in rows if not r.get("f32_tf32_vs_fp32")]
    ratios = [r["ratio"] for r in active]
    return {
        "suite": suite_res["suite"],
        "kind": "comparison",
        "count": len(active),
        "total_rows": len(rows),
        "excluded_f32_tf32": len(excluded_tf32),
        "geomean_ratio": geomean(ratios),
        "min_ratio": min(ratios) if ratios else None,
        "max_ratio": max(ratios) if ratios else None,
        "regress_count": sum(1 for r in ratios if r > threshold),
        "duration_s": suite_res["duration_s"],
        "returncode": suite_res["returncode"],
    }


def collect_regressions(suite_results: list[dict], threshold: float) -> tuple[list[dict], list[dict]]:
    """Return (actionable_regressions, excluded_f32_tf32_regressions) sorted worst-first."""
    actionable = []
    excluded = []
    for sr in suite_results:
        if sr["kind"] != "comparison":
            continue
        for row in sr["rows"]:
            if row["ratio"] > threshold:
                if row.get("f32_tf32_vs_fp32"):
                    excluded.append(row)
                else:
                    actionable.append(row)
    actionable.sort(key=lambda r: r["ratio"], reverse=True)
    excluded.sort(key=lambda r: r["ratio"], reverse=True)
    return actionable, excluded


def fmt_ratio(val: float | None) -> str:
    return "-" if val is None else f"{val:.3f}"


def render_markdown(
    metadata: dict,
    fast_tests: dict | None,
    suite_results: list[dict],
    summaries: list[dict],
    regressions: list[dict],
    excluded_f32: list[dict],
) -> str:
    gpu = metadata["gpu"]
    git = metadata["git"]
    threshold = metadata["regress_threshold"]
    dirty_suffix = " (dirty)" if git.get("dirty") else ""
    types_desc = "ALL" if metadata["types_filter"] is None else ", ".join(metadata["types_filter"])

    lines = [
        "# GPU Matmul Benchmark & Regression Report",
        "",
        "## 1. Hardware & Build Metadata",
        "",
        f"- **Timestamp (UTC):** {metadata['timestamp_utc']}",
        f"- **GPU:** {gpu['name']} (CC {gpu['compute_cap']}, {gpu['vram']}, driver {gpu['driver_version']})",
        f"- **CUDA (nvcc):** {metadata['cuda_version']}",
        f"- **Git:** `{git['sha']}`{dirty_suffix} on `{git['branch']}`",
        f"- **Build dir:** `{metadata['build_dir']}`",
        f"- **Suites:** {', '.join(f'`{s}`' for s in metadata['suites'])}",
        f"- **Quant types filter:** {types_desc}",
        f"- **Regression threshold:** `ratio > {threshold:.3f}`",
        "",
        "## 2. Fast Tests (`ctest --preset fast`)",
        "",
    ]

    if fast_tests is None:
        lines.append("- **Status:** SKIPPED (pass `--run-fast-tests` to enable)")
    else:
        status = "PASS" if fast_tests["passed"] else f"FAIL (rc={fast_tests['returncode']})"
        lines.append(f"- **Status:** {status} — {fast_tests['summary']} ({fast_tests['duration_s']:.1f}s)")
        if fast_tests["failed_tests"]:
            lines.append(f"- **Failed tests:** {', '.join(f'`{t}`' for t in fast_tests['failed_tests'])}")

    lines.extend([
        "",
        "## 3. Per-Suite Summary",
        "",
        f"| suite | rows | geomean ratio | min ratio | max ratio | > {threshold:.3f} | duration | status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])

    total_excluded_tf32 = 0
    for s in summaries:
        total_excluded_tf32 += s["excluded_f32_tf32"]
        status = "OK" if s["returncode"] == 0 else f"ERR({s['returncode']})"
        regress_str = "-" if s["regress_count"] is None else str(s["regress_count"])
        count_str = str(s["count"]) if not s["excluded_f32_tf32"] else f"{s['count']}*"
        lines.append(
            f"| {s['suite']} | {count_str} | {fmt_ratio(s['geomean_ratio'])} | "
            f"{fmt_ratio(s['min_ratio'])} | {fmt_ratio(s['max_ratio'])} | "
            f"{regress_str} | {s['duration_s']:.1f}s | {status} |"
        )

    if total_excluded_tf32 > 0:
        lines.extend([
            "",
            f"*\\* Excludes {total_excluded_tf32} F32 (`tok >= 4`) rows where ggml uses TF32 tensor cores "
            "and automoe intentionally stays in FP32.*",
        ])

    for sr in suite_results:
        if sr["returncode"] != 0 and sr.get("error_tail"):
            lines.extend([
                "",
                f"> **Warning:** suite `{sr['suite']}` exited with {sr['returncode']}:",
                "> ```",
                *[f"> {ln}" for ln in sr["error_tail"].splitlines()],
                "> ```",
            ])

    lines.extend([
        "",
        f"## 4. Rows with `ratio > {threshold:.3f}` (worst-first)",
        "",
    ])

    if regressions:
        lines.extend([
            "| suite | op | type | shape | tok | ggml us | ours us | ratio |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ])
        for r in regressions:
            lines.append(
                f"| {r['suite']} | {r['op']} | {r['type']} | {r['shape']} | "
                f"{r['tok']} | {r['ggml_us']:.1f} | {r['ours_us']:.1f} | {r['ratio']:.3f} |"
            )
    else:
        lines.append(f"No rows exceeded `ratio > {threshold:.3f}`.")

    if excluded_f32:
        min_ex = min(r["ratio"] for r in excluded_f32)
        max_ex = max(r["ratio"] for r in excluded_f32)
        lines.extend([
            "",
            f"> **Note:** Excluded {len(excluded_f32)} F32 (`tok >= 4`) rows with `ratio > {threshold:.3f}` "
            f"(ratios {min_ex:.3f}..{max_ex:.3f}) where ggml uses TF32 tensor cores and automoe "
            "intentionally stays FP32.",
        ])

    lines.append("")
    return "\n".join(lines)


def parse_suites(raw: str) -> list[str]:
    suites = []
    for tok in raw.split(","):
        s = tok.strip()
        if not s:
            continue
        if s not in SUITES:
            valid = ", ".join(SUITES.keys())
            raise argparse.ArgumentTypeError(f"unknown suite {s!r} (valid: {valid})")
        if s not in suites:
            suites.append(s)
    if not suites:
        raise argparse.ArgumentTypeError("at least one suite must be specified")
    return suites


def parse_types(raw: str) -> list[str]:
    types = [t.strip() for t in raw.split(",") if t.strip()]
    if not types:
        raise argparse.ArgumentTypeError("at least one quant type must be specified (or pass --all-types)")
    return types


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Run GPU matmul benchmarks against ggml and emit a regression-triage report."
    )
    ap.add_argument(
        "--build-dir",
        default="build/release",
        help="CMake build directory containing bin/kernels_matmul_bench (default: build/release)",
    )
    ap.add_argument(
        "--types",
        default=",".join(DEFAULT_TYPES),
        help="Comma-separated quant types via AUTOMOE_BENCH_TYPES "
        f"(default: {','.join(DEFAULT_TYPES)})",
    )
    ap.add_argument(
        "--all-types",
        action="store_true",
        help="Clear AUTOMOE_BENCH_TYPES filter and run all quant types",
    )
    ap.add_argument(
        "--suites",
        default=",".join(DEFAULT_SUITES),
        help="Comma-separated subset of "
        f"{','.join(SUITES.keys())} (default: {','.join(DEFAULT_SUITES)})",
    )
    ap.add_argument(
        "--run-fast-tests",
        action="store_true",
        help="Run `ctest --preset fast` before benchmarks and record pass/fail",
    )
    ap.add_argument(
        "--regress-threshold",
        type=float,
        default=1.05,
        help="Highlight rows with ratio > threshold (default: 1.05)",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Optional directory to write <gpu_slug>_<git_sha>.json and .md",
    )
    ap.add_argument(
        "--lock-file",
        default=DEFAULT_LOCK_FILE,
        help=f"GPU lock file for exclusive flock (default: {DEFAULT_LOCK_FILE})",
    )
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()

    try:
        suites = parse_suites(args.suites)
        types_filter = None if args.all_types else parse_types(args.types)
    except argparse.ArgumentTypeError as exc:
        ap.error(str(exc))

    build_dir = resolve_build_dir(args.build_dir)
    bench_bin = build_dir / "bin" / "kernels_matmul_bench"
    if not bench_bin.is_file() or not os.access(bench_bin, os.X_OK):
        print(f"error: benchmark binary not found or not executable: {bench_bin}", file=sys.stderr)
        print("hint: build it with `cmake --build --preset release --target kernels_matmul_bench`", file=sys.stderr)
        return 2

    metadata = collect_metadata(build_dir, suites, types_filter, args.regress_threshold)
    cc_major = metadata["gpu"]["cc_major"]

    fast_tests = None
    suite_results = []
    with gpu_lock(Path(args.lock_file)):
        if args.run_fast_tests:
            print("running ctest --preset fast ...", file=sys.stderr, flush=True)
            fast_tests = run_fast_tests()
        for suite in suites:
            print(f"running suite {suite} ({SUITES[suite]}) ...", file=sys.stderr, flush=True)
            suite_results.append(run_suite(bench_bin, suite, types_filter, cc_major))

    summaries = [summarize_suite(sr, args.regress_threshold) for sr in suite_results]
    regressions, excluded_f32 = collect_regressions(suite_results, args.regress_threshold)

    md_report = render_markdown(metadata, fast_tests, suite_results, summaries, regressions, excluded_f32)
    print(md_report)

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{metadata['gpu']['slug']}_{metadata['git']['sha']}"
        json_path = out_dir / f"{stem}.json"
        md_path = out_dir / f"{stem}.md"
        payload = {
            "metadata": metadata,
            "fast_tests": fast_tests,
            "summaries": summaries,
            "regressions": regressions,
            "excluded_f32_tf32_regressions": excluded_f32,
            "suites": suite_results,
        }
        json_path.write_text(json.dumps(payload, indent=2) + "\n")
        md_path.write_text(md_report)
        print(f"wrote {json_path} and {md_path}", file=sys.stderr)

    any_bench_error = any(sr["returncode"] != 0 for sr in suite_results)
    if any_bench_error or (fast_tests is not None and not fast_tests["passed"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
