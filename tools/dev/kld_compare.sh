#!/usr/bin/env bash
# Compare llama.cpp and automoe on the same GGUF against the BF16 top-K KLD reference.
#
# Both engines are scored against $AUTOMOE_TEST_DATA/kld/ref, part by part, and the table reports the ratio of
# automoe's mean KLD to llama.cpp's. The gate is 1.02x, pooled and per part.
#
# The first --model path (sorted) is the main GGUF passed to both engines; the numbered split parts next to it are
# loaded automatically when present. Without --ple, the cached BF16 table under $AUTOMOE_TEST_MODEL_DIR/engram is used.
#
# Idempotent: a finished part JSON is reused as is. Remove one to rescore that part. Logs and build logs go to
# $AUTOMOE_TEST_DATA/kld/compare/<run>/; scores go to <out-root>/<run>/{llama,automoe}/; the summary is
# <out-root>/<run>/compare.json.
#
# Environment (see .env.example):
#   AUTOMOE_TEST_DATA       generated data root (default <repo>/.temp-data)
#   AUTOMOE_TEST_MODEL_DIR  the Qwen4-35B-A3B-GGUF snapshot (default PLE table)
#   AUTOMOE_TEST_LLAMA_CPP  the pinned llama.cpp checkout (builds build/kld/kld)
#
# Usage:
#   tools/dev/kld_compare.sh --model PATH [--model PATH ...] [options]
#
#   --model PATH            main GGUF; repeat for a split set (paths are sorted, the first is passed to the engines)
#   --ple PATH              PLE table; default $AUTOMOE_TEST_MODEL_DIR/engram/Qwen4-35B-A3B-engram-BF16.gguf_file
#   --no-ple                use the model's own PLE split part; do not substitute the BF16 table
#   --run NAME              score directory name; default derived from the model file name
#   --parts CSV             wiki,code,text,chat,long (default all); "all" means all five
#   --llama-extra "..."     extra llama.cpp arguments, split on whitespace; repeatable
#   --automoe-cache-mib N   automoe VRAM expert cache (--cache-mib); default is all free VRAM after the model
#   --skip-llama            reuse llama.cpp part JSONs; fail if one is missing
#   --skip-automoe          reuse automoe part JSONs; fail if one is missing
#   --out-root DIR          score root (default $AUTOMOE_TEST_DATA/kld/scores)
#   -h, --help              this text
#
# Exit status: 0 when every requested part and the pooled mean are at most 1.02x llama.cpp's, 1 when the gate fails,
# 2 on a usage, input or comparison error.

set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
GPU_LOCK=/tmp/automoe-gpu.lock
GATE=1.02
KNOWN_PARTS=(wiki code text chat long)

usage() {
    sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
    printf 'kld_compare: %s\n' "$*" >&2
    exit 2
}

models=()
ple=
no_ple=0
run=
parts_csv=wiki,code,text,chat,long
llama_extra_args=()
cache_mib=
skip_llama=0
skip_automoe=0
out_root=

while (($#)); do
    case $1 in
        --model)
            (($# >= 2)) || die "--model needs a path"
            models+=("$2")
            shift 2
            ;;
        --ple)
            (($# >= 2)) || die "--ple needs a path"
            ple=$2
            shift 2
            ;;
        --no-ple)
            no_ple=1
            shift
            ;;
        --run)
            (($# >= 2)) || die "--run needs a name"
            run=$2
            shift 2
            ;;
        --parts)
            (($# >= 2)) || die "--parts needs a CSV list"
            parts_csv=$2
            shift 2
            ;;
        --llama-extra)
            (($# >= 2)) || die "--llama-extra needs a value"
            read -r -a extra <<<"$2" || true
            llama_extra_args+=("${extra[@]}")
            shift 2
            ;;
        --automoe-cache-mib)
            (($# >= 2)) || die "--automoe-cache-mib needs a value"
            [[ $2 =~ ^[0-9]+$ ]] || die "--automoe-cache-mib must be a positive integer: $2"
            cache_mib=$2
            shift 2
            ;;
        --skip-llama)
            skip_llama=1
            shift
            ;;
        --skip-automoe)
            skip_automoe=1
            shift
            ;;
        --out-root)
            (($# >= 2)) || die "--out-root needs a path"
            out_root=$2
            shift 2
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1 (try --help)"
            ;;
    esac
done

((${#models[@]} > 0)) || die "--model is required (try --help)"

# A split set may be given in any order; the 00001 part sorts first and is what the engines open.
mapfile -t models < <(printf '%s\n' "${models[@]}" | sort)
main_model=${models[0]}

if [[ -z $run ]]; then
    run=$(basename "$main_model")
    run=${run%.gguf}
    run=${run%-00001-of-*}
    run=$(printf '%s' "$run" | sed 's/[^A-Za-z0-9._-]/-/g')
    [[ -n $run ]] || run=compare
fi
[[ $run =~ ^[A-Za-z0-9._-]+$ ]] || die "invalid --run '$run' (use letters, digits, '.', '_' or '-')"

parts=()
if [[ $parts_csv == all ]]; then
    parts=("${KNOWN_PARTS[@]}")
else
    IFS=',' read -r -a raw_parts <<<"$parts_csv" || true
    for part in "${raw_parts[@]}"; do
        part=${part//[[:space:]]/}
        [[ -n $part ]] || continue
        known=0
        for k in "${KNOWN_PARTS[@]}"; do
            [[ $part == "$k" ]] && known=1
        done
        ((known)) || die "unknown part '$part' (known: ${KNOWN_PARTS[*]})"
        duplicate=0
        for k in "${parts[@]}"; do
            [[ $part == "$k" ]] && duplicate=1
        done
        ((duplicate)) || parts+=("$part")
    done
fi
((${#parts[@]} > 0)) || die "--parts selects no parts"
parts_csv=$(IFS=,; echo "${parts[*]}")

DATA=${AUTOMOE_TEST_DATA:-$REPO/.temp-data}
[[ -d $DATA/kld/ref ]] || die "no KLD reference at $DATA/kld/ref (set AUTOMOE_TEST_DATA)"
DATA=$(cd "$DATA" && pwd)
out_root=${out_root:-$DATA/kld/scores}
run_dir=$out_root/$run
log_dir=$DATA/kld/compare/$run

# A skipped engine must have all its finished JSONs; otherwise only the missing parts need work.
llama_todo=()
automoe_todo=()
for part in "${parts[@]}"; do
    if ((skip_llama)); then
        [[ -f $run_dir/llama/$part.json ]] || die "--skip-llama: missing $run_dir/llama/$part.json"
    elif [[ ! -f $run_dir/llama/$part.json ]]; then
        llama_todo+=("$part")
    fi
    if ((skip_automoe)); then
        [[ -f $run_dir/automoe/$part.json ]] || die "--skip-automoe: missing $run_dir/automoe/$part.json"
    elif [[ ! -f $run_dir/automoe/$part.json ]]; then
        automoe_todo+=("$part")
    fi
done

any_run=0
if ((${#llama_todo[@]} + ${#automoe_todo[@]} > 0)); then
    any_run=1
fi

if ((any_run)); then
    for model in "${models[@]}"; do
        [[ -f $model ]] || die "model not found: $model"
    done
    # Check the numbered split set before paying for a model load that would fail halfway.
    if [[ $main_model =~ ^(.*)-00001-of-0000([0-9]+)\.gguf$ ]]; then
        split_prefix=${BASH_REMATCH[1]}
        split_count=$((10#${BASH_REMATCH[2]}))
        for ((i = 1; i <= split_count; i++)); do
            split_part=$(printf '%s-%05d-of-%05d.gguf' "$split_prefix" "$i" "$split_count")
            [[ -f $split_part ]] || die "split part missing: $split_part"
        done
    fi
    if [[ $no_ple == 0 && -z $ple ]]; then
        [[ -n ${AUTOMOE_TEST_MODEL_DIR:-} ]] || die "no --ple and AUTOMOE_TEST_MODEL_DIR is unset"
        ple=$AUTOMOE_TEST_MODEL_DIR/engram/Qwen4-35B-A3B-engram-BF16.gguf_file
    fi
    if [[ -n $ple ]]; then
        [[ -f $ple ]] || die "PLE table not found: $ple (pass --ple)"
    fi
    for part in "${parts[@]}"; do
        ref=$DATA/kld/ref/$part
        [[ -f $ref.txt && -f $ref.bin ]] || die "reference for part '$part' not found: $ref.{txt,bin}"
        [[ $(awk '$1 == "part" { print $2; exit }' "$ref.txt") == "$part" ]] ||
            die "$ref.txt does not declare part '$part'"
    done
fi

kld_bin=$REPO/build/kld/kld
automoe_bin=$REPO/build/release/bin/automoe_kld

is_stale() {
    local bin=$1
    shift
    [[ -x $bin ]] || return 0
    local newer
    newer=$(find "$@" -type f -newer "$bin" -print -quit 2>/dev/null) || true
    [[ -n $newer ]]
}

ensure_kld() {
    is_stale "$kld_bin" "$REPO/tools/kld" || return 0
    [[ -n ${AUTOMOE_TEST_LLAMA_CPP:-} ]] ||
        die "AUTOMOE_TEST_LLAMA_CPP is unset (needed to build build/kld/kld)"
    mkdir -p "$log_dir"
    echo "[kld-compare] building build/kld/kld"
    if ! (cd "$REPO" && python3 -I tools/kld/kld.py build) >"$log_dir/kld-build.log" 2>&1; then
        tail -n 30 "$log_dir/kld-build.log" >&2 || true
        die "build/kld/kld failed; full log: $log_dir/kld-build.log"
    fi
    if is_stale "$kld_bin" "$REPO/tools/kld"; then
        die "build/kld/kld is still missing or stale after the build"
    fi
}

ensure_automoe() {
    is_stale "$automoe_bin" "$REPO/src" "$REPO/tests/kld" "$REPO/tests/CMakeLists.txt" \
        "$REPO/cmake" "$REPO/CMakeLists.txt" "$REPO/CMakePresets.json" || return 0
    mkdir -p "$log_dir"
    echo "[kld-compare] building build/release/bin/automoe_kld"
    if ! (cd "$REPO" && cmake --preset release && cmake --build --preset release --target automoe_kld) \
        >"$log_dir/automoe-build.log" 2>&1; then
        tail -n 30 "$log_dir/automoe-build.log" >&2 || true
        die "automoe_kld build failed; full log: $log_dir/automoe-build.log"
    fi
    if is_stale "$automoe_bin" "$REPO/src" "$REPO/tests/kld" "$REPO/tests/CMakeLists.txt" \
        "$REPO/cmake" "$REPO/CMakeLists.txt" "$REPO/CMakePresets.json"; then
        die "automoe_kld is still missing or stale after the build"
    fi
}

# Context for a part: its longest sequence, rounded up to 256 tokens, and at least 4096 so -b 4096 is usable.
part_context() {
    local txt=$1 max ctx
    max=$(awk '$1 == "seq" { if ($3 + 0 > m) m = $3 + 0 } END { print m + 0 }' "$txt")
    ((max > 0)) || die "no seq lines in $txt"
    ctx=$(((max + 255) / 256 * 256))
    if ((ctx < 4096)); then
        ctx=4096
    fi
    printf '%s\n' "$ctx"
}

run_llama() {
    local part=$1 ctx out log rc=0
    ctx=$(part_context "$DATA/kld/ref/$part.txt")
    out=$run_dir/llama/$part.json
    log=$log_dir/llama-$part.log
    local args=(score --ref "$DATA/kld/ref/$part" --out "$out" -- -m "$main_model")
    if [[ -n $ple ]]; then
        args+=(--ple "$ple")
    fi
    args+=(-fa on -t 8 -b 4096 -ub 4096 -c "$ctx")
    if ((${#llama_extra_args[@]})); then
        args+=("${llama_extra_args[@]}")
    fi
    echo "[kld-compare] llama.cpp $part (c=$ctx) -> $out"
    flock "$GPU_LOCK" "$kld_bin" "${args[@]}" >"$log" 2>&1 || rc=$?
    if ((rc != 0)); then
        echo "[kld-compare] llama.cpp refused or failed on $part (exit $rc); last lines of $log:" >&2
        tail -n 20 "$log" >&2 || true
        exit 1
    fi
    [[ -f $out ]] || die "llama.cpp exited 0 but wrote no $out"
}

run_automoe() {
    local part_csv log rc=0
    part_csv=$(IFS=,; echo "$*")
    log=$log_dir/automoe.log
    local args=(--model "$main_model" --data-dir "$DATA/kld" --out-dir "$run_dir/automoe" --parts "$part_csv"
        --chunk 4096)
    if [[ -n $ple ]]; then
        args+=(--ple "$ple")
    fi
    if [[ -n $cache_mib ]]; then
        args+=(--cache-mib "$cache_mib")
    fi
    echo "[kld-compare] automoe parts=$part_csv (CUDA_VISIBLE_DEVICES=0) -> $run_dir/automoe"
    CUDA_VISIBLE_DEVICES=0 flock "$GPU_LOCK" "$automoe_bin" "${args[@]}" >"$log" 2>&1 || rc=$?
    if ((rc != 0)); then
        echo "[kld-compare] automoe refused or failed on parts=$part_csv (exit $rc); last lines of $log:" >&2
        tail -n 20 "$log" >&2 || true
        exit 1
    fi
    for part in "$@"; do
        [[ -f $run_dir/automoe/$part.json ]] || die "automoe exited 0 but wrote no $run_dir/automoe/$part.json"
    done
}

echo "[kld-compare] run=$run model=$main_model"
[[ -n $ple ]] && echo "[kld-compare] ple=$ple"
echo "[kld-compare] parts=$parts_csv; scores=$run_dir; logs=$log_dir"

mkdir -p "$run_dir/llama" "$run_dir/automoe" "$log_dir"

if ((${#llama_todo[@]})); then
    ensure_kld
    for part in "${llama_todo[@]}"; do
        run_llama "$part"
    done
else
    echo "[kld-compare] llama.cpp: every requested part is already scored"
fi

if ((${#automoe_todo[@]})); then
    ensure_automoe
    run_automoe "${automoe_todo[@]}"
else
    echo "[kld-compare] automoe: every requested part is already scored"
fi

exec python3 - "$run_dir" "$parts_csv" "$GATE" "$run_dir/compare.json" <<'PY'
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

run_dir = Path(sys.argv[1])
parts = [p for p in sys.argv[2].split(",") if p]
gate = float(sys.argv[3])
summary_path = Path(sys.argv[4])
paths = {
    "llama.cpp": lambda part: run_dir / "llama" / f"{part}.json",
    "automoe": lambda part: run_dir / "automoe" / f"{part}.json",
}

rows = []
models = {"llama.cpp": set(), "automoe": set()}
errors = []

for part in parts:
    docs = {}
    for engine, path_of in paths.items():
        path = path_of(part)
        if not path.is_file():
            errors.append(f"{path} is missing")
            continue
        try:
            docs[engine] = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{path}: {exc}")
    if len(docs) != len(paths):
        continue

    stats = {}
    for engine, doc in docs.items():
        if doc.get("part") != part:
            errors.append(f"{paths[engine](part)}: part is {doc.get('part')!r}, expected {part!r}")
            continue
        if doc.get("model"):
            models[engine].add(doc["model"])
        all_stats = doc.get("all") or {}
        n = all_stats.get("n")
        mean = all_stats.get("kld_mean")
        if not isinstance(n, int) or n <= 0:
            errors.append(f"{paths[engine](part)}: all.n is {n!r}")
            continue
        if not isinstance(mean, (int, float)) or not math.isfinite(mean):
            errors.append(f"{paths[engine](part)}: all.kld_mean is {mean!r}")
            continue
        stats[engine] = (n, float(mean))
    if len(stats) != len(paths):
        continue

    n_llama, mean_llama = stats["llama.cpp"]
    n_automoe, mean_automoe = stats["automoe"]
    if n_llama != n_automoe:
        errors.append(f"{part}: llama.cpp scored {n_llama} positions, automoe {n_automoe}; refusing to compare")
        continue
    if mean_llama <= 0.0:
        errors.append(f"{part}: llama.cpp mean KLD is {mean_llama}; ratio is undefined")
        continue
    ratio = mean_automoe / mean_llama
    rows.append(
        {
            "part": part,
            "positions": n_llama,
            "llama_cpp": mean_llama,
            "automoe": mean_automoe,
            "ratio": ratio,
            "pass": ratio <= gate,
        }
    )

if errors:
    for error in errors:
        print(f"kld_compare: {error}", file=sys.stderr)
    print("kld_compare: no summary written", file=sys.stderr)
    sys.exit(2)

total_n = sum(row["positions"] for row in rows)
pooled_llama = sum(row["positions"] * row["llama_cpp"] for row in rows) / total_n
pooled_automoe = sum(row["positions"] * row["automoe"] for row in rows) / total_n
pooled_ratio = pooled_automoe / pooled_llama
pooled = {
    "positions": total_n,
    "llama_cpp": pooled_llama,
    "automoe": pooled_automoe,
    "ratio": pooled_ratio,
    "pass": pooled_ratio <= gate,
}
passed = all(row["pass"] for row in rows) and pooled["pass"]

print()
print("| part | positions | llama.cpp | automoe | ratio | pass |")
print("|---|---:|---:|---:|---:|---|")
for row in rows:
    print(
        f"| {row['part']} | {row['positions']:,} | {row['llama_cpp']:.6f} | {row['automoe']:.6f} | "
        f"{row['ratio']:.4f} | {'pass' if row['pass'] else '**FAIL**'} |"
    )
print(
    f"| **pooled** | {pooled['positions']:,} | {pooled['llama_cpp']:.6f} | {pooled['automoe']:.6f} | "
    f"{pooled['ratio']:.4f} | {'pass' if pooled['pass'] else '**FAIL**'} |"
)
print()
print(f"gate: automoe <= {gate:.2f}x llama.cpp, per part and pooled")
print(f"summary: {summary_path}")

summary = {
    "run": run_dir.name,
    "gate": gate,
    "parts": rows,
    "pooled": pooled,
    "pass": passed,
    "models": {engine: sorted(values) for engine, values in models.items()},
    "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
}
tmp = summary_path.with_name(summary_path.name + ".tmp")
tmp.write_text(json.dumps(summary, indent=2) + "\n")
tmp.replace(summary_path)

if not passed:
    print("kld_compare: FAIL (at most 1.02x llama.cpp, pooled and per part)")
    sys.exit(1)
print("kld_compare: PASS")
PY