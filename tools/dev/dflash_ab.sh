#!/bin/bash
# DFlash2 A/B: automoe plain vs --spec dflash, optionally llama.cpp's DFlash2 on the same files.
#
# Usage:
#   tools/dev/dflash_ab.sh --draft PATH [--model PATH] [--ple PATH] [--depths 0,8192] [--tokens 256]
#                          [--repeat 3] [--out FILE] [--port N] [--llama DIR]
#
#   --draft PATH    the DFlash2 draft GGUF (required)
#   --model PATH    the target GGUF (default: the reference UD-Q4_K_XL part 1)
#   --ple PATH      the PLE table (default: the reference BF16 engram)
#   --depths CSV    context depths (default 0,8192)
#   --tokens N      generated tokens per timed run (default 256)
#   --repeat N      timed runs per depth (default 3)
#   --out FILE      JSONL for the bench client and the summaries (default $AUTOMOE_TEST_DATA/bench/dflash-ab.jsonl)
#   --port N        server port (default 18123)
#   --llama DIR     llama.cpp build directory; when set, run llama-server with draft-dflash2 too
#   --llama-gpus LIST  devices for llama.cpp (default 0; llama.cpp's DFlash2 path is much slower on one GPU)
#   --server-args "ARGS"  extra automoe flags, word-split (for example "--spec-dflash-p-min 0"); a --gpus LIST here
#                   picks automoe's devices (default 0,1)
#
# The script takes /tmp/automoe-gpu.lock itself, so do not wrap it in flock. Every server command is written to
# the log and into the summary record. The client is tools/bench/decode_depth.py.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BIN=${BIN:-$ROOT/build/release/bin/automoe}
DATA=${AUTOMOE_TEST_DATA:-$ROOT/.temp-data}
SNAP=${AUTOMOE_TEST_MODEL_DIR:-}
MODEL=${MODEL:-${SNAP:+$SNAP/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}}
PLE=${PLE:-${SNAP:+$SNAP/engram/Qwen4-35B-A3B-engram-BF16.gguf_file}}
DRAFT= DEPTHS=0,8192 TOKENS=256 REPEAT=3 OUT=$DATA/bench/dflash-ab.jsonl PORT=18123 LLAMA= LLAMA_GPUS=0 SERVER_ARGS=
LOCK=/tmp/automoe-gpu.lock

die() { echo "dflash_ab: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case $1 in
    --draft) DRAFT=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --ple) PLE=$2; shift 2 ;;
    --depths) DEPTHS=$2; shift 2 ;;
    --tokens) TOKENS=$2; shift 2 ;;
    --repeat) REPEAT=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --llama) LLAMA=$2; shift 2 ;;
    --llama-gpus) LLAMA_GPUS=$2; shift 2 ;;
    --server-args) SERVER_ARGS=$2; shift 2 ;;
    -h|--help) awk 'NR > 1 && !/^#/ { exit } NR > 1 { sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done

[[ -n $DRAFT ]] || die "--draft is required (see --help)"
[[ -f $DRAFT ]] || die "no draft at $DRAFT"
[[ -f $MODEL ]] || die "no target at $MODEL (set --model or AUTOMOE_TEST_MODEL_DIR)"
[[ -f $PLE ]] || die "no PLE table at $PLE (set --ple or AUTOMOE_TEST_MODEL_DIR)"
[[ -x $BIN ]] || die "no server binary at $BIN (set BIN)"
[[ -d $LLAMA || -z $LLAMA ]] || die "no llama.cpp build directory at $LLAMA"

mkdir -p "$(dirname "$OUT")" "$DATA/bench/dflash-ab"
exec 9>"$LOCK"
if ! flock -n 9; then echo "waiting for $LOCK"; flock 9; fi

URL=http://127.0.0.1:$PORT
SPID=
LOG=
CMD=
N_GPUS=2

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n $SPID ]] && kill -0 "$SPID" 2>/dev/null; then
    kill -TERM "$SPID" 2>/dev/null || true
    for _ in $(seq 1 120); do kill -0 "$SPID" 2>/dev/null || break; sleep 0.5; done
    kill -KILL "$SPID" 2>/dev/null || true
    wait "$SPID" 2>/dev/null || true
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

stop_server() {
  [[ -n $SPID ]] || return 0
  kill -TERM "$SPID" 2>/dev/null || true
  for _ in $(seq 1 120); do kill -0 "$SPID" 2>/dev/null || break; sleep 0.5; done
  kill -KILL "$SPID" 2>/dev/null || true
  wait "$SPID" 2>/dev/null || true
  SPID=
  sleep 1
}

wait_health() {
  for _ in $(seq 1 900); do
    curl -sf "$URL/health" >/dev/null 2>&1 && return 0
    if ! kill -0 "$SPID" 2>/dev/null; then
      echo "dflash_ab: server exited before /health; log tail ($LOG):" >&2
      tail -30 "$LOG" >&2
      return 1
    fi
    sleep 1
  done
  echo "dflash_ab: server did not answer /health; log tail ($LOG):" >&2
  tail -30 "$LOG" >&2
  return 1
}

summarize() {
  local start=$1; local arm=$2
  python3 -I - "$OUT" "$start" "$arm" "$DEPTHS" <<'PY'
import json, statistics, sys
out, start, arm, depths = sys.argv[1:5]
want = [int(x) for x in depths.split(',')]
rows = [json.loads(x) for x in open(out).readlines()[int(start):] if x.strip()]
by = {d: [] for d in want}
for r in rows:
    if r.get('bench') == 'decode_depth' and isinstance(r.get('run'), int) and r.get('depth') in by:
        if r.get('decode_tps') is not None:
            by[r['depth']].append(float(r['decode_tps']))
med = {d: round(statistics.median(v), 2) for d, v in by.items() if v}
spread = {d: round((max(v) - min(v)) / med[d], 4) for d, v in by.items() if v}
print(f"{arm}: " + ', '.join(f"{d}={med[d]} t/s" for d in sorted(med)))
print('rec ' + json.dumps({'bench': 'dflash_ab', 'arm': arm, 'depths': want, 'medians': med, 'spreads': spread},
                          separators=(',', ':')))
PY
}

# run_arm ARM EXTRA_ARGS... ; ARM is plain, dflash or llama
run_arm() {
  local arm=$1; shift
  LOG=$DATA/bench/dflash-ab/$(basename "$DRAFT" .gguf)-$arm.log
  local start=0
  [[ -f $OUT ]] && start=$(wc -l < "$OUT")
  if [[ $arm == llama ]]; then
    local -a C=(env CUDA_VISIBLE_DEVICES="$LLAMA_GPUS" "$LLAMA/bin/llama-server" -m "$MODEL" --ple "$PLE" -md "$DRAFT"
      --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-p-min 0.5 -ngl 99 -ot exps=CPU -fa on -fit off
      -t 8 -c 4096 -b 4096 -ub 4096 --host 127.0.0.1 --port "$PORT" -v)
    CMD=$(printf '%q ' "${C[@]}"); CMD=${CMD% }
    N_GPUS=1
  else
    # shellcheck disable=SC2206
    local -a extra=($SERVER_ARGS)
    # The device list comes from --server-args when it has one, else 0,1.
    local gpus= i
    for ((i = 0; i < ${#extra[@]}; i++)); do
      case ${extra[i]} in
        --gpus) gpus=${extra[i + 1]:-} ;;
        --gpus=*) gpus=${extra[i]#--gpus=} ;;
      esac
    done
    [[ -n $gpus ]] || { gpus=0,1; extra+=(--gpus "$gpus"); }
    local -a C=("$BIN" --model "$MODEL" --model "$PLE" "$@" "${extra[@]}" --host 127.0.0.1 --port "$PORT")
    CMD=$(printf '%q ' "${C[@]}"); CMD=${CMD% }
    local -a devs
    IFS=, read -ra devs <<< "$gpus"
    N_GPUS=${#devs[@]}
  fi
  echo "== $arm: $CMD"
  "${C[@]}" >"$LOG" 2>&1 &
  SPID=$!
  wait_health || return 1
  python3 -I "$ROOT/tools/bench/decode_depth.py" --server "$arm" --url "$URL" --depths "$DEPTHS" \
    --tokens "$TOKENS" --repeat "$REPEAT" --model-file "$MODEL" --server-cmd "$CMD" --gpus "$N_GPUS" \
    --out "$OUT" || { echo "dflash_ab: bench failed; log tail:" >&2; tail -30 "$LOG" >&2; return 1; }
  stop_server
  summarize "$start" "$arm"
  if [[ $arm != plain ]]; then
    echo "-- acceptance/rounds:"
    grep -E "dflash accept|speculate [0-9]+ rounds|draft acceptance|acc per pos" "$LOG" | tail -4 || true
  fi
  echo "$arm: $CMD" >> "$OUT.summary"
}

: > "$OUT.summary"
run_arm plain --spec off
run_arm dflash --spec dflash --draft-model "$DRAFT"
if [[ -n $LLAMA ]]; then run_arm llama; fi
echo "summaries appended to $OUT.summary"