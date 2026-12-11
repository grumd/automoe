#!/bin/bash
# Decode-speed ladder across quantizations of the same model, plus an MTP smoke test.
#
# A smaller quant moves fewer bytes per token, so it must not decode slower than the next larger one. This script
# runs the bench client at one or more depths, records the medians, and checks the ladder in label order (largest
# first). It also smokes MTP on a model, because a new quant must keep the draft path working: the main quant's
# built-in MTP layer by default, or a standalone pack with --mtp.
#
# Usage:
#   tools/dev/quant_speed.sh --model PATH [--ple PATH] [--label NAME] [--tokens N] [--repeat N]
#                            [--depths CSV] [--spec off|mtp] [--port N] [--out FILE]
#   tools/dev/quant_speed.sh --model PATH --smoke-mtp [...]      generate 128 tokens at depth 0 with MTP
#   tools/dev/quant_speed.sh --check-ladder LABEL [LABEL ...] [--out FILE]
#
#   --model PATH    the GGUF to measure (part 1 of a split set); required
#   --ple PATH      the PLE (engram) table, passed as a second --model; default: the cached BF16 table
#   --no-ple        use the model's own PLE split part; do not substitute the BF16 table
#   --mtp PATH      opt-in standalone MTP pack for --smoke-mtp; default: the main quant's inline MTP layer
#   --label NAME    record label; derived from the model path by default
#   --tokens N      generated tokens per timed run (default 256)
#   --repeat N      timed runs per depth (default 3)
#   --depths CSV    context depths (default 0; for example 0,8192,32768)
#   --spec off|mtp  speculative decoding (default off)
#   --port N        server port (default 18095)
#   --out FILE      JSONL the bench records and summaries go to
#                   (default $AUTOMOE_TEST_DATA/bench/quant-speed.jsonl)
#   --smoke-mtp     MTP smoke mode: 128 tokens at depth 0; inline MTP unless --mtp is given
#   --check-ladder  read the summary records for the labels, in largest-to-smallest order, and verify every depth
#
# Environment: BIN (server binary, default build/release/bin/automoe), GPUS (default 0,1),
# AUTOMOE_TEST_MODEL_DIR, AUTOMOE_TEST_DATA (default <repo>/.temp-data), HF_HUB_CACHE.
#
# One run holds /tmp/automoe-gpu.lock from before the server starts until after it is stopped, so the server
# lifetime and the benchmark are inside the lock. The client is tools/bench/decode_depth.py; nothing here
# reimplements it.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BIN=${BIN:-$ROOT/build/release/bin/automoe}
GPUS=${GPUS:-0,1}
DATA=${AUTOMOE_TEST_DATA:-$ROOT/.temp-data}
OUT=$DATA/bench/quant-speed.jsonl
LOG_DIR=$DATA/bench/quant-speed
LOCK=/tmp/automoe-gpu.lock
PLE_NAME=Qwen4-35B-A3B-engram-BF16.gguf_file

MODE=bench
MODEL= PLE= MTP= LABEL= NO_PLE=0
TOKENS=256 REPEAT=3 DEPTHS=0 SPEC=off PORT=18095
LABELS=()

die() { echo "quant_speed: $*" >&2; exit 1; }

usage() {
  sed -n '2,34p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case $1 in
    --model) [[ $# -ge 2 ]] || die "--model needs a path"; MODEL=$2; shift 2 ;;
    --ple) [[ $# -ge 2 ]] || die "--ple needs a path"; PLE=$2; shift 2 ;;
    --no-ple) NO_PLE=1; shift ;;
    --mtp) [[ $# -ge 2 ]] || die "--mtp needs a path"; MTP=$2; shift 2 ;;
    --label) [[ $# -ge 2 ]] || die "--label needs a name"; LABEL=$2; shift 2 ;;
    --tokens) [[ $# -ge 2 ]] || die "--tokens needs a number"; TOKENS=$2; shift 2 ;;
    --repeat) [[ $# -ge 2 ]] || die "--repeat needs a number"; REPEAT=$2; shift 2 ;;
    --depths) [[ $# -ge 2 ]] || die "--depths needs a CSV"; DEPTHS=$2; shift 2 ;;
    --spec) [[ $# -ge 2 ]] || die "--spec needs off or mtp"; SPEC=$2; shift 2 ;;
    --port) [[ $# -ge 2 ]] || die "--port needs a number"; PORT=$2; shift 2 ;;
    --out) [[ $# -ge 2 ]] || die "--out needs a file"; OUT=$2; shift 2 ;;
    --smoke-mtp) MODE=smoke; shift ;;
    --check-ladder)
      MODE=check
      shift
      while [[ $# -gt 0 && $1 != --* ]]; do LABELS+=("$1"); shift; done
      ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument '$1' (see --help)" ;;
  esac
done

case $SPEC in off|mtp) ;; *) die "--spec must be off or mtp, not '$SPEC'" ;; esac
[[ $TOKENS =~ ^[1-9][0-9]*$ ]] || die "--tokens must be a positive integer"
[[ $REPEAT =~ ^[1-9][0-9]*$ ]] || die "--repeat must be a positive integer"
[[ $DEPTHS =~ ^[0-9]+(,[0-9]+)*$ ]] || die "--depths must be a comma-separated list of integers"
[[ $PORT =~ ^[0-9]+$ ]] || die "--port must be a number"
IFS=, read -ra GPU_IDS <<< "$GPUS"
NGPUS=${#GPU_IDS[@]}

if [[ $MODE == check ]]; then
  ((${#LABELS[@]} > 0)) || die "--check-ladder needs at least one label"
  [[ -f $OUT ]] || die "no aggregate at $OUT (pass --out)"
else
  [[ -n $MODEL ]] || die "--model is required (see --help)"
  [[ -f $MODEL ]] || die "no model at $MODEL"
  [[ -x $BIN ]] || die "no server binary at $BIN (set BIN)"
  if [[ -z $LABEL ]]; then
    name=$(basename "$MODEL")
    stem=$name
    [[ $stem =~ ^(.+)-[0-9]{5}-of-[0-9]{5}\.gguf$ ]] && stem=${BASH_REMATCH[1]}
    stem=${stem%.gguf}
    stem=${stem%.gguf_file}
    dir=$(basename "$(dirname "$MODEL")")
    case $dir in snapshots|models|.) LABEL=$stem ;; *) LABEL=$dir ;; esac
  fi
  [[ $LABEL =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "label '$LABEL' must be [A-Za-z0-9._-]+"
  if [[ $NO_PLE == 1 ]]; then
    PLE=
  elif [[ -n $PLE ]]; then
    [[ -f $PLE ]] || die "no PLE table at $PLE"
  else
    for c in \
      ${AUTOMOE_TEST_MODEL_DIR:+"$AUTOMOE_TEST_MODEL_DIR/engram/$PLE_NAME"} \
      "$(dirname "$(dirname "$MODEL")")/engram/$PLE_NAME" \
      "$(dirname "$MODEL")/engram/$PLE_NAME"; do
      if [[ -f $c ]]; then PLE=$c; break; fi
    done
    if [[ -z $PLE ]]; then
      case $MODEL in
        */snapshots/*) repo=${MODEL%%/snapshots/*} ;;
        *) repo= ;;
      esac
      if [[ -n $repo ]]; then
        for c in "$repo"/snapshots/*/engram/"$PLE_NAME"; do
          if [[ -f $c ]]; then PLE=$c; break; fi
        done
      fi
    fi
    if [[ -z $PLE ]]; then
      hub=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
      for c in "$hub"/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/engram/"$PLE_NAME"; do
        if [[ -f $c ]]; then PLE=$c; break; fi
      done
    fi
    [[ -n $PLE ]] || die "no cached BF16 PLE table; pass --ple PATH (looked for $PLE_NAME)"
  fi
  # Inline MTP is the default; a pack is opt-in, so never guess one from the model's folder.
  if [[ -n $MTP && ! -f $MTP ]]; then
    die "no MTP pack at $MTP"
  fi
fi

if [[ $MODE == check ]]; then
  python3 -I - "$OUT" "$SPEC" "${LABELS[@]}" <<'PY'
import json
import sys

out, spec, *labels = sys.argv[1:]
per = {}
with open(out) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get('bench') == 'quant_speed' and r.get('kind') == 'summary' and r.get('spec') == spec:
            per.setdefault(r['label'], []).append(r)

records = []
for label in labels:
    found = per.get(label)
    if not found:
        sys.exit(f'no summary for label {label!r} with spec {spec} in {out}')
    if len(found) > 1:
        print(f'note: {label} has {len(found)} records; using the latest', file=sys.stderr)
    records.append(found[-1])

depths = records[0]['depths']
for label, r in zip(labels, records):
    if r['depths'] != depths:
        sys.exit(f'depth mismatch: {label} ran {r["depths"]}, {labels[0]} ran {depths}')

width = max(len(x) for x in labels) + 2
print(f'{"label":<{width}}' + ''.join(f'{"depth " + str(d):>13}' for d in depths))
for label, r in zip(labels, records):
    print(f'{label:<{width}}' + ''.join(f'{m:>13.2f}' for m in r['medians']))

failed = False
for i in range(len(records) - 1):
    larger, smaller = records[i], records[i + 1]
    for d, lm, sm in zip(depths, larger['medians'], smaller['medians']):
        need = lm * 0.99
        ok = sm >= need
        print(f'  {labels[i + 1]} >= {labels[i]} at depth {d}: {sm:.2f} vs {lm:.2f} '
              f'(need >= {need:.2f}) {"ok" if ok else "FAIL"}')
        failed = failed or not ok
if len(records) == 1:
    print('  one label: nothing to compare')
print('ladder ok' if not failed else 'ladder FAILED')
sys.exit(1 if failed else 0)
PY
  exit $?
fi

SERVER=()
CMD=
SPID=
LOG=
URL=http://127.0.0.1:$PORT

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ -n $SPID ]] && kill -0 "$SPID" 2>/dev/null; then
    kill -TERM "$SPID" 2>/dev/null || true
    for _ in $(seq 1 60); do
      kill -0 "$SPID" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL "$SPID" 2>/dev/null || true
    wait "$SPID" 2>/dev/null || true
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

stop_server() {
  [[ -n $SPID ]] || return 0
  if kill -0 "$SPID" 2>/dev/null; then
    kill -TERM "$SPID" 2>/dev/null || true
    for _ in $(seq 1 60); do
      kill -0 "$SPID" 2>/dev/null || break
      sleep 0.5
    done
    kill -KILL "$SPID" 2>/dev/null || true
  fi
  wait "$SPID" 2>/dev/null || true
  SPID=
  sleep 1
}

start_server() {
  local spec=$1 logtag=${2:-$1}
  SERVER=("$BIN" --model "$MODEL")
  [[ -n $PLE ]] && SERVER+=(--model "$PLE")
  if [[ $spec == mtp ]]; then
    if [[ -n $MTP ]]; then
      SERVER+=(--model "$MTP" --spec mtp --spec-mtp-n-max 2)
      RUN_MODE="MTP pack"
    else
      SERVER+=(--spec mtp --spec-mtp-n-max 2)
      RUN_MODE="MTP inline (no pack)"
    fi
  else
    SERVER+=(--spec off)
    RUN_MODE="spec off"
  fi
  SERVER+=(--gpus "$GPUS" --host 127.0.0.1 --port "$PORT")
  CMD=$(printf '%q ' "${SERVER[@]}")
  CMD=${CMD% }
  LOG=$LOG_DIR/$LABEL-$logtag.log
  printf '# quant_speed: %s\n# server: %s\n' "$RUN_MODE" "$CMD" > "$LOG"
  echo "starting ($RUN_MODE): $CMD"
  "${SERVER[@]}" >>"$LOG" 2>&1 &
  SPID=$!
}

wait_health() {
  local i
  for i in $(seq 1 900); do
    if curl -sf "$URL/health" >/dev/null 2>&1; then
      echo "server healthy after ${i}s (log $LOG)"
      return 0
    fi
    if ! kill -0 "$SPID" 2>/dev/null; then
      echo "quant_speed: server exited before /health was up; log tail ($LOG):" >&2
      tail -40 "$LOG" >&2
      return 1
    fi
    sleep 1
  done
  echo "quant_speed: server did not answer /health in 900 s; log tail ($LOG):" >&2
  tail -40 "$LOG" >&2
  return 1
}

mkdir -p "$LOG_DIR" "$(dirname "$OUT")"

# The lock covers starting the server, benchmarking and stopping it. Do not wrap this script in flock again.
exec 9>"$LOCK"
if ! flock -n 9; then echo "waiting for $LOCK"; flock 9; fi
if curl -sf "$URL/health" >/dev/null 2>&1; then
  die "something already answers on $URL; pick another --port"
fi

if [[ $MODE == smoke ]]; then
  mtp_mode=inline
  [[ -n $MTP ]] && mtp_mode=pack
  start_server mtp smoke-mtp
  wait_health || exit 1
  SMOKE_OUT=$LOG_DIR/$LABEL-smoke-mtp.jsonl
  : > "$SMOKE_OUT"
  if ! python3 -I "$ROOT/tools/bench/decode_depth.py" \
      --server automoe --url "$URL" --depths 0 --tokens 128 --repeat 1 \
      --model-file "$MODEL" --server-cmd "$CMD" --gpus "$NGPUS" --out "$SMOKE_OUT"; then
    echo "quant_speed: MTP smoke request failed; log tail ($LOG):" >&2
    tail -40 "$LOG" >&2
    exit 1
  fi
  stop_server
  if ! read -r TPS NTOK PTOK < <(python3 -I - "$SMOKE_OUT" <<'PY'
import json
import sys

recs = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
runs = [r for r in recs if r.get('bench') == 'decode_depth' and isinstance(r.get('run'), int)]
if not runs:
    sys.exit('the smoke produced no timed request record')
r = runs[-1]
tps = r.get('decode_tps')
n = r.get('completion_tokens') or 0
if n <= 0 or tps is None or tps <= 0:
    sys.exit(f"the smoke produced {n} tokens at {tps} tok/s")
print(f'{tps:.2f} {n} {r.get("prompt_tokens") or 0}')
PY
  ); then
    echo "quant_speed: MTP smoke produced no usable tokens; log tail ($LOG):" >&2
    tail -40 "$LOG" >&2
    exit 1
  fi
  accept=$(grep -oE 'mtp accept [0-9]+%([/][0-9]+%)*' "$LOG" | tail -1 || true)
  spec_rounds=$(grep -cE 'req [0-9]+: speculate [1-9][0-9]* rounds' "$LOG" || true)
  if [[ -z $accept && $spec_rounds -eq 0 ]]; then
    echo "quant_speed: no MTP acceptance/speculation evidence in $LOG; log tail:" >&2
    tail -40 "$LOG" >&2
    exit 1
  fi
  printf '%s mtp smoke (%s): %s tok/s, %s tokens (%s prompt), %s\n' \
    "$LABEL" "$mtp_mode" "$TPS" "$NTOK" "$PTOK" "${accept:-no mtp accept line, $spec_rounds speculate request(s)}"
  exit 0
fi

start_server "$SPEC"
wait_health || exit 1
START_LINE=0
[[ -f $OUT ]] && START_LINE=$(wc -l < "$OUT")
if ! python3 -I "$ROOT/tools/bench/decode_depth.py" \
    --server automoe --url "$URL" --depths "$DEPTHS" --tokens "$TOKENS" --repeat "$REPEAT" \
    --model-file "$MODEL" --server-cmd "$CMD" --gpus "$NGPUS" --out "$OUT"; then
  echo "quant_speed: bench failed; log tail ($LOG):" >&2
  tail -40 "$LOG" >&2
  exit 1
fi
stop_server

COMMIT=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)
TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)
python3 -I - "$OUT" "$START_LINE" "$LABEL" "$SPEC" "$DEPTHS" "$MODEL" "$PLE" "$TOKENS" "$REPEAT" "$COMMIT" "$TS" <<'PY'
import json
import statistics
import sys

out, start, label, spec, depths_csv, model, ple, tokens, repeat, commit, ts = sys.argv[1:12]
want = [int(x) for x in depths_csv.split(',')]
with open(out) as f:
    lines = f.readlines()
new = [json.loads(line) for line in lines[int(start):] if line.strip()]

by_depth = {d: [] for d in want}
for r in new:
    if r.get('bench') != 'decode_depth':
        continue
    d = r.get('depth')
    if d in by_depth and isinstance(r.get('run'), int) and r.get('decode_tps') is not None:
        by_depth[d].append(float(r['decode_tps']))

bad = False
medians = []
spreads = []
for d in want:
    values = by_depth[d]
    if not values:
        error = next((r.get('error') for r in new
                      if r.get('bench') == 'decode_depth' and r.get('depth') == d and r.get('error')), None)
        print(f'{label} {spec} depth {d}: no timed run' + (f' ({error})' if error else ''), file=sys.stderr)
        bad = True
        medians.append(None)
        spreads.append(None)
        continue
    median = statistics.median(values)
    spread = (max(values) - min(values)) / median if median else 0.0
    medians.append(round(median, 3))
    spreads.append(round(spread, 4))
    print(f'{label} {spec} depth {d}: {median:.2f} tok/s, spread {100 * spread:.1f}% ({len(values)} runs)')

if bad:
    sys.exit(1)

record = {'bench': 'quant_speed', 'kind': 'summary', 'label': label, 'model': model, 'ple': ple,
          'spec': spec, 'depths': want, 'medians': medians, 'spreads': spreads,
          'tokens': int(tokens), 'repeat': int(repeat), 'commit': commit, 'time': ts}
with open(out, 'a') as f:
    f.write(json.dumps(record, separators=(',', ':')) + '\n')
print(f'appended summary to {out}')
PY