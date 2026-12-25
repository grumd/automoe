#!/bin/bash
# One nsys session of the automoe server: profile it, wait for the HTTP server, run ONE benchmark
# request, stop it, and export the CSVs. This is the invocation every profiled task in this repo has
# used; see docs/profiling.md.
#
# Usage:
#   tools/dev/nsys_run.sh OUT_PREFIX PORT {prefill|decode} SIZE [server args...]
#
#   OUT_PREFIX  outputs go to OUT_PREFIX.{nsys-rep,kern.csv,mem.csv,trace.csv,server.log,<kind>.jsonl}
#   SIZE        prompt tokens for prefill, context depth for decode
#
# Environment:
#   BIN          server binary (default build/release/bin/automoe)
#   GPUS         --gpus value (default 0,1; use 0 for one GPU)
#   MODEL, PLE   GGUF paths (defaults: the reference UD-Q4_K_XL and engram Q8_0 in AUTOMOE_TEST_MODEL_DIR)
#   GRAPH_TRACE  set to `node` for decode so the kernels inside CUDA graphs are listed
#                (adds ~1 ms/step of tracer overhead; kernel durations stay valid)
#   NSYS_EXTRA   extra `nsys profile` flags
#   TOKENS       decode tokens to generate (default 64)
#   SERVER_ARGS  extra server flags, word-split; a trailing "$@" also appends to them
#
# The script takes /tmp/automoe-gpu.lock itself (so it cannot collide with a benchmark or another
# profiled run) and can therefore block until the GPU is free. Do not wrap it in flock again.
set -euo pipefail

if [[ $# -lt 4 ]]; then
  sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi

OUT=$1; PORT=$2; KIND=$3; SIZE=$4
shift 4

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BIN=${BIN:-$ROOT/build/release/bin/automoe}
GPUS=${GPUS:-0,1}
TOKENS=${TOKENS:-64}
SERVER_ARGS=${SERVER_ARGS:-}

MODEL=${MODEL:-}
if [[ -z $MODEL ]]; then
  if [[ -z ${AUTOMOE_TEST_MODEL_DIR:-} ]]; then
    echo "set MODEL or AUTOMOE_TEST_MODEL_DIR (the Qwen4-35B-A3B-GGUF snapshot directory)" >&2
    exit 2
  fi
  MODEL=$AUTOMOE_TEST_MODEL_DIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
  SNAP=${SNAP:-$(dirname "$(dirname "$MODEL")")}
  PLE=${PLE:-$SNAP/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file}
else
  PLE=${PLE:-}
fi

if [[ ! -x $BIN ]]; then echo "no server binary at $BIN (set BIN)" >&2; exit 1; fi
if [[ ! -f $MODEL ]]; then echo "no model at $MODEL (set MODEL)" >&2; exit 1; fi

mkdir -p "$(dirname "$OUT")"
rm -f "$OUT.nsys-rep" "$OUT.${KIND}.jsonl" "$OUT.trace.csv" "$OUT.kern.csv" "$OUT.mem.csv"

exec 9>/tmp/automoe-gpu.lock
if ! flock -n 9; then echo "waiting for /tmp/automoe-gpu.lock"; flock 9; fi

IFS=, read -ra GPU_IDS <<< "$GPUS"
NGPUS=${#GPU_IDS[@]}

SERVER=("$BIN" --gpus "$GPUS" --model "$MODEL")
if [[ -n $PLE ]]; then
  SERVER+=(--model "$PLE")
fi
SERVER+=(--host 127.0.0.1 --port "$PORT" --spec off)
if [[ -n $SERVER_ARGS ]]; then
  # shellcheck disable=SC2206
  SERVER+=($SERVER_ARGS)
fi
SERVER+=("$@")

echo "nsys: ${OUT}: $KIND $SIZE, gpus $GPUS"
# shellcheck disable=SC2086
nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite true \
  ${GRAPH_TRACE:+--cuda-graph-trace=$GRAPH_TRACE} ${NSYS_EXTRA:-} \
  -o "$OUT" "${SERVER[@]}" > "$OUT.server.log" 2>&1 &
NPID=$!

for _ in $(seq 1 300); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$NPID" 2>/dev/null; then
    echo "server died before becoming healthy; log tail:" >&2
    tail -20 "$OUT.server.log" >&2
    exit 1
  fi
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server never became healthy" >&2; exit 1; }

BENCH_MODEL_ARGS=()
if [[ -n ${BENCH_MODEL:-} ]]; then
  BENCH_MODEL_ARGS=(--model "$BENCH_MODEL")
fi

if [[ $KIND == prefill ]]; then
  python3 -I "$ROOT/tools/bench/prefill.py" --server automoe --url "http://127.0.0.1:$PORT" \
    --model-file "$MODEL" --server-cmd "nsys profile $BIN" --gpus "$NGPUS" "${BENCH_MODEL_ARGS[@]}" \
    --out "$OUT.prefill.jsonl" --sizes "$SIZE" --repeat 1 2>&1 | tee "$OUT.client.log"
elif [[ $KIND == decode ]]; then
  python3 -I "$ROOT/tools/bench/decode_depth.py" --server automoe --url "http://127.0.0.1:$PORT" \
    --model-file "$MODEL" --server-cmd "nsys profile $BIN" --gpus "$NGPUS" "${BENCH_MODEL_ARGS[@]}" \
    --out "$OUT.decode.jsonl" --depths "$SIZE" --tokens "$TOKENS" --repeat 1 2>&1 | tee "$OUT.client.log"
else
  echo "KIND must be prefill or decode, not '$KIND'" >&2; exit 2
fi

kill -TERM "$NPID" 2>/dev/null || true
for _ in $(seq 1 60); do kill -0 "$NPID" 2>/dev/null || break; sleep 1; done
kill -KILL "$NPID" 2>/dev/null || true
wait "$NPID" 2>/dev/null || true
sleep 1

if [[ ! -f $OUT.nsys-rep ]]; then
  echo "no report written; server log tail:" >&2
  tail -20 "$OUT.server.log" >&2
  exit 1
fi

# nsys prints a NOTICE/Processing preamble to stdout on an existing export; the parsers skip it.
nsys stats --report cuda_gpu_kern_sum --format csv "$OUT.nsys-rep" > "$OUT.kern.csv" 2>/dev/null || true
nsys stats --report cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum --format csv "$OUT.nsys-rep" \
  > "$OUT.mem.csv" 2>/dev/null || true
nsys stats --report cuda_gpu_trace --format csv "$OUT.nsys-rep" > "$OUT.trace.csv" 2>/dev/null || true

echo "wrote $OUT.nsys-rep, $OUT.{kern,mem,trace}.csv"
python3 -I "$ROOT/tools/dev/nsys_trace.py" "$OUT.trace.csv" --top 8 || true
