# Profiling and resource measurement

How to profile automoe on the reference machine without rediscovering the tooling. Read this before
the first `nsys` or `nvidia-smi` call in a task. Every command here has been run on this machine.

## What is installed (checked 2026-12-08)

| Tool | State | Use |
|---|---|---|
| `nsys` (Nsight Systems 2026.5.2) | `/usr/bin/nsys` | kernel times, copies, streams, idle gaps |
| `nvidia-smi` (dmon and `--query-gpu`) | present | SM/memory busy %, clocks, power, FB used |
| `ncu` (Nsight Compute) | **not installed** | nothing - do not plan on per-kernel counters |
| `pidstat` | **not installed** | use `/proc/<pid>/task/*/stat` or `ps -L` |
| `sqlite3`, `jq`, `python3` | present | report export and parsing |

There is no installed way to read HBM bandwidth or L2 hit rate as a counter (`ncu` would give it).
Measure achieved bandwidth from nsys copy rows (`Bytes (MB)` / duration) and from a bytes-required
model for kernels; do not guess from `nvidia-smi`'s `utilization.memory`, which is the percentage of
time the memory interface was busy, not GB/s. The user has decided (2026-12-08) not to install `ncu`
and not to relax the GPU counter permission (`RmProfilingAdminOnly: 1`, machine-wide, needs a
reboot), so counters are not a plan and not a blocked item: derive what you can from nsys timings
and a bytes model, and record anything that is genuinely unanswerable as not measured.

## The one command: a profiled request

```
tools/dev/nsys_run.sh OUT_PREFIX PORT prefill 4096
tools/dev/nsys_run.sh OUT_PREFIX PORT decode 32768
GRAPH_TRACE=node tools/dev/nsys_run.sh OUT_PREFIX PORT decode 32768
GPUS=0 tools/dev/nsys_run.sh OUT_PREFIX PORT decode 8192        # one GPU
MODEL=... PLE=... tools/dev/nsys_run.sh OUT_PREFIX PORT decode 8192   # e.g. the Q6_K model
```

It starts the server under `nsys profile`, waits for `/health`, runs **one** request through
`tools/bench/prefill.py` or `tools/bench/decode_depth.py`, sends SIGTERM to the nsys process, then
exports and summarizes. It writes `OUT_PREFIX.nsys-rep`, `.kern.csv`, `.mem.csv`, `.trace.csv`,
`.server.log`, `.client.log` and the benchmark `.jsonl`.

- It takes `/tmp/automoe-gpu.lock` itself and blocks until the GPU is free. Do not wrap it in
  `flock` again (the nested lock would deadlock).
- Ports 18130-18139; one server at a time.
- Defaults: `build/release/bin/automoe`, 2 GPUs, `UD-Q4_K_XL` + engram `Q8_0`, `--spec off`, 64
  decode tokens. `SERVER_ARGS="--debug cache-mib=6144"` and trailing arguments add server flags.
- A profiled request costs the model load (~30-60 s) plus the request. A 16k prefill trace is about
  6-15 s of GPU window; 64 decode tokens is a few seconds.

`nsys` profile options that matter, and why (the script sets them):

- `--trace=cuda` - GPU kernels, copies, memsets, streams. Add `nvtx` only if we ever instrument.
- `--sample=none --cpuctxsw=none` - no CPU sampling or context-switch tracing. Without these,
  profiling is slow and some machines fail the sampling permission check.
- `--force-overwrite true` - the report path is reused across runs.
- `--cuda-graph-trace=node` - **required for decode.** With the default (`graph`) the kernels inside
  our decode CUDA graphs are not listed; with `node` they are. Node tracing slows decode (measured
  115.7 tok/s traced against ~167 untraced at depth 0, a few ms per token). Kernel durations stay valid;
  trace wall time is inflated.
- Do not use `nsys launch`/`nsys start` session mode for automoe. It was tried and produced a usage
  error; the direct `nsys profile` above is the confirmed path.

## Reading a trace

```
tools/dev/nsys_trace.py OUT.trace.csv [--top 8] [--gap 200] [--phase last|largest|all|N]
```

It splits the trace into phases at GPU-activity gaps (model load, warm-up, measured request) and reports
the last one by default: the benchmark scripts warm up first, so the measured request is normally last, and the
warm-up is not representative (cold expert cache). The split is a heuristic - if the request you want does not
line up with one phase, use `--phase all` or a larger `--gap`. Per device it reports: span, busy union and idle, kernel sum and union, per-direction copy rows with
GB/s and the time **exposed** (not covered by kernels on that device), and the top kernels.

Pointers for interpreting it:

- The trace includes model load. Use the phase split instead of averaging over the whole file, or
  the copy numbers will describe the load.
- Two prefill streams per rank run concurrently, so the kernel **sum** can exceed the wall span even
  on one device. Use the union for "how much of the window was busy" and the sum for "how much
  kernel work was issued".
- `Host-to-Device` at 100% expert residency must be near zero; what remains is PLE/engram reads and
  small staging. Say so as a finding rather than treating it as a failure.
- P2P rows appear as `Peer-to-Peer` on one rank and `Device-to-Host` on the other; check both.

The raw exports are also there for ad-hoc queries:

```
nsys stats --report cuda_gpu_kern_sum --format csv OUT.nsys-rep
nsys stats --report cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum --format csv OUT.nsys-rep
nsys stats --report cuda_gpu_trace --format csv OUT.nsys-rep
nsys export --type sqlite -o OUT.sqlite OUT.nsys-rep
```

`nsys stats` prints a `NOTICE:`/`Processing` preamble to stdout when it reuses an existing SQLite
export; the CSV header starts at the `Start (ns)` line. `tools/dev/nsys_trace.py` already skips it.

Older one-off parsers live outside the repo: `$AUTOMOE_TEST_DATA/bench/nsys/scripts/` (llama.cpp) and
`$AUTOMOE_TEST_DATA/bench/0022/scripts/` (`prefill_top.py`, `gaps.py`, `nsys_split.py`). They assume
specific kernel names and a fixed call count per layer; prefer `nsys_trace.py` unless you are
reproducing one of those reports.

## Sidecar sampling (no nsys)

```
nvidia-smi dmon -s um -d 1 -c 120                 # SM %, memory-interface busy %, FB MiB
nvidia-smi --query-gpu=index,utilization.gpu,utilization.memory,memory.used,clocks.sm,power.draw \
  --format=csv,noheader -l 1
```

Both are sampled once a second; they show the shape of a run, not per-kernel detail. For CPU
threads use `ps -L -o pid,tid,pcpu,comm -p <pid>` or `/proc/<pid>/task/<tid>/stat`; `pidstat` does
not exist here.

## Traps that cost time before

- **PCIe generation at idle.** `nvidia-smi --query-gpu=pcie.link.gen.current` and the startup log
  show generation 1 at idle (the links train down). `width.current` reads the real width. Read the
  engine's own line instead: `gpu 0: ... PCIe 1.0 x8 now (idle links train down), PCIe 4.0 x16 max`.
  Sample under load if you need the negotiated generation.
- **Clocks and power.** The cards idle at ~210 MHz, run 1.3-1.5 GHz under sustained tensor work and
  power-limit at ~270 W. The same kernel can differ 5-9% between sessions. Record `clocks.sm` and
  `power.draw` with every A/B, and do not quote a 2-3% difference between sessions without it.
- **Microbenchmarks are L2-friendly.** A loop of one GEMM shape gets better reuse than the real
  mix. Check any microbenchmark conclusion against a real-request nsys capture before landing it.
- **Node tracing manufactures cross-rank waits.** With `--cuda-graph-trace=node`, `cudaGraphLaunch` blocks the
  single engine thread for ~1 ms per rank (it was 967 us on the decode 32k trace). Because the engine launches
  rank 0's graph first, rank 1 starts one launch later and rank 0 sits in its first all-reduce kernel for that
  ~1 ms - which reads like a real rank imbalance and is not. Use graph-level tracing for step timing, `node`
  only for kernel names and shapes, and never compare per-rank kernel waits across a node trace.
- **Report size.** A 16k prefill trace with graph nodes is tens to hundreds of MB. Write reports
  under `$TMPDIR/` or `$AUTOMOE_TEST_DATA`, never in the repo.
- **Server shutdown.** SIGTERM the nsys process (the script does). nsys needs the signal to finalize
  the report; killing only the server can leave no `.nsys-rep`.

## Startup and load numbers

The engine already prints what a load-time measurement needs, so no external timer is
required:

```
experts [TP 0/2]: pinned in 1235 ms, copied in 657 ms (16.3 GB/s) by 8 I/O threads ...
```

That line gives the mmap->pinned time, the pinned->VRAM fill time and rate, and the I/O thread
count. Pinned RAM held at steady state is in the memory plan and prefix-cache lines; `/proc/<pid>/status`
`VmRSS`/`VmLck` cross-checks it.

## A/B rules

- One server at a time, all timed runs under `/tmp/automoe-gpu.lock`.
- Alternate base and new runs in one session; medians of at least 3, ideally interleaved.
- Kernel durations from nsys are comparable across runs; wall times are not when clocks differ or
  graph-node tracing is on. For throughput, use the unprofiled benchmark scripts, not the trace.
