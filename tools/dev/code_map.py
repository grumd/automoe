#!/usr/bin/env python3
"""Extract a clangd structural graph and optional bottom-up local-LLM codebase map.

Usage:
  python3 tools/dev/code_map.py --graph-only
  python3 tools/dev/code_map.py --summarize --url http://127.0.0.1:8080/v1/chat/completions
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
EXTS = {".h", ".hpp", ".cpp", ".cu", ".cuh"}
SKIP_FILES = {"src/text/unicode_data.cpp"}

SYMBOL_KINDS = {
    1: "File", 2: "Module", 3: "Namespace", 4: "Package", 5: "Class",
    6: "Method", 7: "Property", 8: "Field", 9: "Constructor", 10: "Enum",
    11: "Interface", 12: "Function", 13: "Variable", 14: "Constant",
    22: "EnumMember", 23: "Struct", 25: "Operator",
}

ARCH_PATTERNS = {
    "qwen": re.compile(r"\bqwen[a-z0-9_]*\b", re.IGNORECASE),
    "gdn": re.compile(r"\bgdn[a-z0-9_]*\b", re.IGNORECASE),
    "qsa": re.compile(r"\bqsa[a-z0-9_]*\b", re.IGNORECASE),
    "ple": re.compile(r"\bple[a-z0-9_]*\b", re.IGNORECASE),
    "hc": re.compile(r"\bhc_[a-z0-9_]+\b|\bhyper_conn[a-z0-9_]*\b", re.IGNORECASE),
    "imrope": re.compile(r"\b(?:imrope|mrope)[a-z0-9_]*\b", re.IGNORECASE),
    "mtp": re.compile(r"\bmtp[a-z0-9_]*\b|\bnextn\b", re.IGNORECASE),
    "dflash": re.compile(r"\bdflash[a-z0-9_]*\b", re.IGNORECASE),
    "vision": re.compile(r"\b(?:vision|mmproj|image_embed|qwen3vl)[a-z0-9_]*\b", re.IGNORECASE),
    "nemochonk": re.compile(r"\b(?:nemochonk|pixtral|gdp_[a-z0-9_]+|dsa_[a-z0-9_]+|"
                            r"wide_residual)[a-z0-9_]*\b", re.IGNORECASE),
}

QUANT_ENUM_RE = re.compile(
    r"\b(?:Q4_K|Q5_K|Q6_K|Q8_0|Q5_1|Q2_K|Q3_K|IQ4_NL|IQ4_XS|IQ3_S|IQ3_XXS|IQ2_S|IQ2_XS|IQ2_XXS|IQ1_S|IQ1_M|BF16|F16|MXFP4)\b"
)
INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)

LEAF_SYSTEM = (
    "You are a senior C++/CUDA systems architect auditing an LLM inference engine codebase. "
    "Analyze ONLY the provided code slice and its dependency context. "
    "Reply with ONLY raw valid JSON (no markdown fences, no prose). "
    "Be ultra-concise: max 12 words per bullet, max 5 items per list. Cite exact type/function names."
)

MODULE_SYSTEM = (
    "You are a senior C++/CUDA systems architect synthesizing per-file audits into a module-level "
    "architectural diagnosis. Identify real coupling, model-specific leakage, quant extensibility friction, "
    "and clean refactoring seams. Reply with ONLY raw valid JSON (no markdown fences). "
    "Be concise: max 18 words per bullet, max 6 items per list."
)


class ClangdClient:
    def __init__(self, root: Path):
        self.root = root
        self.proc = subprocess.Popen(
            ["clangd", f"--compile-commands-dir={root}", "--background-index=false", "--log=error"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._id = 0
        self._pending = {}
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        self.request(
            "initialize",
            {
                "processId": os.getpid(),
                "rootUri": self.root.as_uri(),
                "capabilities": {"textDocument": {"documentSymbol": {"hierarchicalDocumentSymbolSupport": True}}},
            },
            timeout=15.0,
        )
        self.notify("initialized", {})

    def _send(self, msg: dict):
        body = json.dumps(msg).encode("utf-8")
        self.proc.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
        self.proc.stdin.flush()

    def _read_loop(self):
        stdout = self.proc.stdout
        while True:
            headers = {}
            while True:
                line = stdout.readline()
                if not line:
                    return
                if line in (b"\r\n", b"\n"):
                    break
                k, _, v = line.decode("ascii", errors="ignore").partition(":")
                headers[k.strip().lower()] = v.strip()
            length = int(headers.get("content-length", 0))
            if length <= 0:
                continue
            body = stdout.read(length)
            if not body:
                return
            try:
                msg = json.loads(body.decode("utf-8"))
            except Exception:
                continue
            if "id" in msg and ("result" in msg or "error" in msg):
                with self._lock:
                    box = self._pending.pop(msg["id"], None)
                if box:
                    box[1] = msg
                    box[0].set()

    def request(self, method: str, params: dict, timeout: float = 8.0):
        with self._lock:
            self._id += 1
            req_id = self._id
            box = [threading.Event(), None]
            self._pending[req_id] = box
        self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        if not box[0].wait(timeout):
            with self._lock:
                self._pending.pop(req_id, None)
            return None
        return box[1]

    def notify(self, method: str, params: dict):
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def document_symbols(self, path: Path, text: str):
        uri = path.as_uri()
        lang = "cuda-cpp" if path.suffix in (".cu", ".cuh") else "cpp"
        self.notify("textDocument/didOpen", {"textDocument": {"uri": uri, "languageId": lang, "version": 1, "text": text}})
        resp = self.request("textDocument/documentSymbol", {"textDocument": {"uri": uri}}, timeout=6.0)
        self.notify("textDocument/didClose", {"textDocument": {"uri": uri}})
        if not resp or not resp.get("result"):
            return []
        out = []

        def walk(items, prefix=""):
            for it in items:
                name = it.get("name", "")
                kind = SYMBOL_KINDS.get(it.get("kind", 0), str(it.get("kind", 0)))
                rng = it.get("range") or it.get("location", {}).get("range")
                if not rng:
                    continue
                s_line, e_line = rng["start"]["line"] + 1, rng["end"]["line"] + 1
                full = f"{prefix}::{name}" if prefix else name
                if kind in ("Class", "Struct", "Enum", "Function", "Method", "Constructor"):
                    out.append({"name": full, "kind": kind, "start": s_line, "end": e_line, "lines": e_line - s_line + 1})
                if "children" in it and kind in ("Namespace", "Class", "Struct"):
                    walk(it["children"], full if kind != "Namespace" else name)

        walk(resp["result"])
        return out

    def close(self):
        try:
            self.request("shutdown", {}, timeout=2.0)
            self.notify("exit", {})
        except Exception:
            pass
        try:
            self.proc.terminate()
        except Exception:
            pass


def resolve_include(src_file: Path, inc: str, all_rel: set):
    for base in (src_file.parent, SRC_ROOT):
        cand = (base / inc).resolve()
        try:
            rel = str(cand.relative_to(REPO_ROOT))
            if rel in all_rel:
                return rel
        except ValueError:
            pass
    return inc


def build_graph(out_path: Path):
    t0 = time.time()
    all_files = sorted(p for p in SRC_ROOT.rglob("*") if p.is_file() and p.suffix in EXTS)
    all_rel = {str(p.relative_to(REPO_ROOT)) for p in all_files}

    clangd = ClangdClient(REPO_ROOT)
    files_info = {}
    included_by = defaultdict(list)
    module_edges = defaultdict(lambda: defaultdict(int))
    arch_leakage = defaultdict(lambda: defaultdict(int))
    quant_hits = defaultdict(int)
    clangd_ok = clangd_empty = 0

    for p in all_files:
        rel = str(p.relative_to(REPO_ROOT))
        mod = p.relative_to(SRC_ROOT).parts[0]
        text = p.read_text(encoding="utf-8", errors="replace")
        line_count = text.count("\n") + (1 if text and not text.endswith("\n") else 0)

        incs = []
        for m in INCLUDE_RE.finditer(text):
            resolved = resolve_include(p, m.group(1), all_rel)
            incs.append(resolved)
            if resolved in all_rel:
                included_by[resolved].append(rel)
                target_mod = Path(resolved).relative_to("src").parts[0]
                if target_mod != mod:
                    module_edges[mod][target_mod] += 1

        if rel in SKIP_FILES:
            syms = []
        else:
            syms = clangd.document_symbols(p, text)
            if syms:
                clangd_ok += 1
            else:
                clangd_empty += 1

        code = re.sub(r"//.*", "", text)
        file_arch = {}
        for concept, pat in ARCH_PATTERNS.items():
            cnt = len(pat.findall(code))
            if cnt:
                arch_leakage[mod][concept] += cnt
                file_arch[concept] = cnt

        q_cnt = len(QUANT_ENUM_RE.findall(code))
        if q_cnt:
            quant_hits[rel] = q_cnt

        files_info[rel] = {
            "module": mod,
            "lines": line_count,
            "includes": sorted(set(incs)),
            "included_by": [],
            "symbols": syms,
            "arch_hits": file_arch,
            "quant_hits": q_cnt,
        }

    clangd.close()
    for target, callers in included_by.items():
        if target in files_info:
            files_info[target]["included_by"] = sorted(set(callers))

    modules = defaultdict(lambda: {"files": 0, "lines": 0})
    for rel, info in files_info.items():
        modules[info["module"]]["files"] += 1
        modules[info["module"]]["lines"] += info["lines"]

    large_files = sorted(
        [(rel, info["lines"], len(info["symbols"])) for rel, info in files_info.items() if info["lines"] >= 450 and rel not in SKIP_FILES],
        key=lambda x: -x[1],
    )

    graph = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t0, 2),
        "total_files": len(files_info),
        "clangd_ok": clangd_ok,
        "clangd_empty": clangd_empty,
        "modules": dict(modules),
        "module_include_edges": {k: dict(v) for k, v in sorted(module_edges.items())},
        "arch_leakage_by_module": {k: dict(v) for k, v in sorted(arch_leakage.items())},
        "quant_touchpoints": dict(sorted(quant_hits.items(), key=lambda x: -x[1])),
        "large_files": large_files,
        "files": files_info,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    print(f"Graph extracted in {graph['elapsed_s']}s: {len(files_info)} files (clangd_ok={clangd_ok}) -> {out_path}")
    return graph


def detect_model(api_url: str) -> str:
    models_url = api_url.rsplit("/chat/completions", 1)[0] + "/models"
    with urllib.request.urlopen(models_url, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["id"]


def extract_json(text: str):
    if not text:
        raise ValueError("empty content")
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    text = m.group(1).strip() if m else re.sub(r"^```(?:json)?\s*", "", text).strip()
    if not text.startswith("{"):
        i, j = text.find("{"), text.rfind("}")
        if i != -1 and j > i:
            text = text[i : j + 1]
    return json.loads(text)


def call_llm(api_url: str, model: str, system_prompt: str, user_prompt: str, max_tokens: int = 1100, retries: int = 2):
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    last_err = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(api_url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return extract_json(body["choices"][0]["message"]["content"]), body.get("usage", {})
        except Exception as e:
            last_err = e
            time.sleep(0.5 * (attempt + 1))
    return {"error": str(last_err)}, {}


def chunk_file(lines: list, symbols: list, max_lines: int = 380):
    n = len(lines)
    if n <= 450:
        return [(1, n, [s["name"] for s in symbols[:25]])]
    sorted_syms = sorted(symbols, key=lambda s: (s["start"], -s["lines"]))
    top_syms, cur_end = [], 0
    for s in sorted_syms:
        if s["start"] > cur_end:
            top_syms.append(s)
            cur_end = s["end"]
    chunks, cur_start, cur_syms = [], 1, []
    for s in top_syms:
        if s["start"] - cur_start >= max_lines and cur_start < s["start"]:
            chunks.append((cur_start, s["start"] - 1, cur_syms))
            cur_start, cur_syms = s["start"], []
        if s["lines"] > max_lines:
            if cur_start < s["start"]:
                chunks.append((cur_start, s["start"] - 1, cur_syms))
                cur_syms = []
            pos = s["start"]
            while pos <= s["end"]:
                end = min(pos + max_lines - 1, s["end"])
                chunks.append((pos, end, [f"{s['name']} (part)"]))
                pos = end + 1
            cur_start = s["end"] + 1
        else:
            cur_syms.append(s["name"])
            if s["end"] - cur_start + 1 >= max_lines:
                chunks.append((cur_start, s["end"], cur_syms))
                cur_start, cur_syms = s["end"] + 1, []
    pos = cur_start
    while pos <= n:
        end = min(pos + max_lines - 1, n)
        chunks.append((pos, end, cur_syms if pos == cur_start else []))
        pos = end + 1
    return chunks


def safe_name(path_str: str) -> str:
    return path_str.replace("/", "__").replace(".", "_")


def run_summarize(graph: dict, out_dir: Path, api_url: str, model: str, workers: int):
    t0 = time.time()
    sum_dir = out_dir / "summaries"
    for sub in ("chunks", "files", "modules"):
        (sum_dir / sub).mkdir(parents=True, exist_ok=True)

    jobs, file_chunk_counts = [], {}
    for rel, info in sorted(graph["files"].items()):
        if rel in SKIP_FILES:
            continue
        lines = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace").splitlines()
        chunks = chunk_file(lines, info.get("symbols", []))
        file_chunk_counts[rel] = len(chunks)
        for idx, (s, e, syms) in enumerate(chunks):
            text_slice = "\n".join(lines[s - 1 : e])[:18000]
            jobs.append((rel, info, idx, len(chunks), s, e, syms, text_slice))

    print(f"Stage 1 (leaf chunks): {len(jobs)} chunks across {len(file_chunk_counts)} files (model={model}, workers={workers})", flush=True)

    def do_chunk(job):
        rel, info, idx, total, s, e, syms, text_slice = job
        cf = sum_dir / "chunks" / f"{safe_name(rel)}__c{idx}.json"
        if cf.exists():
            return rel, idx, json.loads(cf.read_text()), {}
        prompt = (
            f"File: {rel} (module: {info['module']}, lines {s}-{e}/{info['lines']}, chunk {idx+1}/{total})\n"
            f"Includes: {', '.join(info['includes'][:15]) or 'none'}\n"
            f"Included by: {', '.join(info['included_by'][:15]) or 'none'}\n"
            f"Symbols: {', '.join(syms[:20]) or 'none'}\n\n"
            'Return JSON: {"role":"...","key_types_funcs":[],"hardcoded_model_assumptions":[],'
            '"quant_coupling":[],"owned_state":[],"smells_or_split_seams":[]}\n\n'
            f"```cpp\n{text_slice}\n```"
        )
        parsed, usage = call_llm(api_url, model, LEAF_SYSTEM, prompt, max_tokens=1100)
        parsed["_meta"] = {"file": rel, "chunk": idx, "lines": [s, e]}
        if "error" not in parsed:
            cf.write_text(json.dumps(parsed, indent=2))
        return rel, idx, parsed, usage

    chunk_results = defaultdict(dict)
    comp_toks = errors = done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(do_chunk, j) for j in jobs]):
            rel, idx, parsed, usage = fut.result()
            chunk_results[rel][idx] = parsed
            errors += int("error" in parsed)
            comp_toks += usage.get("completion_tokens", 0)
            done += 1
            if done % 25 == 0 or done == len(jobs):
                dt = time.time() - t0
                print(f"  chunks {done}/{len(jobs)} | err={errors} | {dt:.1f}s | {comp_toks/max(dt,0.1):.0f} tok/s", flush=True)

    def do_file(rel, cnt):
        info = graph["files"][rel]
        cf = sum_dir / "files" / f"{safe_name(rel)}.json"
        if cf.exists():
            return rel, json.loads(cf.read_text())
        ordered = [chunk_results[rel][i] for i in range(cnt)]
        if cnt == 1:
            res = dict(ordered[0], file=rel, module=info["module"], lines=info["lines"])
            cf.write_text(json.dumps(res, indent=2))
            return rel, res
        prompt = (
            f"File: {rel} ({info['lines']} lines, {cnt} chunks). Merge into ONE JSON:\n"
            '{"file":"","module":"","lines":0,"role":"","responsibilities":[],'
            '"hardcoded_model_assumptions":[],"quant_coupling":[],"owned_state":[],"proposed_split":[]}\n\n'
            + json.dumps(ordered, indent=1)
        )
        parsed, _ = call_llm(api_url, model, LEAF_SYSTEM, prompt, max_tokens=1200)
        parsed.update(file=rel, module=info["module"], lines=info["lines"])
        if "error" not in parsed:
            cf.write_text(json.dumps(parsed, indent=2))
        return rel, parsed

    file_cards_by_mod = defaultdict(list)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(do_file, rel, cnt) for rel, cnt in sorted(file_chunk_counts.items())]
        for fut in concurrent.futures.as_completed(futs):
            rel, card = fut.result()
            file_cards_by_mod[graph["files"][rel]["module"]].append(card)

    def do_mod(mod):
        cf = sum_dir / "modules" / f"{mod}.json"
        if cf.exists():
            return mod, json.loads(cf.read_text())
        cards = sorted(file_cards_by_mod[mod], key=lambda x: -x.get("lines", 0))
        prompt = (
            f"Module: src/{mod}/ ({graph['modules'].get(mod)})\n"
            f"Outgoing edges: {json.dumps(graph['module_include_edges'].get(mod, {}))}\n"
            f"Arch mentions: {json.dumps(graph['arch_leakage_by_module'].get(mod, {}))}\n"
            'Return JSON: {"module":"","actual_role":"","leaked_or_misplaced":[],'
            '"coupling_hotspots":[],"god_file_splits":[],"extensibility_blockers":[],"target_interface":""}\n\n'
            + json.dumps(cards, indent=1)
        )
        parsed, _ = call_llm(api_url, model, MODULE_SYSTEM, prompt, max_tokens=1500)
        parsed["module"] = mod
        if "error" not in parsed:
            cf.write_text(json.dumps(parsed, indent=2))
        return mod, parsed

    mod_summaries = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(do_mod, m) for m in sorted(file_cards_by_mod)]):
            m, s = fut.result()
            mod_summaries[m] = s

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "chunk_errors": errors,
        "module_include_edges": graph["module_include_edges"],
        "arch_leakage_by_module": graph["arch_leakage_by_module"],
        "quant_touchpoints": graph["quant_touchpoints"],
        "large_files": graph["large_files"][:15],
        "modules": mod_summaries,
    }
    report_path = sum_dir / "report_summary.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"Summary complete in {report['elapsed_s']}s (errors={errors}) -> {report_path}")


def main():
    ap = argparse.ArgumentParser(description="Extract clangd graph and optional local-LLM codebase map.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / ".temp-data" / "code_map")
    ap.add_argument("--graph-only", action="store_true", help="Only extract clangd structural graph")
    ap.add_argument("--summarize", action="store_true", help="Also run bottom-up local LLM summarization")
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="", help="Model ID (auto-detected from /v1/models if omitted)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--clean", action="store_true", help="Clear cached summaries before running")
    args = ap.parse_args()

    if args.clean and (args.out_dir / "summaries").exists():
        shutil.rmtree(args.out_dir / "summaries")

    graph_path = args.out_dir / "code_graph.json"
    graph = build_graph(graph_path)
    if args.summarize and not args.graph_only:
        model = args.model or detect_model(args.url)
        run_summarize(graph, args.out_dir, args.url, model, args.workers)


if __name__ == "__main__":
    main()
