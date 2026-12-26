"""Shared by the benchmark scripts: arguments, the streaming chat client, the prompt corpus, JSONL records.

Standard library only. See tools/bench/README.md.
"""
import argparse
import datetime
import http.client
import json
import statistics
import sys
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dev_env import MODEL_NAMES, model_entry  # noqa: E402

PROMPTS = Path(__file__).resolve().parent / 'prompts'
CORPUS = PROMPTS / 'corpus.txt'


def offsets_path(model='qwen4'):
    """The calibrated token-boundary offsets of `model` under prompts/ (qwen4: offsets.json, gemma4:
    offsets_gemma4.json, nemochonk: offsets_nemochonk.json)."""
    return PROMPTS / model_entry(model)['offsets']


OFFSETS = offsets_path('qwen4')


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--url', default='http://127.0.0.1:8080', help='server base URL')
    p.add_argument('--server', required=True, help='server name: llama.cpp, strata, automoe, ...')
    p.add_argument('--server-version', default='', help='commit or version; default: build_info from /props if served')
    p.add_argument('--model-file', required=True, help='the model file the server runs')
    p.add_argument('--server-cmd', required=True, help='the command line the server was started with')
    p.add_argument('--gpus', type=int, required=True, help='GPUs the server uses')
    p.add_argument('--out', required=True, help='JSONL file the records are appended to')
    p.add_argument('--repeat', type=int, default=3, help='timed runs per measurement')
    p.add_argument('--model', choices=MODEL_NAMES, default='qwen4',
                   help='model family whose prompt offsets to use (default qwen4)')
    return p


class Corpus:
    """The fixed prompt text, cut at token boundaries recorded by calibrate.py with the target model's tokenizer."""

    def __init__(self, model='qwen4'):
        self.data = CORPUS.read_bytes()
        path = offsets_path(model)
        if not path.is_file():
            raise SystemExit(f'{path} is missing: calibrate the {model} tokenizer with '
                             f'tools/bench/calibrate.py --model {model}')
        meta = json.loads(path.read_text())
        self.step = meta['step']
        self.offsets = meta['offsets']
        self.bytes_per_token = meta['bytes_per_token']
        self.n_tokens = meta['n_tokens']

    def head(self, n_tokens):
        """The first n_tokens tokens; n_tokens must be a multiple of the recorded step."""
        if n_tokens % self.step or n_tokens // self.step >= len(self.offsets):
            raise ValueError(f'{n_tokens} tokens: not a multiple of {self.step} or past the corpus end')
        return self.data[:self.offsets[n_tokens // self.step]].decode()

    def slice(self, start_tokens, n_tokens):
        """About n_tokens tokens from token start_tokens (rounded down to the step); the length uses the recorded
        bytes-per-token ratio."""
        start = self.offsets[start_tokens // self.step]
        return self.data[start:start + round(n_tokens * self.bytes_per_token)].decode(errors='ignore')


class Client:
    def __init__(self, args):
        self.args = args
        u = urllib.parse.urlsplit(args.url)
        self.host, self.port = u.hostname, u.port or 80
        self.model = self.get('/v1/models')['data'][0]['id']
        props = self.get('/props', missing_ok=True) or {}
        self.version = args.server_version or str(props.get('build_info', ''))
        self.started = now()

    def _request(self, method, path, body=None):
        conn = http.client.HTTPConnection(self.host, self.port, timeout=3600)
        conn.request(method, path, body=None if body is None else json.dumps(body),
                     headers={'Content-Type': 'application/json'})
        return conn, conn.getresponse()

    def get(self, path, missing_ok=False):
        conn, r = self._request('GET', path)
        try:
            data = r.read()
            if r.status != 200:
                if missing_ok:
                    return None
                raise RuntimeError(f'GET {path}: HTTP {r.status}: {data[:500]!r}')
            return json.loads(data)
        finally:
            conn.close()

    def chat(self, messages, max_tokens, overrides=None, return_text=False):
        """One streamed chat completion at temperature 0, thinking off, ignore_eos. Returns the timings and token
        counts (or `(result, content_text)` when `return_text=True`). Raises RuntimeError on an HTTP error (for example
        a prompt longer than the context) or when the server sends no usage."""
        kw = {'enable_thinking': False}
        if self.args.model == 'hy_v4_flash':
            kw['reasoning_effort'] = 'no_think'
        body = {'model': self.model, 'messages': messages, 'max_tokens': max_tokens, 'temperature': 0,
                'stream': True, 'stream_options': {'include_usage': True}, 'ignore_eos': True,
                'chat_template_kwargs': kw}
        body.update(overrides or {})  # e.g. sampling parameters or thinking on
        t0 = time.perf_counter()
        conn, r = self._request('POST', '/v1/chat/completions', body)
        try:
            if r.status != 200:
                raise RuntimeError(f'HTTP {r.status}: {r.read()[:500]!r}')
            arrivals, content_parts, usage, timings, finish = [], [], None, None, None
            while line := r.readline():
                t = time.perf_counter()
                if not line.startswith(b'data: '):
                    continue
                payload = line[6:].strip()
                if payload == b'[DONE]':
                    break
                chunk = json.loads(payload)
                if 'error' in chunk:
                    raise RuntimeError(f'stream error: {chunk["error"]}')
                usage = chunk.get('usage') or usage
                timings = chunk.get('timings') or timings
                for choice in chunk.get('choices', []):
                    delta = choice.get('delta') or {}
                    content = delta.get('content') or ''
                    if return_text and content:
                        content_parts.append(content)
                    piece = content + (delta.get('reasoning_content') or '')
                    if piece or delta.get('tool_calls'):
                        arrivals.append(t)
                    finish = choice.get('finish_reason') or finish
            t_end = time.perf_counter()
        finally:
            conn.close()
        if not arrivals:
            raise RuntimeError('no tokens streamed')
        if not usage or not usage.get('completion_tokens'):
            raise RuntimeError('the server sent no usage (stream_options.include_usage): token counts unknown')
        n = usage['completion_tokens']
        span = arrivals[-1] - arrivals[0]
        cached_tok = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
        if cached_tok is None and isinstance(timings, dict):
            cached_tok = timings.get('cache_n')
        res = {
            'prompt_tokens': usage.get('prompt_tokens'),
            'cached_tokens': cached_tok,
            'completion_tokens': n,
            'stream_chunks': len(arrivals),
            'ttft_s': arrivals[0] - t0,
            'decode_tps': (n - 1) / span if n > 1 and span > 0 else None,
            'wall_s': t_end - t0,
            'finish_reason': finish,
            'server_timings': timings,
        }
        return (res, ''.join(content_parts)) if return_text else res

    def record(self, bench, **fields):
        """Appends one measurement to the JSONL file with what was measured and how."""
        a = self.args
        rec = {'bench': bench, 'server': a.server, 'server_version': self.version, 'model_file': a.model_file,
               'model_id': self.model, 'model_family': a.model, 'server_cmd': a.server_cmd, 'gpus': a.gpus,
               'url': a.url, 'session_started': self.started, 'time': now(), **fields}
        with open(a.out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        return rec


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def spread(values):
    """(median, (max - min) / median) of the non-empty values."""
    v = [x for x in values if x is not None]
    if not v:
        return None, None
    m = statistics.median(v)
    return m, (max(v) - min(v)) / m if m else None


def summary(label, values, unit):
    m, s = spread(values)
    if m is None:
        print(f'{label}: no data', flush=True)
    else:
        print(f'{label}: median {m:.2f} {unit}, spread {100 * s:.1f}% over {len(values)} runs '
              f'({", ".join(f"{x:.2f}" for x in values if x is not None)})', flush=True)
    return m, s
