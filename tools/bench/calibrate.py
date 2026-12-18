#!/usr/bin/env python3
"""Records where prompts/corpus.txt can be cut into whole tokens of the target model.

Usage: python3 -I tools/bench/calibrate.py --tokenizer "<model file and server build>"
       [--model qwen4|gemma4|nemochonk] [--url http://127.0.0.1:8080]

Tokenizes the corpus through a llama.cpp server's /tokenize (any llama-server with the target GGUF loaded, CPU-only
is enough) and writes the model family's offsets file: prompts/offsets.json for qwen4 (default),
prompts/offsets_gemma4.json for gemma4 and prompts/offsets_nemochonk.json for nemochonk. The file holds the byte
offset of every `step`-th token boundary, the token count and the bytes-per-token ratio used for cuts between those
boundaries.
"""
import argparse
import http.client
import json
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CORPUS, MODEL_NAMES, offsets_path  # noqa: E402

STEP = 256


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--url', default='http://127.0.0.1:8080')
    p.add_argument('--tokenizer', required=True, help='the model file the server loaded, recorded in offsets.json')
    p.add_argument('--model', choices=MODEL_NAMES, default='qwen4', help='model family (default qwen4)')
    args = p.parse_args()
    out_path = offsets_path(args.model)
    data = CORPUS.read_bytes()
    u = urllib.parse.urlsplit(args.url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=600)
    conn.request('POST', '/tokenize', json.dumps({'content': data.decode(), 'add_special': False, 'with_pieces': True}),
                 {'Content-Type': 'application/json'})
    r = conn.getresponse()
    if r.status != 200:
        sys.exit(f'/tokenize: HTTP {r.status}')
    tokens = json.loads(r.read())['tokens']
    # a piece is a string, or a list of byte values when it is not valid UTF-8 on its own
    offsets, pos = [], 0
    for i, t in enumerate(tokens):
        if i % STEP == 0:
            offsets.append(pos)
        piece = t['piece']
        pos += len(piece.encode()) if isinstance(piece, str) else len(piece)
    if pos != len(data):
        sys.exit(f'pieces cover {pos} bytes, the corpus has {len(data)}')
    out_path.write_text(json.dumps({'tokenizer': args.tokenizer, 'n_tokens': len(tokens), 'n_bytes': len(data),
                                    'bytes_per_token': round(len(data) / len(tokens), 4), 'step': STEP,
                                    'offsets': offsets}) + '\n')
    print(f'{len(tokens)} tokens, {len(data)} bytes, {len(offsets)} offsets -> {out_path}')


if __name__ == '__main__':
    main()
