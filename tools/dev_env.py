"""Paths for the developer scripts. Everything comes from the AUTOMOE_TEST_* environment variables:
- AUTOMOE_TEST_DATA: generated data root; default <repo>/.temp-data (git-ignored).
- AUTOMOE_TEST_MODEL_DIR: the Qwen4-35B-A3B-GGUF snapshot directory.
- AUTOMOE_TEST_GEMMA4_DIR: the unsloth/gemma-4-26B-A4B-it-GGUF snapshot directory.
- AUTOMOE_TEST_LLAMA_CPP: a llama.cpp checkout at the pinned commit (build/ and gguf-py/ live under it).
- AUTOMOE_TEST_VISION_IMAGES: the directory of the vision reference images (never part of the repository).

No machine-specific default exists here. See .env.example.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _required(name, what):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f'{name} is not set: point it at {what} (see .env.example)')
    return Path(value).expanduser()


def data_root():
    value = os.environ.get('AUTOMOE_TEST_DATA')
    return Path(value).expanduser() if value else REPO / '.temp-data'


def model_dir():
    return _required('AUTOMOE_TEST_MODEL_DIR', 'the Qwen4-35B-A3B-GGUF snapshot directory')


def gemma4_dir():
    return _required('AUTOMOE_TEST_GEMMA4_DIR', 'the gemma-4-26B-A4B-it-GGUF snapshot directory')


def llama_cpp():
    return _required('AUTOMOE_TEST_LLAMA_CPP', 'a llama.cpp checkout at the pinned commit')


def vision_images():
    return _required('AUTOMOE_TEST_VISION_IMAGES', 'the directory of the vision reference images')
