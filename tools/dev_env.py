"""Paths for the developer scripts. Everything comes from the AUTOMOE_TEST_* environment variables:
- AUTOMOE_TEST_DATA: generated data root; default <repo>/.temp-data (git-ignored).
- AUTOMOE_TEST_MODEL_DIR: the Qwen4-35B-A3B-GGUF snapshot directory.
- AUTOMOE_TEST_GEMMA4_DIR: the unsloth/gemma-4-26B-A4B-it-GGUF snapshot directory.
- AUTOMOE_TEST_NEMOCHONK_DIR: the NemoChonk Nano GGUF directory (native text GGUF plus optional mmproj/*.gguf and
  mtp-*.gguf companions).
- AUTOMOE_TEST_HY_V4_FLASH_DIR: the Hy4.1-flash GGUF snapshot directory (text GGUF plus optional mmproj and
  dfly companions).
- AUTOMOE_TEST_LLAMA_CPP: a llama.cpp checkout at the pinned commit (build/ and gguf-py/ live under it).
- AUTOMOE_TEST_VISION_IMAGES: the directory of the vision reference images (never part of the repository).

No machine-specific default exists here. See .env.example.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Model families used by the tools. Paths are relative to the snapshot directory named by `env`; `fixture` is under
# $AUTOMOE_TEST_DATA/fixtures/, `kld` under $AUTOMOE_TEST_DATA/kld/ (reference records live under its `ref` symlink,
# on durable storage), and `offsets` under tools/bench/prompts/.
MODELS = {
    'qwen4': {
        'env': 'AUTOMOE_TEST_MODEL_DIR',
        'what': 'the Qwen4-35B-A3B-GGUF snapshot directory',
        'q4': 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf',
        'bf16': 'BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf',
        'engram': 'engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file',
        'fixture': 'qwen4-35b-a3b-ud-q4_k_xl',
        'kld': 'qwen4',
        'offsets': 'offsets.json',
    },
    'gemma4': {
        'env': 'AUTOMOE_TEST_GEMMA4_DIR',
        'what': 'the gemma-4-26B-A4B-it-GGUF snapshot directory',
        'q4': 'gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf',
        'bf16': 'BF16/gemma-4-26B-A4B-it-BF16-00001-of-00002.gguf',
        'fixture': 'gemma4-26b-a4b-it-ud-q4_k_xl',
        'kld': 'gemma4',
        'offsets': 'offsets_gemma4.json',
    },
    'nemochonk': {
        'env': 'AUTOMOE_TEST_NEMOCHONK_DIR',
        'what': 'the unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF snapshot directory',
        # Split UD-Q8_K_XL GGUF (native BF16/F16/Q8 dense trunk + packed MXFP4 routed experts). The optional vision
        # projector and separate MTP draft are found by their prefixes when the exact names below are not present.
        'native': 'UD-Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf',
        'mmproj': 'mmproj-BF16.gguf',
        'mtp': 'mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf',
        'fixture': 'nemochonk-nano',
        'kld': 'nemochonk',
        'offsets': 'offsets_nemochonk.json',
    },
    'hy_v4_flash': {
        'env': 'AUTOMOE_TEST_HY_V4_FLASH_DIR',
        'what': 'the Serveurperso/Hy4.1-flash-GGUF snapshot directory',
        'q4': 'Hy4.1-flash-220B-A12B-v1.0-IQ3_XXS_XXL.gguf',
        'ref': 'BF16/Hy4.1-flash-220B-A12B-v1.0-BF16-00001-of-00004.gguf',
        'mmproj': 'mmproj-Hy4.1-flash-220B-A12B-v1.0-BF16.gguf',
        'dfly': 'dfly-Hy4.1-flash-220B-A12B-v1.0-Q8_0.gguf',
        'fixture': 'hy-v4-flash',
        'kld': 'hy_v4_flash',
        'offsets': 'offsets_hy_v4_flash.json',
    },
}
MODEL_NAMES = tuple(MODELS)


def _required(name, what):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f'{name} is not set: point it at {what} (see .env.example)')
    return Path(value).expanduser()


def data_root():
    value = os.environ.get('AUTOMOE_TEST_DATA')
    return Path(value).expanduser() if value else REPO / '.temp-data'


def model_entry(name='qwen4'):
    if name not in MODELS:
        raise SystemExit(f'unknown model {name!r} (known: {", ".join(MODEL_NAMES)})')
    return MODELS[name]


def model_dir(name='qwen4'):
    entry = model_entry(name)
    return _required(entry['env'], entry['what'])


_FILE_KINDS = ('q4', 'bf16', 'ref', 'engram', 'native', 'mmproj', 'mtp', 'dfly')


def model_path(name, kind):
    """Absolute path of model file `kind` ('q4', 'bf16', 'engram', 'native', 'mmproj' or 'mtp') of family
    `name`."""
    entry = model_entry(name)
    if kind not in _FILE_KINDS or kind not in entry:
        raise SystemExit(f'model {name!r} has no {kind!r} file')
    return model_dir(name) / entry[kind]


def optional_model_path(name, kind, prefix=None):
    """The known file of `kind`, or the first file matching `prefix*.gguf` in the model directory; None when the
    model directory is not configured or no such file exists."""
    entry = model_entry(name)
    if kind not in _FILE_KINDS or kind not in entry:
        raise SystemExit(f'model {name!r} has no {kind!r} file')
    env = entry['env']
    if not os.environ.get(env):
        return None
    root = model_dir(name)
    exact = root / entry[kind]
    if exact.is_file():
        return exact
    pattern = prefix or ('mmproj' if kind == 'mmproj' else 'mtp')
    matches = sorted(root.glob(f'{pattern}*.gguf'))
    return matches[0] if matches else None


def nemochonk_mmproj():
    return optional_model_path('nemochonk', 'mmproj', 'mmproj')


def nemochonk_mtp():
    return optional_model_path('nemochonk', 'mtp', 'mtp')


def gemma4_dir():
    return model_dir('gemma4')


def llama_cpp():
    return _required('AUTOMOE_TEST_LLAMA_CPP', 'a llama.cpp checkout at the pinned commit')


def vision_images():
    return _required('AUTOMOE_TEST_VISION_IMAGES', 'the directory of the vision reference images')
