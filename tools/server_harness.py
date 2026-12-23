"""Shared server lifecycle and GPU lock helpers for benchmark and regression tools.

Standard library only; runnable with `python3 -I`.
"""
import contextlib
import fcntl
import http.client
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev_env  # noqa: E402

GPU_LOCK = '/tmp/automoe-gpu.lock'


@contextlib.contextmanager
def gpu_lock(lock_path=GPU_LOCK):
    """Acquire an exclusive flock on `lock_path`, printing a notice if waiting."""
    f = open(lock_path, 'w')
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'waiting for {lock_path}', flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        yield f
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def _http_get_status(host, port, path, timeout=5):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request('GET', path)
        resp = conn.getresponse()
        resp.read()
        return resp.status
    finally:
        conn.close()


class ServerProcess:
    """Context manager that launches a server subprocess, waits for /health, and stops it cleanly."""

    def __init__(self, cmd, port, host='127.0.0.1', log_path=None, env=None, timeout=900, stop_timeout=30):
        self.cmd = list(cmd)
        self.host = host
        self.port = int(port)
        self.log_path = Path(log_path) if log_path is not None else None
        self.env = env
        self.timeout = timeout
        self.stop_timeout = stop_timeout
        self.proc = None
        self._log_file = None

    @property
    def base_url(self):
        return f'http://{self.host}:{self.port}'

    def __enter__(self):
        try:
            status = _http_get_status(self.host, self.port, '/health', timeout=2)
            raise RuntimeError(f'{self.host}:{self.port} is already answering /health (HTTP {status})')
        except OSError:
            pass
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(self.log_path, 'wb')
            out = self._log_file
        else:
            out = subprocess.DEVNULL
        self.proc = subprocess.Popen(
            self.cmd, stdout=out, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, env=self.env, start_new_session=True,
        )
        try:
            self._wait_ready()
        except Exception:
            self.stop()
            raise
        return self

    def _log_tail(self, limit=2000):
        if self.log_path is None or not self.log_path.is_file():
            return ''
        return self.log_path.read_text(errors='replace')[-limit:]

    def _wait_ready(self):
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f'server exited with {self.proc.returncode} before /health was ready; '
                    f'log tail:\n{self._log_tail()}'
                )
            try:
                if _http_get_status(self.host, self.port, '/health', timeout=5) == 200:
                    return
            except OSError:
                pass
            time.sleep(0.5)
        raise RuntimeError(f'server did not return HTTP 200 on /health within {self.timeout}s; '
                           f'log tail:\n{self._log_tail()}')

    def log_offset(self):
        if self.log_path is None or not self.log_path.is_file():
            return 0
        return self.log_path.stat().st_size

    def log_slice(self, offset):
        if self.log_path is None or not self.log_path.is_file():
            return '', offset
        with open(self.log_path, 'rb') as f:
            f.seek(offset)
            data = f.read()
        return data.decode(errors='replace'), offset + len(data)

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(self.stop_timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

    def __exit__(self, exc_type, exc, tb):
        self.stop()


def automoe_model_args(model='qwen4', include_mmproj=False, include_draft=False, include_mtp=False):
    """Build standard automoe `--model` (and optional speculative/vision) CLI args via tools/dev_env.py."""
    entry = dev_env.model_entry(model)
    root = dev_env.model_dir(model)
    if 'native' in entry:
        args = ['--model', str(root / entry['native'])]
    else:
        args = ['--model', str(root / entry['q4'])]
    if 'engram' in entry:
        engram = root / entry['engram']
        if engram.is_file():
            args += ['--model', str(engram)]
    if include_mmproj:
        if 'mmproj' in entry:
            mmproj = dev_env.optional_model_path(model, 'mmproj', 'mmproj')
        else:
            matches = sorted(root.glob('mmproj*.gguf'))
            mmproj = matches[0] if matches else None
        if mmproj is not None:
            args += ['--model', str(mmproj)]
    if include_mtp:
        if 'mtp' in entry:
            mtp = dev_env.optional_model_path(model, 'mtp', 'mtp')
            if mtp is not None:
                args += ['--spec', 'mtp', '--draft-model', str(mtp)]
        else:
            args += ['--spec', 'mtp']
    if include_draft:
        matches = sorted(root.glob('**/dflash*.gguf'))
        if matches:
            args += ['--spec', 'dflash', '--draft-model', str(matches[0])]
    return args
