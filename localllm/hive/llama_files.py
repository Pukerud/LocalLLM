"""Common file invariants for sealed, locally built llama.cpp profiles."""
import hashlib
import json
import os
from pathlib import Path
import stat

from localllm.core.engine_safety import SafetyError

RUNTIME_FILES = ('llama-server', 'libllama-server-impl.so', 'libllama-common.so.1', 'libllama.so.1',
                 'libmtmd.so.1', 'libggml.so.1', 'libggml-base.so.1', 'libggml-cpu.so.1', 'libggml-cuda.so.1')


def need(value, message):
    if not value:
        raise SafetyError(message)


def digest(path):
    with path.open('rb') as f:
        if hasattr(hashlib, 'file_digest'):
            return hashlib.file_digest(f, 'sha256').hexdigest()
        h = hashlib.sha256()
        for buf in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(buf)
        return h.hexdigest()


def checked_file(path, uid, *, private=False):
    st = path.lstat()
    need(path.resolve() == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == uid and
         not st.st_mode & (0o077 if private else 0o022), 'Unsafe llama.cpp file: ' + path.name)
    return st


def checked_json(path, *, private=False):
    need(checked_file(path, 0, private=private).st_size < 65536, 'Oversized llama.cpp metadata')
    return json.loads(path.read_bytes())


def runtime_hashes(runtime):
    for p in (runtime.parent, runtime):
        st = p.lstat()
        need(p.resolve() == p and stat.S_ISDIR(st.st_mode) and st.st_uid == 0 and not st.st_mode & 0o022,
             'llama.cpp runtime directory is not root-controlled')
    need({p.name for p in runtime.iterdir()} == set(RUNTIME_FILES), 'Unsealed library or missing runtime file')
    out = {}
    for name in RUNTIME_FILES:
        path = runtime / name
        checked_file(path, 0)
        out[name] = digest(path)
    return out


def environment(runtime, token_key, *, cpu=False, token=None):
    from localllm.strata.strata_v0213_activation import GPUS
    env = {'HOME': '/home/user', 'USER': 'user', 'LOGNAME': 'user', 'PATH': '/usr/bin:/bin',
           'PYTHONDONTWRITEBYTECODE': '1', 'LD_LIBRARY_PATH': f'{runtime}:/usr/local/cuda-12.9/lib64',
           'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': '' if cpu else ','.join(GPUS[i] for i in (0, 1, 3, 2))}
    if token is not None:
        env[token_key] = token
    return env


def check_assets(folder, pins, *, full):
    need(os.geteuid() == 1000, 'Asset checks must run as inference UID1000')
    for name, (size, sha) in pins.items():
        need(Path(name).name == name, 'Expected a pinned basename')
        p = folder / name
        before = checked_file(p, 1000, private=True)
        need(before.st_size == size and (not full or digest(p) == sha), 'Model byte pin failed: ' + name)
        after = checked_file(p, 1000, private=True)
        fields = ('st_dev', 'st_ino', 'st_mode', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
        need(all(getattr(before, k) == getattr(after, k) for k in fields), 'Model identity changed: ' + name)
