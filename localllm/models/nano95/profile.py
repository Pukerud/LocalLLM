"""Exact NemoChonk GGUF assets and llama.cpp launch contract. No lifecycle on import."""
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import time

from localllm.core.engine_safety import SafetyError
from localllm.layout import REPO, source_hashes

PROFILE = 'nemochonk-nano-95b-heretic-mxfp4'
REVISION = '94088afb2daffec819dabacb361a96c1e4bbcb08'
COMMIT = '752103e9522e2b61f4b71d76f96d0487a1cadb87'
ROOT = Path('/var/lib/localllm-nano95')
RUNTIME = ROOT / 'runtime-752103e'
ENGINE = RUNTIME / 'llama-server'
WEIGHTS = Path('/home/user/.local/share/localllm-nano95-20261218/model')
STEM = 'NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-'
ASSETS = {
    STEM + '00001-of-00002.gguf': (44928325216, 'd6c682387ebdcec7df2e7b5bc19e1949bf217282da51a8d5955a0afd87f70aa9'),
    STEM + '00002-of-00002.gguf': (10254215520, '2f6f81587b3905b2f7aae23d52ca77183eb0455f08cfe9fb1d18611bd0335160'),
    'mmproj-NemoChonk-Nano-95B-A7B-Heretic-BF16.gguf': (3375479104, 'accc77e328e4db415df8819d34ec7bba0c0699d270b085a0584d1aaf7e22c869'),
}
RUNTIME_FILES = ('llama-server', 'libllama-server-impl.so', 'libllama-common.so.1', 'libllama.so.1',
                 'libmtmd.so.1', 'libggml.so.1', 'libggml-base.so.1', 'libggml-cpu.so.1', 'libggml-cuda.so.1')
SEAL = ROOT / 'runtime.json'
APPROVAL = ROOT / 'normal-hive.json'
TRIAL_APPROVAL = ROOT / 'hive-commissioning.json'
STATE = Path('/run/localllm-nano95')
LAN, TRIAL = ('192.168.1.69', 8080), ('127.0.0.1', 18080)
CTX, SLOTS = 524288, 2  # fixed LAN context per slot; no context shift or RoPE scaling
TRIAL_CTX = 131072  # preserve the original boot-bound, loopback-only commissioning recipe
DRAFTS = (0, 1, 3)
POLICIES = ('localllm/models/nano95/profile.py', 'localllm/models/nano95/supervisor.py',
            'localllm/core/engine_safety.py', 'localllm/core/hosting_lifecycle.py',
            'localllm/hive/hive_profile_switch.py', 'localllm/strata/strata_v0213_activation.py',
            'localllm/qwen4/qwen4_release_compare.py', 'hive-llm-miner/profiles/' + PROFILE + '/h-run.sh')


def need(value, message):
    if not value:
        raise SafetyError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _hash(f)


def _hash(f):
    h = hashlib.sha256()
    for buf in iter(lambda: f.read(4 * 1024 * 1024), b''):
        h.update(buf)
    return h.hexdigest()


def checked_file(path, uid, *, private=False):
    st = path.lstat()
    need(path.resolve() == path and stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == uid and
         not st.st_mode & (0o077 if private else 0o022), 'Unsafe NemoChonk file: ' + path.name)
    return st


def checked_json(path, *, private=False):
    need(checked_file(path, 0, private=private).st_size < 65536, 'Oversized NemoChonk metadata')
    return json.loads(path.read_bytes())


def runtime_hashes():
    for p in (ROOT, RUNTIME):
        st = p.lstat()
        need(p.resolve() == p and stat.S_ISDIR(st.st_mode) and st.st_uid == 0 and not st.st_mode & 0o022,
             'NemoChonk runtime directory is not root-controlled')
    need({p.name for p in RUNTIME.iterdir()} == set(RUNTIME_FILES), 'Unsealed NemoChonk library or missing runtime file')
    out = {}
    for name in RUNTIME_FILES:
        path = RUNTIME / name
        checked_file(path, 0)
        out[name] = digest(path)
    return out


def environment(*, cpu=False, token=None):
    from localllm.strata.strata_v0213_activation import GPUS
    env = {'HOME': '/home/user', 'USER': 'user', 'LOGNAME': 'user', 'PATH': '/usr/bin:/bin',
           'PYTHONDONTWRITEBYTECODE': '1', 'LD_LIBRARY_PATH': f'{RUNTIME}:/usr/local/cuda-12.9/lib64',
           'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': '' if cpu else ','.join(GPUS[i] for i in (0, 1, 3, 2))}
    if token is not None:
        env['HOSTLLM_NANO95_LAUNCH_ID'] = token
    return env


def assets(full=False):
    need(os.geteuid() == 1000, 'NemoChonk asset checks must run as inference UID1000')
    for name, (size, sha) in ASSETS.items():
        p = WEIGHTS / name
        before = checked_file(p, 1000, private=True)
        need(before.st_size == size and (not full or digest(p) == sha), 'NemoChonk model byte pin failed: ' + name)
        after = checked_file(p, 1000, private=True)
        fields = ('st_dev', 'st_ino', 'st_mode', 'st_size', 'st_mtime_ns', 'st_ctime_ns')
        need(all(getattr(before, k) == getattr(after, k) for k in fields), 'NemoChonk model identity changed: ' + name)


def preflight(*, offline=False, full=False):
    seal = checked_json(SEAL)
    need(seal == {'commit': COMMIT, 'sha256': runtime_hashes()}, 'NemoChonk runtime seal differs')
    code = ('from localllm.models.nano95.profile import assets; assets(' + str(full) + ')')
    subprocess.run(['/usr/bin/python3', '-B', '-c', code], cwd=REPO, env=environment(cpu=True),
                   user=1000, group=1000, extra_groups=[], timeout=360, check=True)
    if not offline:
        authorize_activation()


def slot_context(endpoint):
    need(endpoint in (LAN, TRIAL), 'Unreviewed NemoChonk endpoint')
    return CTX if endpoint == LAN else TRIAL_CTX


def argv(proposals, endpoint):
    ctx = slot_context(endpoint)
    need(type(proposals) is int and proposals in DRAFTS and (endpoint == TRIAL or proposals == 0),
         'NemoChonk normal LAN recipe is no-draft; MTP is loopback-only')
    host, port = endpoint
    return [str(ENGINE), '-m', str(WEIGHTS / next(iter(ASSETS))), '--mmproj', str(WEIGHTS / next(reversed(ASSETS))),
            '--alias', PROFILE, '--host', host, '--port', str(port),
            '--cors-origins', 'localhost' if endpoint == TRIAL else f'http://{host}:{port}',
            '--no-ui-mcp-proxy', '--no-slots', '--metrics', '--jinja', '--reasoning-format', 'deepseek',
            '--fit', 'off', '--gpu-layers', 'all', '--split-mode', 'layer', '--tensor-split', '11,10,9,11',
            '--ctx-size', str(ctx * SLOTS), '--parallel', str(SLOTS), '--no-kv-unified',
            '--cache-type-k', 'f16', '--cache-type-v', 'f16', '--batch-size', '1024', '--ubatch-size', '512',
            '--cache-ram', '2048', '--no-context-shift', '--threads', '6', '--threads-batch', '6',
            '--no-mmproj-offload', '--no-warmup', '--log-colors', 'off',
            '--spec-type', 'draft-mtp' if proposals else 'none'] + (
                ['--spec-draft-n-max', str(proposals), '--spec-draft-ngl', 'all'] if proposals else [])


def contract(proposals, *, expires=None):
    trial = expires is not None
    value = {'schema': 1, 'phase': 'hive-commissioning' if trial else 'normal-hive',
             'profile': PROFILE, 'commit': COMMIT, 'revision': REVISION,
             'argv': argv(proposals, TRIAL if trial else LAN), 'proposals': proposals, 'runtime_seal_sha256': digest(SEAL),
             'models': {k: [n, h] for k, (n, h) in ASSETS.items()}, 'policy_sha256': source_hashes(POLICIES, digest)}
    if trial:
        need(type(expires) is int and 0 < expires - time.monotonic() <= 1800,
             'NemoChonk commissioning authority expired or exceeds its bound')
        # procfs sysctl reads are small; the multi-MiB model hashing buffer is not valid here.
        boot = Path('/proc/sys/kernel/random/boot_id').read_bytes()
        value.update(expires_monotonic=expires, boot_sha256=hashlib.sha256(boot).hexdigest())
    return value


def authorize_activation():
    trial = TRIAL_APPROVAL.exists() or TRIAL_APPROVAL.is_symlink()
    need(not trial or not (APPROVAL.exists() or APPROVAL.is_symlink()), 'Two NemoChonk grants present; no launch')
    permission = checked_json(TRIAL_APPROVAL if trial else APPROVAL)
    need(isinstance(permission, dict), 'NemoChonk grant must be data-only exact JSON')
    expires = permission.get('expires_monotonic') if trial else None
    need((not trial or type(expires) is int) and permission == contract(permission.get('proposals'), expires=expires),
         'NemoChonk is locked: no exact Hive permission')
    return permission
