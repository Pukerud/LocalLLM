"""Pinned Strata 0.1.74 CUDA12 GGUF engine for the existing Heretic Q8 profile.

No installation, selector, service, or permission writes. The signed .strata
binary is not the GGUF engine. Keep the .73 frontend's inference code,
tokenizer, vision, CUDA libraries and full model pin checks. Use an isolated
frontend copy with only the read-only discovery session fix.
"""
import hashlib
import os
from pathlib import Path
import stat
import subprocess

from localllm.core.engine_safety import SafetyError

VERSION = '0.1.74'
TAG = 'v0.2.26'
SOURCE = '119f81f2eff98c9a4516fe563c90cb51ff9fd9f3'
COMPONENT = 'strata-q4-lite'
SIGNER = '5d1bc23abbeffd0d'
ASSET = 'strata-q4-lite-0.1.74-linux-x86_64-cuda-cuda12.tar.gz'
ASSET_BYTES = 994779817
ASSET_SHA256 = '7aeaccedbf7bae025bdebfabde204957a2817adccb68bd4b9a2a710f2114567e'
MANIFEST_SHA256 = '1e88eafde332c5c6cb43a3344e12e1e247e9d8d91c73fcfed67d65c8243344d5'
FEED_SHA256 = '686f8679c94749551dede3e1e80a02c9160ecaa1bb099d2b4efdfbde3ac02fba'
ROOT = Path('/home/user/.local/share/localllm-strata/runtimes/0.1.74-qwen4-cuda12-20261204')
PAYLOAD = ROOT / 'payload'
MANIFEST = PAYLOAD / 'engine-component.json'
ENGINE = PAYLOAD / 'strata'
FRONTEND = ROOT / 'terminal-owned'
BASE = 'quad-4-pipe'
PLAIN = 'quad-4-cuda74'
OVERLAP = 'quad-4-cuda74-overlap'
MTP = 'quad-4-cuda74-mtp1'
MMAP = 'quad-4-cuda74-mmap'
PIPE4 = 'quad-4-cuda74-mmap-pipe4'
BALANCED = 'quad-4-cuda74-mmap-balanced'
COPY = 'quad-4-cuda74-mmap-copy'
MAPPED_MTP = 'quad-4-cuda74-mmap-mtp1'
MAPPED_MTP2 = 'quad-4-cuda74-mmap-mtp2'
# Same signed executable, Q8 bytes, KV format/residency, context, vision, and
# four-card order throughout. Only reviewable scheduling and RAM-source deltas.
MAPPED = (MMAP, PIPE4, BALANCED, COPY, MAPPED_MTP, MAPPED_MTP2)
TUNING = (MMAP, MAPPED_MTP, PIPE4, BALANCED, COPY, OVERLAP, MAPPED_MTP2)
CASES = (PLAIN, OVERLAP, MTP, *MAPPED)
DRAFTS = {MTP: 1, MAPPED_MTP: 1, MAPPED_MTP2: 2}
RUNTIME_FILES = {
    'engine-component.json': (None, MANIFEST_SHA256),
    'strata': (517063408, '3dd1fb6ebac98c76ef1f378de45a0df30d10e5e4a23b55efb19eeefe19c51054'),
    'BUILD.json': (186, 'a19ec3219bdcb81b6661112ffa6b23e9b589cfb5197770852387371446d0bb19'),
    'SYSTEM-LIBS.txt': (87, '438bf959ad70b9f3f914e561399772e5dfdd007bbbc1c7d3cefa255cf016bda4'),
    'libcublas.so.12': (105140976, 'd63456d94f1b8e2408a8a9538c8740eb474c9eba48a84f420b15e2e10fbcd048'),
    'libcublasLt.so.12': (749205904, '96ddf4891ca4f4ed1475966783a9185df2abd64a81c3cc713b96d036696fc541'),
    'libcudart.so.12': (741088, '256e6409e4f06f618e1fb53d4844a6b81cdded1013afa8ade40c22f99eb133b7'),
    'strata-q4-lite': (386431264, 'afba42f2bb8404259c71d1e9c9995deacf293836d81f2c96f03a9b8be1a25c04'),
    'strata-vision': (1704648, 'd703b41ec33cda020cdf792884c32b0d735fe98b0dd187d0689a0c7d01d0ec0f'),
    'licenses/nvidia-cuda-runtime.txt': (137241, '119821dbcfec261b8874373d9110615e93c0409aab5526fecdda0b0078289d9e'),
    'licenses/strata-static-components.txt': (4867, 'f97bbda06aaa8aac6160b93afbbf02f92b7982e02f837d5dcea71d8481e88107'),
}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(stream)


def _digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b''):
        h.update(chunk)
    return h.hexdigest()


def checked_payload(*, full=False):
    for p in (ROOT, PAYLOAD, PAYLOAD/'licenses'):
        st = p.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != 1000 or st.st_mode & 0o022:
            raise SafetyError('Unsafe isolated Qwen4 CUDA12 payload directory')
    paths = {str(p.relative_to(PAYLOAD)) for p in PAYLOAD.rglob('*') if not p.is_dir() or p.is_symlink()}
    if paths != set(RUNTIME_FILES):
        raise SafetyError('Unrecorded or missing Qwen4 CUDA12 payload')
    for name, (size, sha) in RUNTIME_FILES.items():
        p = PAYLOAD/name
        st = p.lstat()
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != 1000 or st.st_mode & 0o022 or st.st_nlink != 1 or
                (size is not None and st.st_size != size) or (size is None and st.st_size > 65536) or
                ((full or p == MANIFEST) and digest(p) != sha)):
            raise SafetyError('Pinned Qwen4 CUDA12 payload changed: '+name)


def cpu_probe(environment):
    if os.geteuid() != 1000 or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or environment.get('CUDA_VISIBLE_DEVICES') != '':
        raise SafetyError('Native metadata probe requires UID1000 with CUDA devices hidden')
    env = dict(environment)
    for flag, expected in (('--version', 'strata '+VERSION), ('--geometry', 'q4_lite')):
        z = subprocess.run([ENGINE, flag], env=env, cwd=ROOT, check=True, capture_output=True, text=True, timeout=8)
        if z.stdout.strip() != expected:
            raise SafetyError('Qwen4 release binary identity metadata differs: '+flag)


def recipe(base, case):
    slots,groups,prefill,resident,cuts,spec,draft,piped = base
    n = DRAFTS.get(case,0)
    return slots,4 if case==PIPE4 else groups,prefill,resident,('9,20,31' if case==BALANCED else cuts),n+1 if n else spec,bool(n),case==OVERLAP


def configure(cfg, case, draft_dir):
    if case not in CASES:
        raise SafetyError('Unreviewed CUDA12 Qwen4 arm')
    env = dict(cfg['env'], STRATA_Q4_OPT='1')
    args = list(cfg['args'])
    if case == OVERLAP:
        env['STRATA_PIPED_CONCURRENT'] = '1'
        # No change to transfer overlap, borrowing, or the 2,048 token chunk.
        # Short agent inputs stay on the old scheduler; only longer reads compete.
        env['STRATA_PIPED_CONCURRENT_MIN'] = '8192'
    if case in MAPPED:
        args += ['--mmap-experts']  # exact file-backed experts; don't pin a duplicate host arena
    if case == PIPE4:
        args[args.index('--batch-groups')+1] = '4'
    if case == COPY:
        env.update(STRATA_SLOT_COPY_DIRECT='1', STRATA_SLOT_COPY_BATCHSYNC='1')
    n = DRAFTS.get(case,0)
    if n:
        # A window cannot self-commit before its speculative rows are verified.
        env.update(STRATA_BATCH_SELF_COMMIT='0', STRATA_PIPED_MTP=str(n))
        args[args.index('--spec')+1] = str(n+1)
        args += ['--mtp', str(draft_dir), '--batch-mtp', '--spec-min-p', '0.5']
    return dict(cfg, exe=str(ENGINE), cwd=str(FRONTEND), env=env, args=args,
                layer_split='9,20,31' if case==BALANCED else cfg['layer_split'],drafting='mtp' if n else 'off')
