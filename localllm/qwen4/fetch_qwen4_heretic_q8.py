#!/usr/bin/env python3
"""Pinned Heretic Q8/BF16 vision assets. Download and verify as UID1000 only."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
from urllib.parse import quote
from urllib.request import urlopen

DATA = Path('/home/user/.local/share/localllm-strata')
PROFILE = 'qwen4-35b-a3b-heretic-q8'
PUBLISHER = 'synthetic0x/Qwen4-35B-A3B-Heretic-GGUF'
REVISION = 'b5c965ca66e7d3dc12d1278b30ccd7639b48b82f'
MODEL = 'Qwen4-35B-A3B-Heretic-Q8_0.gguf'
VISION = 'mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf'
DRAFT = 'mtp-Qwen4-35B-A3B-Heretic-Q8_0.gguf'
ASSETS = {
    MODEL: (59_402_710_752, 'ea8d8436010048759950f20954f78be20a5fea315982053ec70a0609f214a0ab'),
    VISION: (902_822_464, '52b5772e3d014de618001015fda403c6ce68738bf244c4ee2f6bee2c2b2ac4d1'),
    DRAFT: (2_001_707_936, '347fefe44de6260499b87a43fb9cda0feadec82f17ed2c84f4d8f43db527dafd'),
}
FOLDER = DATA / 'profiles' / PROFILE / 'publisher'


def require_file(path):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_uid != 1000 or st.st_nlink != 1 or st.st_mode & 0o077:
        raise RuntimeError(f'Unsafe asset: {path.name}')
    return st


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(path, name, *, full=True):
    size, want = ASSETS[name]
    st = require_file(path)
    if st.st_size != size or (full and digest(path) != want):
        raise RuntimeError(f'Pinned size or SHA-256 mismatch: {name}; not published')


def range_fetch(url, partial, size, have):
    """Resume the exact prefix using bounded, checked and non-overlapping CDN ranges."""
    window = 64 * 1024**2
    workers = 8

    def part(start):
        end = min(size, start + window)
        path = partial.with_name(partial.name + f'.{start}-{end}')
        if path.is_symlink() or path.exists():
            written = require_file(path).st_size
            if written == end-start:
                return start, end, path
            if written > end-start:
                raise RuntimeError('Interrupted range is oversized; not assembled')
        else:
            fd = os.open(path, os.O_WRONLY | os.O_EXCL | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            os.close(fd)
        # Check the exact Content-Range with a bounded streaming read. Do not accept a 200/full-file response.
        from urllib.request import Request
        import time
        for attempt in range(3):
            try:
                lo = start + path.stat().st_size
                req = Request(url, headers={'Range': f'bytes={lo}-{end-1}', 'Accept-Encoding': 'identity'})
                deadline = time.monotonic()+110
                with urlopen(req, timeout=25) as response, path.open('ab', buffering=0) as out:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {lo}-{end-1}/{size}':
                        raise RuntimeError('CDN did not return the exact pinned byte range')
                    while lo < end:
                        before = time.monotonic()
                        if before >= deadline:
                            raise TimeoutError('Range progress deadline')
                        data = response.read(min(2*1024**2, end-lo))
                        if not data:
                            raise OSError('CDN range ended early')
                        if out.write(data) != len(data):
                            raise OSError('Short disk write')
                        lo += len(data)
                        time.sleep(max(0., len(data)/(8*1024**2) - (time.monotonic()-before)))
                if require_file(path).st_size != end-start:
                    raise OSError('CDN range byte count differs')
                return start, end, path
            except OSError as exc:
                if attempt == 2 or getattr(exc, 'code', None) in (401,403,429):
                    raise RuntimeError(f'Range transfer stopped at {start}: {type(exc).__name__}') from None
                time.sleep(2 ** attempt)
    with ThreadPoolExecutor(max_workers=workers) as pool, partial.open('ab') as out:
        # Fill the next bounded set while the earliest part drains. Do not accumulate unbounded fragments.
        offsets = iter(range(have, size, window))
        queued = deque(pool.submit(part, x) for _, x in zip(range(2*workers), offsets))
        while queued:
            start, end, path = queued.popleft().result()
            if out.tell() != start:
                raise RuntimeError('Partial length changed during range assembly')
            with path.open('rb') as inp:
                shutil.copyfileobj(inp, out, 4*1024**2)
            out.flush()
            os.fsync(out.fileno())
            path.unlink()
            print(f'Assembled {end:,}/{size:,} public asset bytes', flush=True)
            next_start = next(offsets, None)
            if next_start is not None:
                queued.append(pool.submit(part, next_start))


def fetch(name, base, rate, *, ranged=False):
    dst = FOLDER / name
    partial = FOLDER / (name + '.partial')
    if dst.exists() or dst.is_symlink():
        verify(dst, name)
        return
    size = ASSETS[name][0]
    if partial.exists() or partial.is_symlink():
        have = require_file(partial).st_size
    else:
        fd = os.open(partial, os.O_WRONLY | os.O_EXCL | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        os.close(fd)
        have = 0
    if have > size or shutil.disk_usage(FOLDER).free - max(0, size - have) < 118 * 1024**3:
        raise RuntimeError('Asset would violate disk reserve, or partial is oversized')
    if have < size and ranged:
        range_fetch(base + quote(name), partial, size, have)
    elif have < size:
        # Credential-free public revision, no --include / bearer / redirect header dumps.
        subprocess.run(['/usr/bin/curl', '-q', '-fL', '--proto', '=https', '--proto-redir', '=https',
                        '--connect-timeout', '20', '--speed-limit', '1024', '--speed-time', '90',
                        '--max-time', '3200', '--retry', '2', '--retry-max-time', '3300',
                        '--limit-rate', rate, '--continue-at', '-', '--output', str(partial),
                        base + quote(name)], check=True)
    print(f'Checking all bytes: {name}', flush=True)
    verify(partial, name)
    os.rename(partial, dst)
    print(f'Pinned asset verified: {name}', flush=True)


def official_hub_model():
    """Use the publisher's normal HF/Xet transport in a separate downloader venv."""
    from huggingface_hub import hf_hub_download
    dst = FOLDER / MODEL
    if dst.exists() or dst.is_symlink():
        verify(dst,MODEL)
        return
    work=FOLDER/'hf-xet-download'
    work.mkdir(mode=0o700,exist_ok=True)
    if work.is_symlink() or work.stat().st_uid != 1000 or work.stat().st_mode&0o077:
        raise RuntimeError('Unsafe Hugging Face transport directory')
    if shutil.disk_usage(work).free < ASSETS[MODEL][0]+155*1024**3:
        raise RuntimeError('Insufficient free disk for independent HF transport and preparation reserve')
    print('Retrieving the exact publisher revision using official anonymous Hugging Face transport.',flush=True)
    p=Path(hf_hub_download(PUBLISHER,MODEL,revision=REVISION,local_dir=work,token=False,etag_timeout=20))
    if p!=work/MODEL:raise RuntimeError('Unexpected Hugging Face file destination')
    print('Checking all bytes from the Hugging Face transport.',flush=True)
    verify(p,MODEL)
    os.rename(p,dst)
    print(f'Pinned asset verified: {MODEL}',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rate', default='48M', choices=('24M','48M','64M'))
    p.add_argument('--attachments-only', action='store_true')
    p.add_argument('--model-only', action='store_true')
    p.add_argument('--ranges', action='store_true', help='model-only: capped, validated and non-overlapping byte ranges')
    p.add_argument('--hf-xet', action='store_true', help='model-only: standard HF/Xet transport in a separate Python environment')
    a = p.parse_args()
    if (a.ranges or a.hf_xet) and (not a.model_only or (a.ranges and a.hf_xet)):
        p.error('choose at most one alternative transport, for --model-only')
    if a.attachments_only and a.model_only:
        p.error('choose only one asset subset')
    os.umask(0o077)
    if os.geteuid() != 1000 or os.environ.get('HOME') != '/home/user' or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Use actual UID1000, exact home, GPUs hidden')
    for parent in (FOLDER.parent, *FOLDER.parent.parents):
        if parent.is_symlink() or not parent.is_dir():
            raise RuntimeError(f'Unsafe asset directory: {parent}')
    FOLDER.mkdir(mode=0o700, exist_ok=True)
    st = FOLDER.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != 1000 or st.st_mode & 0o077:
        raise RuntimeError('Unsafe publisher directory')
    lockname = 'fetch-model.lock' if a.model_only else 'fetch-attachments.lock'
    lock = os.open(FOLDER / lockname, os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not (a.model_only or a.attachments_only):
        model_lock = os.open(FOLDER / 'fetch-model.lock', os.O_NOFOLLOW | os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(model_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base = f'https://huggingface.co/{PUBLISHER}/resolve/{REVISION}/'
    with urlopen(base + 'SHA256SUMS', timeout=20) as r:
        sums = dict((name, sha) for sha, name in (line.split(maxsplit=1) for line in r.read(16384).decode().splitlines() if line.strip()))
    if any(sums.get(name) != sha for name, (_, sha) in ASSETS.items()):
        raise RuntimeError('Publisher SHA256SUMS differs from the independent pinned blob metadata')
    if a.hf_xet:
        official_hub_model()
    else:
        for name in ((MODEL,) if a.model_only else (VISION,DRAFT) if a.attachments_only else tuple(ASSETS)):
            fetch(name, base, a.rate, ranged=a.ranges)


if __name__ == '__main__':
    main()
