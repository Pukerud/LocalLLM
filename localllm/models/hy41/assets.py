"""CPU-only intake of the pinned Hy4.1-Flash Unbound GGUFs. No publisher code."""
import hashlib
import os
from pathlib import Path
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPOSITORY = 'nokeepai/Hy4.1-flash-Unbound-v1.0-GGUF'
REVISION = '8d96ace875b6aa88e6a5e63922361092b8b846f7'
WEIGHTS = Path('/home/user/.local/share/localllm-hy41-20261228/model')
QUANT = 'Q8_0'
SHARDS = tuple(f'Hy4.1-flash-Unbound-v1.0-{QUANT}-{i:05d}-of-00004.gguf' for i in range(1, 5))
FIRST = SHARDS[0]
ENGRAM = 'Hy4.1-flash-Unbound-v1.0-engram-IQ4_NL.gguf'
VISION = 'mmproj-Hy4.1-flash-Unbound-v1.0-BF16.gguf'
PINS = {
    FIRST: (43871064608, '7ec01c49cfe5337753d67b89bf304aec2e2db717e6b91527e37599870f60e24c'),
    SHARDS[1]: (44126485184, 'feb466b828730136f5040f9b0b2bb0717165196a7b97811bf3d50c2a6561c0a8'),
    SHARDS[2]: (44123748352, '05cbf27d35737f0513cafd618919f9e9158696827af5d9500e53127903fb93b3'),
    SHARDS[3]: (33377334240, '88ef1485e40431efb9468b35f4a7f3600c2f2eec53eae8f5c008061196c59bea'),
    ENGRAM: (35640834624, 'd7a40ee13b084f8615b08327cb1ada0d5c25a22e5f24fb76ee6dfc7cd73ec77e'),
    VISION: (1044397792, '39f6ed11a8b809fc3d4fd08eaa41336993bd6bd7e89e884ea22fba9f10b5b646'),
}


def fetch(name):
    size, expected = PINS[name]
    path = WEIGHTS / name
    part = path.with_suffix('.partial')
    relative = f'{QUANT}/{name}' if name in SHARDS else name
    url = f'https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{relative}'
    for p in (part, path):
        if p.is_symlink() or (p.exists() and (not p.is_file() or p.stat().st_nlink != 1 or p.stat().st_uid != 1000)):
            raise ValueError('Unsafe asset path: ' + p.name)
    digest = hashlib.sha256()
    local = path if path.exists() else part
    pos = 0
    if local.exists():
        with local.open('rb') as f:
            while block := f.read(4 << 20):
                digest.update(block)
                pos += len(block)
    if local == part:
        for attempt in range(5):
            if pos >= size:
                break
            try:
                request = urllib.request.Request(url, headers={'Range': f'bytes={pos}-'} if pos else {})
                with urllib.request.urlopen(request, timeout=90) as src, part.open('ab') as out:
                    if pos and (src.status != 206 or not src.headers.get('Content-Range', '').startswith(f'bytes {pos}-')):
                        raise ValueError('Bad resume offset: ' + name)
                    if int(src.headers.get('Content-Length', size - pos)) != size - pos:
                        raise ValueError('Unexpected download length: ' + name)
                    while block := src.read(4 << 20):
                        if pos + len(block) > size:
                            raise ValueError('Oversize download: ' + name)
                        out.write(block)
                        digest.update(block)
                        pos += len(block)
                        if pos % (2 << 30) == 0:
                            print(name, pos, '/', size, flush=True)
            except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
                print(name, type(exc).__name__, 'at', pos, flush=True)
                time.sleep(2 ** attempt)
    if pos != size or digest.hexdigest() != expected:
        raise ValueError('Size or digest differs: ' + name)
    if local != path:
        local.chmod(0o600)
        local.rename(path)
    print('Verified', name, flush=True)


def main():
    if os.geteuid() != 1000:
        raise SystemExit('Download as the unprivileged inference operator')
    os.umask(0o077)
    WEIGHTS.mkdir(mode=0o700, parents=True, exist_ok=True)
    if WEIGHTS.resolve() != WEIGHTS or WEIGHTS.stat().st_uid != 1000 or WEIGHTS.stat().st_mode & 0o077:
        raise SystemExit('Expected a private operator-owned model directory')
    missing = sum(size for name, (size, _) in PINS.items() if not (WEIGHTS / name).exists())
    if shutil.disk_usage(WEIGHTS).free < missing + (16 << 30):
        raise SystemExit('Insufficient disk space; no models removed')
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, PINS))


if __name__ == '__main__':
    main()
