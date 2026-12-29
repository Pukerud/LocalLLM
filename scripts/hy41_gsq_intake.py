#!/usr/bin/env python3
"""CPU-only HY4.1 intake for an idle worker. Never runs publisher code or starts inference."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import threading
import time
import urllib.request

ROOT = Path('/home/user/.local/share/localllm-hy41-gsq-20261229')
GSQ = 'ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF/resolve/d889a8ef40bc02a08db0719920607c095de81541'
GCSA = 'GCSA-AiLab/Hy4.1-Flash-Uncensored-LoRA/resolve/54cb8cf37b459fcd2f322463d8cc48e78dc74c08'
BASE = 'Hy4.1-flash-GSQ-RCO-Q3_K_S.gguf'
TABLE = 'Hy4.1-flash-Engram-BF16.gguf'
VISION = 'mmproj-Hy4.1-flash-Q8_0.gguf'
DRAFT = 'dfly-Hy4.1-flash-Q8_0.gguf'
PINS = {
    BASE: (GSQ, 68667235264, 'a9174ebda6b92deacafd8a234a30793e71ce4594efac8f935b4b16d0234e01e5'),
    TABLE: (GSQ, 126721232160, '2062be9cf44f8295d9866d018d7be5da56154895097ddb2ff9807d0e75c3c6e6'),
    VISION: (GSQ, 784523840, 'b7b688b491010a5e28efe1caec5911851a6a2b707b655e852db141e82e08b01c'),
    DRAFT: (GSQ, 910535456, 'fc0a3f8a28edb5e52aee5bcb2f678ab033017c125cd5432222e6e6f3baaa210d'),
    'adapter_model.safetensors': (GCSA, 109079368, '9353567fe624a444736af3b16f07c4ddbbd5d094f3491020b3b2dd2d01895a02'),
    'adapter_config.json': (GCSA, 290, '81cf4465b1cea206602e37b02d2a86334bfcf6e6f002f8189b8f0aef0830654a'),
}
DERIVED_BYTES = 70848011200
FLOOR = (128 << 30) + DERIVED_BYTES + (5 << 30)
abort = threading.Event()
lock = threading.Lock()
start = time.monotonic()


def require(value, reason):
    if not value:
        raise ValueError(reason)


def gate():
    def run(*args):
        return subprocess.check_output(args, timeout=6).strip()
    require(not abort.is_set() and time.monotonic()-start < 3350, 'Intake cancelled or deadline reached')
    require(run('systemctl', 'is-active', 'osn.service') == b'active' and not run('sudo', '-n', 'docker', 'ps', '-q'), 'Rental/admission changed')
    require(not run('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader') and
            not run('ss', '-Hlnt', '( sport = :8080 or sport = :18080 )'), 'Workload appeared')
    require(os.readlink('/hive/miners/custom/llm-hosting/current') == 'profiles/hy4.1-flash-unbound-iq2_m', 'Selection changed')
    require(shutil.disk_usage(ROOT.parent).free > FLOOR, 'Preserve free space for derivative and rentals')


def trusted(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_uid == 1000 and stat.S_IMODE(info.st_mode) == 0o600 and
            info.st_nlink == 1 and path.resolve() == path, 'Unsafe intake file')
    return info


def fetch(name):
    try:
        repo, size, pin = PINS[name]
        path = ROOT/name
        part = ROOT/(name+'.part')
        require(not (os.path.lexists(path) and os.path.lexists(part)), 'Ambiguous intake state')
        done = os.path.lexists(path)
        src = path if done else part
        h = hashlib.sha256()
        gate()
        if not os.path.lexists(src):
            with src.open('xb'):
                pass
        record = trusted(src)
        require(record.st_size <= size and (not done or record.st_size == size), 'Invalid intake size')
        pos = 0
        with src.open('rb') as f:
            require(os.path.samestat(record, os.fstat(f.fileno())), 'Changed intake inode')
            while data := f.read(4 << 20):
                if abort.is_set() or pos % (512 << 20) == 0:
                    gate()
                pos += len(data)
                h.update(data)
        if pos < size:
            gate()
            headers = {'Accept-Encoding': 'identity', 'User-Agent': 'LocalLLM/1.0'}
            if pos:
                headers['Range'] = f'bytes={pos}-'
            req = urllib.request.Request(f'https://huggingface.co/{repo}/{name}', headers=headers)
            with urllib.request.urlopen(req, timeout=38) as r, src.open('ab') as f:
                require(r.url.startswith('https://') and os.path.samestat(os.fstat(f.fileno()), record) and f.tell() == pos, 'Intake target changed')
                require((not pos and r.status == 200) or (r.status == 206 and r.headers.get('Content-Range') == f'bytes {pos}-{size-1}/{size}'), 'Invalid response offset')
                require(int(r.headers.get('Content-Length', size-pos)) == size-pos, 'Invalid response size')
                checked = -1
                while pos < size:
                    if abort.is_set() or time.monotonic()-checked > 2:
                        with lock:
                            gate()
                        checked = time.monotonic()
                    data = r.read(min(4 << 20, size-pos))
                    require(data and not abort.is_set(), 'Short download or cancelled')
                    h.update(data)
                    f.write(data)
                    pos += len(data)
                    if pos // (8 << 30) != (pos-len(data)) // (8 << 30):
                        print(name, pos, '/', size, 'elapsed', round(time.monotonic()-start), flush=True)
                require(not r.read(1), 'Excess data')
                f.flush()
                os.fsync(f.fileno())
        gate()
        current = trusted(src)
        require(pos == size == current.st_size and os.path.samestat(current, record) and h.hexdigest() == pin, 'Pin mismatch: '+name)
        if not done:
            require(not os.path.lexists(path), 'Existing final file')
            os.link(part, path, follow_symlinks=False)
            part.unlink()
            trusted(path)
            fd = os.open(ROOT, os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        print('Verified SHA256', name, pos, flush=True)
    except BaseException:
        abort.set()
        raise


def main():
    require(os.geteuid() == os.getuid() == 1000 and os.getenv('CUDA_VISIBLE_DEVICES') == '' and
            os.uname().nodename == 'OctaSpace-WorkerFifteen', 'GPU-hidden model owner only')
    os.umask(0o077)
    gate()
    ROOT.mkdir(mode=0o700, exist_ok=True)
    require(ROOT.resolve() == ROOT and ROOT.stat().st_uid == 1000 and stat.S_IMODE(ROOT.stat().st_mode) == 0o700, 'Untrusted model folder')
    missing = sum(size for name, (_, size, _) in PINS.items() if not os.path.lexists(ROOT/name))
    require(shutil.disk_usage(ROOT).free > missing + FLOOR, 'Insufficient free disk including reserve and staging')
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, PINS))
    gate()
    print('GSQ_INTAKE_OK', len(PINS), 'files; free', shutil.disk_usage(ROOT).free, flush=True)


if __name__ == '__main__':
    main()
