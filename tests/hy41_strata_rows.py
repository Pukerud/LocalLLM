"""Offline CPU lane emulation using 16 deterministic rows from each of the 96 F16 targets.

A private sparse row fixture works too. The directory and sample bytes must match;
no other tensor payload is read. Assumes x86-64 F16C and FMA on the CPU test host.
"""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import tempfile

from hy41_strata_dual import HERE, KIT, require

sys.path.insert(0, str(KIT))
import candidate
import bundle


def rows(gguf):
    header = gguf.read(5491328)
    require(hashlib.sha256(header).hexdigest() == candidate.HEADER, 'unexpected derivative directory')
    at = header.index(struct.pack('<Q', 13) + b'output.weight')
    entries = {}
    for _ in range(1379):
        size, = struct.unpack_from('<Q', header, at)
        key = header[at + 8:at + 8 + size]
        at += size + 8
        dims, = struct.unpack_from('<I', header, at)
        shape = struct.unpack_from('<' + 'Q' * dims, header, at + 4)
        at += 4 + 8 * dims
        typ, offset = struct.unpack_from('<IQ', header, at)
        at += 12
        if typ != 1 or not key.endswith((b'.attn_output.weight', b'.ffn_down_shexp.weight', b'.ffn_routed_up.weight')):
            continue
        width, count = shape
        require(count == 3072 and width in (1536, 8192, 16384), 'unexpected projection shape')
        row = int(hashlib.sha256(key).hexdigest()[:10], 16) % (count // 16) * 16
        gguf.seek(len(header) + offset + 2 * row * width)
        entries[key + b'.f16'] = (width, gguf.read(32 * width))
    digest = hashlib.sha256()
    payload = bytearray()
    for name, (width, data) in sorted(entries.items()):
        digest.update(name + b'\0' + data)
        payload.extend(struct.pack('<i', width) + data)
    require(len(entries) == 96 and digest.hexdigest() == 'e5f1cb8b5aaf2e6027324a058101121f4adf4ced0cc3eec784d7905966af7d2d',
            'wrong row samples; a header alone is not enough for this test')
    return payload


def main():
    candidate.offline()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('merged', type=Path)
    args = parser.parse_args()
    with args.merged.open('rb') as f:
        payload = rows(f)
    patch = KIT / 'strata.patch'
    require(candidate.sha(patch) == bundle.INPUTS[patch.name], 'unexpected kernel patch')
    text = patch.read_text()
    start = text.index('+template<int Cols>\n+__global__ void gsq_half_mv(')
    part = text[start:text.index('\n+}\n', start) + 3].splitlines()
    require(all(line.startswith('+') for line in part), 'unexpected kernel shape')
    with tempfile.TemporaryDirectory() as path:
        root = Path(path)
        (root / 'short_kernel.inc').write_text(''.join(line[1:] + '\n' for line in part))
        exe = root / 'host-warp'
        sp.run([os.getenv('CXX', 'c++'), '-std=c++17', '-O2', '-mfma', '-mf16c', '-fno-fast-math', '-ffp-contract=off',
                '-I', root, HERE / 'hy41_strata_rows.cpp', '-o', exe], check=True, timeout=60)
        sp.run([exe], input=payload, timeout=60, check=True)


if __name__ == '__main__':
    main()
