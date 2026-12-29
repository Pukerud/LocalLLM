"""Compare only the two reviewed builds' real host objects with synthetic input.

No NVCC, CUDA libraries, model files, worker action, or engine launch. Supply the
private clean build directories, not a serving installation. Unrecognized object
files cannot be linked. Rebuilt objects may need separate review and new pins.
"""
import argparse
import collections
import os
from pathlib import Path
from statistics import median
import subprocess as sp
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts/hy41-strata'))
import candidate as c
from dependencies import inventory

HEADERS = '806a3d4af4bd0ffd8f07e663d2484e1151810f65fe6956d49b8c4d7acf2dc3de'
OBJECTS = {
    'sampler': ('6bdc892cea1112d0300ae3a8f07b7c7f681e664c2e48f74332b02be87f932a15',
                'e2148b8d3374c91f4ea89842abd63ce2fece9e0ed91ba55a96e0ecaa29f81e63'),
    'vision_cpu': ('7aed740e37ab9b31ca444a0917a98ba28d014e82293b17091c33720afc37f5f7',
                   'a06187fd4c7e30ba3a54d8a34ccc59c8c3318e135be8ce5f9fbeef72e1c9b5f2'),
}


def build(work, roots):
    cxx = os.environ['CXX']
    c.require(Path(cxx).is_absolute() and sp.check_output([cxx, '-dumpfullversion']).strip() == b'11.2.0',
              'expected private GCC 11.2.0')
    for arm, root in enumerate(roots):
        headers = root / 'tree/engine/include'
        c.require(inventory(c.manifest(headers)) == HEADERS, 'changed headers')
        for name, pins in OBJECTS.items():
            src = root / 'build/CMakeFiles/strata_hy4_flash.dir/src/hy4flash_gguf' / (name + '.cpp.o')
            obj = work / (name + str(arm) + '.o')
            c.require(src.is_file() and not src.is_symlink() and src.stat().st_size < 16 << 20, 'wrong object')
            obj.write_bytes(src.read_bytes())
            c.require(c.sha(obj) == pins[arm], 'unapproved CPU object')
            flags = ['-DGSQ_LINK_OBJECT'] if name == 'sampler' else ['-DASYNC_GSQ', '-DGSQ_LABEL_SHAPE']
            test = 'sampler' if name == 'sampler' else 'projector'
            args = [cxx, '-std=c++20', '-O3', '-pthread', '-I', headers, HERE / f'hy41_strata_{test}.cpp', obj]
            sp.run([*args, *flags, '-o', name + str(arm)], cwd=work, check=True, timeout=120)
            if name == 'vision_cpu' and arm == 0:
                sp.run([*args, *flags, '-DGSQ_SEED_ONLY', '-o', 'seed'], cwd=work, check=True, timeout=120)


def compare(work, metadata):
    c.require(metadata.stat().st_size == 784523840 and metadata.stat().st_blocks <= 64 and
              c.sha(metadata) == 'aca41af3e6641f61809b91862c70ef015df95a117a4bb229fe95335f52ae2974',
              'expected the sparse directory test fixture, never a real projector')
    with (work / 'synthetic.gguf').open('xb') as out, metadata.open('rb') as src:
        out.write(src.read(32768))
        out.truncate(784523840)
    sp.run([work / 'seed'], cwd=work, check=True, timeout=30)
    reference = None
    times = [collections.defaultdict(list), collections.defaultdict(list)]
    for arm in (0, 1, 1, 0):
        r = sp.run([work / f'sampler{arm}'], cwd=work, check=True, capture_output=True, timeout=90)
        if reference is None:
            reference = r.stdout
        c.require(len(reference) == 444 * 4 and r.stdout == reference, 'different token IDs')
        for line in r.stderr.decode().splitlines():
            key, value = line.split()
            times[arm][key].append(float(value))
    for name in ('full', 'greedy', 'top20'):
        c.require(all(len(a[name]) == 128 and min(a[name]) > 0 for a in times), 'missing sample')
        before, after = [median(a[name]) for a in times]
        print('OBJECT_PICK_MS', name, round(before, 6), round(after, 6), round(before / after, 3), flush=True)
    print('OBJECT_PICK_OK 444 identical synthetic selections', flush=True)
    reference = None
    seconds = [[], []]
    for arm in (0, 1, 1, 0, 1, 0):
        then = time.monotonic()
        data = sp.check_output([work / f'vision_cpu{arm}'], cwd=work, timeout=150)
        elapsed = time.monotonic() - then
        if reference is None:
            reference = data
        c.require(len(reference) == 2 * 150 * 3072 * 4 and data == reference, 'different image features')
        seconds[arm].append(elapsed)
        print('OBJECT_PAIR_S', arm, round(elapsed, 4), flush=True)
    before, after = map(median, seconds)
    print('OBJECT_PAIR_OK 448x320 x2; 921600 identical values; process median s',
          round(before, 4), round(after, 4), round(before / after, 3))


if __name__ == '__main__':
    c.offline()
    p = argparse.ArgumentParser(description=__doc__)
    for label in ('original', 'candidate', 'sparse_directory'):
        p.add_argument(label, type=lambda path: Path(path).resolve(strict=True))
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        build(Path(temp), (a.original, a.candidate))
        compare(Path(temp), a.sparse_directory)
