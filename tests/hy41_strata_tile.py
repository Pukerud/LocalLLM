"""A/B the four-token image projection using synthetic tensors only, on the separate CPU host."""
import argparse
import collections
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess as sp
import tempfile
import time

from hy41_strata_tune import TUNE, http, require, variant

HERE = Path(__file__).resolve().parent


def compare(tree, original, metadata):
    native = tree / 'engine/src/hy4flash_gguf'
    require(metadata.stat().st_size == 784523840 and metadata.stat().st_blocks <= 64 and
            http.kit.sha(metadata) == 'aca41af3e6641f61809b91862c70ef015df95a117a4bb229fe95335f52ae2974',
            'requires the sparse test directory, never a real projector')
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        alt = work / 'tiled'
        variant(native, alt, {'vision_cpu.cpp': '25d2ed1288dc7593ca65b801140b52b525d3c52e5db66ea3f64e3c2a8a867051'},
                'linear.patch')
        shutil.copyfile(TUNE/'vision_tile.inc', alt/'vision_tile.inc')
        with (work/'synthetic.gguf').open('xb') as f, metadata.open('rb') as src:
            f.write(src.read(32768))
            f.truncate(784523840)
        def build(name, *args):
            exe = work / name
            sp.run([*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++20', '-O3', '-mavx2', '-mfma', '-mf16c',
                    '-pthread', *args, '-I', tree/'engine/include', '-o', exe], check=True, cwd=work, timeout=150)
            return exe
        paths = (native, alt)
        bins = [build(f'linear{i}', '-I', p, HERE/'hy41_strata_tile.cpp') for i, p in enumerate(paths)]
        stats = [collections.defaultdict(list) for _ in paths]
        expected = None
        for i in (0, 1, 1, 0):
            r = sp.run([bins[i]], cwd=work, capture_output=True, timeout=120, check=True)
            if expected is None:
                expected = r.stdout
            require(r.stdout == expected and len(expected) == 4*(8+23+96)*(1152+4304+1152+3072), 'linear mismatch')
            for line in r.stderr.decode().splitlines():
                key, ms = line.rsplit(' ', 1)
                stats[i][key].append(float(ms))
        print('CPU_TILE_PARITY', len(expected)//4, 'bit-identical synthetic output values including tails')
        require(len(stats[0]) == 4 and set(stats[0]) == set(stats[1]), 'missing shape')
        for key in stats[0]:
            require(all(len(s[key]) == 14 for s in stats), 'missing samples')
            before, after = [statistics.median(s[key]) for s in stats]
            print('CPU_LINEAR_MEDIAN_MS', key, round(before, 3), round(after, 3), round(before/after, 3))
        # Exercise both pathways, two independent inputs and cooperative cancellation.
        # Seed the file once using the original sparse-data initializer in the fixture.
        fixture = HERE/'hy41_strata_projector.cpp'
        source = original/'engine/src/hy4flash_gguf/vision_cpu.cpp'
        require(http.kit.sha(source) == '5e19f9255b683b321b971430ba86f9e6e067e2751e71864de4bb6839dd0a49c2',
                'wrong sequential reference')
        seed = build('seed', '-DGSQ_WIDE', '-I', original/'engine/include', source, fixture)
        ref = sp.check_output([seed], cwd=work, stderr=sp.PIPE, timeout=120)
        require(len(ref) == 44*3072*4, 'wrong image sizes')
        project = [build(f'paired{i}', '-DGSQ_WIDE', '-DASYNC_GSQ', p/'vision_cpu.cpp', fixture)
                   for i, p in enumerate(paths)]
        times = [[], []]
        for i in (0, 1, 1, 0, 1, 0):
            start = time.monotonic()
            data = sp.check_output([project[i]], cwd=work, stderr=sp.PIPE, timeout=120)
            times[i].append(time.monotonic()-start)
            require(data == ref, 'paired projections differ')
        a, b = [statistics.median(samples) for samples in times]
        print('CPU_PROJECTOR_TILE_OK', len(ref)//4, 'bit-identical; paired process median seconds',
              round(a, 4), round(b, 4), 'ratio', round(a/b, 3))


if __name__ == '__main__':
    http.kit.offline()
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('tree', 'original', 'metadata'):
        parser.add_argument(key, type=lambda s: Path(s).resolve(strict=True))
    args = parser.parse_args()
    compare(args.tree, args.original, args.metadata)
