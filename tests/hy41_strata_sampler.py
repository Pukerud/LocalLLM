"""Run the pinned HY4 CPU sampler on deterministic synthetic logits, not a serving model."""
import argparse
import collections
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess as sp
import tempfile

from hy41_strata_tune import TUNE, http, require, variant


def compare(tree):
    native = tree / 'engine/src/hy4flash_gguf'
    headers = tree / 'engine/include'
    require(http.kit.sha(headers / 'strata/hy4flash_gguf/sampler.hpp') ==
            '4718363736f3d03560d8b9843f23c0629723bb0682b0128c5d0f1212279bea79', 'unknown sampler header')
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        alt = work / 'radix'
        variant(native, alt, {'sampler.cpp': '89433807201f63a34132b0004c85706f8c545755a51d9bbf6c2c88248003dc6f'},
                'sample.patch')
        shutil.copyfile(TUNE/'gsq_sample.inc', alt/'gsq_sample.inc')
        bins = (work / 'reference', work / 'candidate')
        for i, source in enumerate((native, alt)):
            flags = ['-DCHECK_ORDER'] if i else []
            sp.run([*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++20', '-O3', '-DNDEBUG', '-Wall', '-Wextra',
                    '-I', headers, '-I', source, *flags, Path(__file__).with_suffix('.cpp').resolve(), '-o', bins[i]],
                   check=True, cwd=work, timeout=120)
        reference = None
        timings = [collections.defaultdict(list) for _ in bins]
        for i in (0, 1, 1, 0):
            run = sp.run([bins[i]], cwd=work, capture_output=True, timeout=90, check=True)
            if reference is None:
                reference = run.stdout
            require(len(reference) == 444 * 4 and reference == run.stdout, 'sampled IDs differ')
            for line in run.stderr.decode().splitlines():
                key, ms = line.split()
                timings[i][key].append(float(ms))
        for key in ('full', 'greedy', 'top20'):
            require(all(len(t[key]) == 128 and min(t[key]) > 0 for t in timings), 'missing CPU timings')
            before, after = (statistics.median(t[key]) for t in timings)
            print('SAMPLER_MEDIAN_MS', key, round(before, 5), round(after, 5), round(before/after, 3))
        print('CPU_SAMPLER_OK: 444 identical synthetic picks, ten complete order checks, exclusions and nonfinite guards')


if __name__ == '__main__':
    http.kit.offline()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tree', type=lambda s: Path(s).resolve(strict=True))
    compare(parser.parse_args().tree)
