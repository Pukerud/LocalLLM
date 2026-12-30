"""Temporary HY4 CPU sampler comparison. No inference, CUDA, or worker actions."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / 'scripts/hy41-draw'
sys.path.insert(0, str(HERE.parent / 'scripts/hy41-strata'))
import candidate as c
from candidate import require
from dependencies import inventory

TUNED = 'f07f19adcbf4155fa9a96fdc000acf5b2e80f40d354cd43b2a6080718d421a21'
OBJECT = 'e2148b8d3374c91f4ea89842abd63ce2fece9e0ed91ba55a96e0ecaa29f81e63'
SOURCE = 'b960844a2fdd79080b80f311728e1914e6cb256916ad0fd876ccbcd8be0fabb6'
PATCHED = 'd9697de801514ac7d943436dc90147028400131235f8034e9d55821018c6eb96'
MODES = ('uniform', 'peaked', 'ties', 'flat', 'greedy', 'top20')


def compile_pair(root, tmp):
    tree, build = root / 'tree', root / 'build'
    include = tree / 'engine/include'
    native = tree / 'engine/src/hy4flash_gguf'
    unit = native / 'sampler.cpp'
    target = 'CMakeFiles/strata_hy4_flash.dir/src/hy4flash_gguf/sampler.cpp.o'
    require(inventory(c.manifest(tree)) == TUNED and c.sha(unit) == SOURCE, 'not the tuned source')
    obj = build / target
    require(obj.is_file() and not obj.is_symlink() and obj.stat().st_size < 1 << 20, 'unexpected host object')
    shutil.copyfile(obj, tmp / 'tuned.o')
    require(c.sha(tmp / 'tuned.o') == OBJECT, 'unreviewed object')
    patch = LAB / 'draw.patch'
    require(c.sha(patch) == '6f878576a19d189da71e595c765d11bb512ab4b3cc95f5f8b78e87249040d4c3' and
            c.sha(LAB / 'gsq_draw.cpp') == '280a596b8fdb9ea793a057e62a448a08aa247124c8ae00796edc0d13bccffb61',
            'unreviewed overlay')
    cxx = os.environ['CXX']
    require(Path(cxx).is_absolute() and sp.check_output([cxx, '-dumpfullversion']).strip() == b'11.2.0',
            'expected private GCC 11.2.0')
    # Construct the command here. Never run a build-directory command string.
    flags = [cxx, *['-DSTRATA_' + key + '=1' for key in ('CUBLASLT_MXFP8', 'HAVE_DFLASH2',
             'HY4_FLASH_GPU_SAMPLER', 'HY4_FLASH_VISION', 'MOE_PROVIDER', 'NATIVE_EXPERTS',
             'OWN_CPU_QUANT', 'OWN_ROWS_X86', 'Q6K_EXPERTS', 'RTX30_CUDA')],
             '-DSTRATA_VERIFY_MAX_T=8', '-DSTRATA_VERSION="0.1.97"', '-I' + str(include), '-I' + str(native),
             '-isystem', str(Path(os.environ['CUDA_HOME']) / 'targets/x86_64-linux/include'),
             '-O3', '-DNDEBUG', '-std=c++20', '-Wall', '-Wextra']
    spec, = [d for d in json.loads((build / 'compile_commands.json').read_bytes()) if Path(d['file']) == unit]
    require(shlex.split(spec['command']) == flags + ['-o', target, '-c', str(unit)], 'different sampler command')

    def run(*args, cwd=tmp):
        sp.run(args, cwd=cwd, check=True, timeout=60)

    local = tmp / 'include'
    header = Path('strata/hy4flash_gguf/sampler.hpp')
    dest = local / header
    dest.parent.mkdir(parents=True)
    shutil.copyfile(include / header, dest)
    for name in ('gsq_sample.inc', 'sampler.cpp'):
        shutil.copyfile(native / name, tmp / name)
    # The lab adds one nonvirtual method, no fields. Rebuild the control with
    # that same declaration in every TU. Reject even one changed object byte.
    apply = ['git', 'apply', '--no-index', '--whitespace=error']
    run(*apply, '--check', patch, cwd=dest.parent)
    run(*apply, patch, cwd=dest.parent)
    require(c.sha(dest) == PATCHED, 'unexpected sampler header')
    flags[flags.index('-I' + str(include))] = '-I' + str(local)
    run(*flags, '-o', 'rebuilt.o', '-c', 'sampler.cpp')
    require(c.sha(tmp / 'rebuilt.o') == OBJECT, 'cannot reproduce control object')
    # Copy both RNG functions verbatim; do not provide a different generator.
    source = unit.read_text()
    rng = tmp / 'gsq_rng.inc'
    rng.write_text(source[source.index('std::uint64_t next_u64'):source.index('}  // namespace')])
    require(c.sha(rng) == 'f91b73670d7bd0fbda409708c22e5b0ada4d65c6e37e769adf3cc63bc4a2391d', 'RNG drift')
    shutil.copyfile(LAB / 'gsq_draw.cpp', tmp / 'gsq_draw.cpp')
    run(*flags, '-o', 'draw.o', '-c', 'gsq_draw.cpp')
    driver = [cxx, '-O3', '-DNDEBUG', '-std=c++20', '-Wall', '-Wextra', '-Werror', '-I', local,
              '-fno-access-control', HERE / 'hy41_draw.cpp']
    for name in ('tuned', 'draw'):
        obj = tmp / (name + '.o')
        symbols = sp.check_output(['nm', '-u', obj], text=True).split()
        require(symbols.count('expf') == 1 and not any(s.startswith('_ZGV') for s in symbols), 'not scalar expf')
        print('DRAW_OBJECT', name, c.sha(obj))
    run(*driver, 'tuned.o', '-o', 'tuned')
    run(*driver, '-DUSE_DRAW', 'rebuilt.o', 'draw.o', '-o', 'draw')
    # The extra probe calls the helper on a copy before the real pick. Never time it.
    run(*driver, '-I', tmp, '-DUSE_DRAW', '-DDRAW_PROBE', 'rebuilt.o', '-o', 'probe')
    run(*apply, '--reverse', patch, cwd=dest.parent)
    require(c.sha(dest) == c.sha(include / header) and c.sha(tmp / 'sampler.cpp') == c.sha(unit) == SOURCE
            and c.sha(build / target) == OBJECT,
            'control changed')


def compare(tmp):
    def capture(arm, phase):
        return sp.run([tmp / arm, phase], check=True, cwd=tmp, capture_output=True, timeout=90)

    cases = capture('tuned', 'cases')
    require(len(cases.stdout) == 689 * 16, 'wrong case count')
    for arm in ('tuned', 'draw', 'probe'):
        obs = cases if arm == 'tuned' else capture(arm, 'cases')
        require(cases.stdout == obs.stdout, 'token or full RNG state changed: ' + arm)
        rows = obs.stderr.decode('ascii').splitlines()
        side = rows.pop(1 if arm == 'probe' else 0).split()
        require(side[0] == 'SIDE' and len(side) == 4, 'missing floating environment observation')
        print('DRAW_SIDE', arm, *map(int, side[1:]))
        if arm == 'probe':
            first, extra = [row.split() for row in rows]
            require(first == ['PROBE', '426', '129'] and extra == ['EXTRA', '66', '67'], 'probe coverage')
        else:
            require(not rows, 'unexpected output')
    print('DRAW_CASES_OK 689: 492 accepted, 196 deferred, 1 separate flag probe')
    samples = []
    reference = None
    for arm in ('tuned', 'draw', 'draw', 'tuned'):
        bench = capture(arm, 'time')
        if reference is None:
            reference = bench.stdout
        require(bench.stdout == reference and len(reference) == 16 * len(MODES) * 64, 'timed token/RNG drift')
        data = [line.split() for line in bench.stderr.decode('ascii').splitlines()]
        require([(mode, int(index)) for mode, index, _ in data] == [(m, i) for m in MODES for i in range(64)]
                and all(int(ns) > 0 for _, _, ns in data), 'invalid timing series')
        samples.append([[int(ns) for m, _, ns in data if m == mode] for mode in MODES])
        print('DRAW_NS', arm, json.dumps(samples[-1], separators=(',', ':')))
    for i, mode in enumerate(MODES):
        a, b = [statistics.median(samples[j][i] + samples[3-j][i]) for j in (0, 1)]
        print('DRAW_NS_MEDIAN', mode, a, b, round(a/b, 4))
    print('DRAW_CPU_OK: sampler.pick only; synthetic logits, no inference or GPU timings')


if __name__ == '__main__':
    c.offline()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tuned_clean', type=lambda s: Path(s).resolve(strict=True))
    with tempfile.TemporaryDirectory() as directory:
        compile_pair(parser.parse_args().tuned_clean, Path(directory))
        compare(Path(directory))
