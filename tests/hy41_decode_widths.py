"""Offline sensitivity test, not a benchmark, engine build or launcher.

Compile two copies of the pinned mat.cu in temporary storage. Inspect static
SM86 resources; never run CUDA. Emulate T=1 with the existing private sample.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import subprocess as sp
import tempfile

from hy41_strata_rows import HERE, KIT, candidate as c, require, rows
from hy41_strata_dual import placement
from dependencies import inventory
import host_review

PATCH = KIT.parent / 'hy41-decode/widths.patch'
SOURCE = 'c54448017d31930d6557e841f12568fc461aed70aaebc3bcaa4ebeddbcd36bfb'


def traffic(native, header):
    _, sizes = placement(native, header)
    with header.open('rb') as data:
        samples = rows(data)
    at = 0
    widths = Counter()
    while at < len(samples):
        width, = struct.unpack_from('<i', samples, at)
        widths[width] += 1
        at += 4 + 32 * width
    require(at == len(samples) and widths == {1536: 64, 8192: 8, 16384: 24}, 'incorrect width mix')
    # Logical bytes assuming a full matrix read and 16 distinct routed experts
    # per block. Not measured DRAM traffic. No credit for any other operations.
    f16 = sum(n * width for width, n in widths.items()) * 3072 * 2
    expert = (sum(sizes) << 20) * 16 // 512
    target = 812.6
    peak = 384 * 19.5e9 / 8  # nominal bit rate x bus width; not measured
    require(f16 == 3422552064 and expert == 1919582208, 'unexpected byte counts')
    print('LOGICAL_BYTES', f16, expert, 'primary_F16_GB_s_at_target', round(f16 * target / 1e9, 3),
          'primary_F16_only_tok_s_at_nominal_peak', round(peak / f16, 3))
    return samples


def emulate(tmp, path, samples, cxx):
    text = path.read_text()
    start = text.index('template<int Cols>\n__global__ void gsq_half_mv(')
    kernel = text[start:text.index('void mat_apply(', start)]
    require(kernel.count('__global__') == 2 and 'gsq_width_mv(' in kernel, 'unexpected kernel region')
    (tmp / 'short_kernel.inc').write_text(kernel)
    sp.run([cxx, '-std=c++17', '-O2', '-mfma', '-mf16c', '-fno-fast-math', '-ffp-contract=off',
            '-DGSQ_WIDTH_SCREEN', '-I', tmp, HERE / 'hy41_strata_rows.cpp', '-o', 'lanes'],
           cwd=tmp, check=True, timeout=60)
    sp.run([tmp / 'lanes'], input=samples, cwd=tmp, timeout=60, check=True)


def device_object(tmp, src, flags, dump, label):
    obj = tmp / (label + '.o')
    sp.run([*flags, src, '-o', obj], cwd=tmp, check=True, timeout=120)
    def inspect(arg):
        return sp.check_output([dump, arg, obj], text=True, stderr=sp.STDOUT, timeout=20)
    require(re.findall(r'\bsm_\d+\w*', inspect('--list-elf')) == ['sm_86'] and
            'No PTX file' in inspect('--list-ptx'), 'unexpected CUDA target')
    data = inspect('--dump-resource-usage')
    names = re.findall(r'Function [^\n]*?gsq_(half|width)_mvILi(\d+)E[^\n]*\n\s*REG:(\d+) '
                       r'STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)', data)
    expected = {('half', '4'), ('half', '1')} if label == 'control' else {
        ('half', '4'), ('width', '768'), ('width', '4096'), ('width', '8192')}
    require(len(names) == len(expected) and {(t, n) for t, n, *_ in names} == expected, 'missing kernels')
    for kind, n, reg, stack, shared, local in sorted(names):
        require(0 < int(reg) <= 255 and int(stack) == int(shared) == int(local) == 0, 'unexpected resources')
        print('SM86_STATIC', label, kind, n, 'registers', reg, 'stack/shared/local', stack, shared, local)


def run(tree, build, header):
    c.offline()
    native = tree / 'engine/src/hy4flash_gguf'
    src = native / 'mat.cu'
    require(c.sha(src) == SOURCE and c.sha(build / 'strata-hy4') == host_review.NATIVE and
            inventory(c.manifest(tree)) == 'f07f19adcbf4155fa9a96fdc000acf5b2e80f40d354cd43b2a6080718d421a21',
            'not the reviewed tuned build')
    require(c.sha(PATCH) == '434c29e9b4f7e79d684c2c56b8d64496e3c4dd4f7a0408f8aba0bb41ddd458ba',
            'unreviewed width experiment')
    nvcc = Path(os.environ['CUDA_HOME']) / 'bin/nvcc'
    dump = nvcc.with_name('cuobjdump')
    cxx = os.environ['CXX']
    require(nvcc.is_absolute() and c.sha(nvcc) == 'df9974db233a0b7a6c6d59c0e5d74e011566104098bcb3553495ff1b95bdeaf6'
            and c.sha(dump) == '5a26d5abd391fb60e1d95f8d3d15d3467bd9515c496e187f1b1cbec225f67d9c'
            and Path(cxx).is_absolute() and sp.check_output([cxx, '-dumpfullversion']).strip() == b'11.2.0',
            'unexpected offline toolchain')
    # Compare the arguments, never execute a command supplied by the build directory.
    flags = [str(nvcc), '-forward-unknown-to-host-compiler', '-ccbin=' + cxx,
             *['-DSTRATA_' + name + '=1' for name in ('CUBLASLT_MXFP8', 'HAVE_DFLASH2', 'HY4_FLASH_GPU_SAMPLER',
                                                      'HY4_FLASH_VISION', 'MOE_PROVIDER', 'NATIVE_EXPERTS',
                                                      'OWN_CPU_QUANT', 'OWN_ROWS_X86', 'Q6K_EXPERTS', 'RTX30_CUDA')],
             '-DSTRATA_VERIFY_MAX_T=8', '-DSTRATA_VERSION="0.1.97"', '-I' + str(tree / 'engine/include'),
             '-I' + str(native), '-isystem', str(nvcc.parents[1] / 'targets/x86_64-linux/include'),
             '-O3', '-DNDEBUG', '-std=c++20', '--generate-code=arch=compute_86,code=[sm_86]', '-x', 'cu', '-c']
    spec, = [v for v in json.loads((build / 'compile_commands.json').read_bytes()) if Path(v['file']) == src]
    require(shlex.split(spec['command']) == flags + [str(src), '-o',
            'CMakeFiles/strata_hy4_flash.dir/src/hy4flash_gguf/mat.cu.o'], 'compiler flags differ')
    samples = traffic(native, header)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dest = root / 'mat.cu'
        shutil.copyfile(src, dest)
        device_object(root, dest, flags, dump, 'control')
        for args in (['--check'], [], ['--reverse', '--check']):
            sp.run(['git', 'apply', '--no-index', '--whitespace=error', *args, PATCH], cwd=root, check=True, timeout=10)
        require(c.sha(dest) == '957cf7a60b129b290ef426f1031707831dc22473891717286887b3287334b4bc',
                'unexpected patched mat.cu')
        print('WIDTH_OVERLAY', c.sha(PATCH), c.sha(dest))
        emulate(root, dest, samples, cxx)
        device_object(root, dest, flags, dump, 'width')
        sp.run(['git', 'apply', '--no-index', '--reverse', PATCH], cwd=root, check=True, timeout=10)
        require(c.sha(dest) == c.sha(src) == SOURCE and c.sha(build / 'strata-hy4') == host_review.NATIVE,
                'source or binary changed')
    print('WIDTH_SCREEN_OK: unlinked temporary objects only, no GPU execution or measured speedup')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('tree', 'build', 'header'):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
