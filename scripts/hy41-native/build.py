"""Build the two-slot native path from a private tuned build, never from a live installation.

Usage: python3 -B build.py TUNED/clean NEW_OUTPUT. GPU-hidden Linux x86-64, GCC 11.2,
CUDA_HOME=12.9. The resulting tree also supports a full CMake build from scratch.
"""
import concurrent.futures
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
DRAW = HERE.parent / 'hy41-draw'
sys.path.insert(0, str(HERE.parent / 'hy41-strata'))
import bundle
import candidate as c
import host_review as tuned
from candidate import require, sha
from dependencies import inventory

BASE = 'f07f19adcbf4155fa9a96fdc000acf5b2e80f40d354cd43b2a6080718d421a21'
LIBRARIES = 'c14caf237b68c20196bc40583b58ff92ab8b763ab125d4784068552de907946d'
SAMPLER = 'e2148b8d3374c91f4ea89842abd63ce2fece9e0ed91ba55a96e0ecaa29f81e63'
DRAW_OBJECT = '717a6e6c52e2ecfa42ea24ea1fc397d319362789e20b2b0792b48b0af6534f80'
TREE = 'fcdc2460586b8ef4d086dbea5ee0ccb4620ecc5f715a5a6bcadf63c2f3dd610c'
INPUTS = {'hy41-draw/draw.patch': '6f878576a19d189da71e595c765d11bb512ab4b3cc95f5f8b78e87249040d4c3',
          'hy41-draw/gsq_draw.cpp': '280a596b8fdb9ea793a057e62a448a08aa247124c8ae00796edc0d13bccffb61',
          'hy41-native/engine.patch': '2427490336b2f859b0f63383f7eb36ede6dae1d9f7364b20a8c045975d69efd3',
          'hy41-native/gsq_row.inc': '08232294d0bb699dac562d7bc76bd3e2e9acb14ca03b971afa26eaa7369356a8'}
NATIVE = Path('engine/src/hy4flash_gguf')
MAIN = Path('CMakeFiles/strata-hy4.dir/src/hy4flash_gguf/main.cpp.o')
LIBS = ['libstrata_' + name + '.a' for name in ('hy4_flash', 'engine', 'kernels', 'core', 'pf_fp4',
        'qwen4_sm120', 'hy4_flash_cpu', 'kernels_cpu', 'quant', 'hy4_flash_own')]
# Every translation unit in the pinned target depending on sampler.hpp, even
# though the extra method changes neither layout nor the tuned pick() object.
UNITS = ('forward.cu', 'gpu_sampler.cu', 'engine.cpp', 'sampler.cpp', 'conversation_cache.cpp',
         'dfly_loop.cpp', 'serve.cpp', 'gsq_draw.cpp')


def prepare(source, tree):
    c.offline()
    require(all(sha(HERE.parent / f) == d for f, d in INPUTS.items()), 'unexpected engine inputs')
    original = c.manifest(source)
    require(inventory(original) == BASE, 'expected unmodified tuned sources')
    shutil.copytree(source, tree, copy_function=shutil.copyfile)
    for cwd, patch in ((tree / 'engine/include/strata/hy4flash_gguf', DRAW / 'draw.patch'),
                       (tree, HERE / 'engine.patch')):
        sp.run(['git', 'apply', '--no-index', '--whitespace=error', patch], cwd=cwd, check=True)
    native = tree / NATIVE
    shutil.copyfile(DRAW / 'gsq_draw.cpp', native / 'gsq_draw.cpp')
    shutil.copyfile(HERE / 'gsq_row.inc', native / 'gsq_row.inc')
    raw = (native / 'sampler.cpp').read_text()
    rng = native / 'gsq_rng.inc'
    rng.write_text(raw[raw.index('std::uint64_t next_u64'):raw.index('}  // namespace')])
    require(sha(rng) == 'f91b73670d7bd0fbda409708c22e5b0ada4d65c6e37e769adf3cc63bc4a2391d', 'wrong RNG')
    files = c.manifest(tree)
    changed = {n for n in files.keys() | original.keys() if files.get(n) != original.get(n)}
    require(changed == {'engine/cmake/hy4_flash_gguf.cmake', 'engine/include/strata/hy4flash_gguf/sampler.hpp'} |
            {str(NATIVE / k) for k in ('gsq_dual.inc', 'gsq_row.inc', 'gsq_rng.inc', 'gsq_draw.cpp')},
            'unexpected source changes')
    require(inventory(files) == TREE, 'unexpected patched sources')
    print('ENGINE_SOURCE', TREE, flush=True)
    return files


def build(base, out):
    c.offline()
    require(os.getgid() == os.getegid() == 1000 and out.resolve() == out and not out.is_relative_to(base),
            'need separate output')
    cuda = Path(os.environ['CUDA_HOME']).resolve(strict=True)
    cxx = Path(os.environ['CXX'])
    nvcc = cuda / 'bin/nvcc'
    require(cxx.is_absolute() and sp.check_output([cxx, '-dumpfullversion']).strip() == b'11.2.0' and
            sha(nvcc) == 'df9974db233a0b7a6c6d59c0e5d74e011566104098bcb3553495ff1b95bdeaf6' and
            all(sha(cuda / 'lib64' / n) == h for n, h in bundle.CUDA_PINS.items()), 'toolchain differs')
    out.mkdir(mode=0o700)
    tree, dest = out / 'tree', out / 'build'
    dest.mkdir()
    sources = prepare(base / 'tree', tree)
    for name in [*LIBS, MAIN]:
        (dest / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(base / 'build' / name, dest / name)
    require(inventory({str(n): sha(dest / n) for n in [*LIBS, MAIN]}) == LIBRARIES, 'wrong tuned link inputs')
    sdk = cuda / 'targets/x86_64-linux'
    def run(*args):
        sp.run(args, cwd=dest, check=True, timeout=420)

    def link(target):
        run(cxx, '-O3', '-DNDEBUG', '-static-libstdc++', MAIN, '-o', target,
            '-L' + str(sdk / 'lib/stubs'), '-L' + str(sdk / 'lib'), '-Wl,-rpath,$ORIGIN',
            *LIBS[:4], '-ldl', *LIBS[4:], *[cuda / 'lib64' / n for n in
            ('libcudart.so', 'libcublas.so', 'libcublasLt.so', 'libculibos.a')],
            '-lcudadevrt', '-lcudart_static', '-lrt', '-lpthread', '-ldl')
    link('control')
    require(sha(dest / 'control') == tuned.NATIVE, 'link did not reproduce tuned binary')
    print('TUNED_LINK_IDENTICAL', flush=True)
    common = ['-DSTRATA_' + name + '=1' for name in ('CUBLASLT_MXFP8', 'HAVE_DFLASH2', 'HY4_FLASH_GPU_SAMPLER',
              'HY4_FLASH_VISION', 'MOE_PROVIDER', 'NATIVE_EXPERTS', 'OWN_CPU_QUANT', 'OWN_ROWS_X86',
              'Q6K_EXPERTS', 'RTX30_CUDA')]
    common.extend(['-DSTRATA_VERIFY_MAX_T=8', '-DSTRATA_VERSION="0.1.97"', '-I' + str(tree / 'engine/include'),
                   '-I' + str(tree / NATIVE), '-isystem', str(sdk / 'include'), '-O3', '-DNDEBUG', '-std=c++20'])
    def compile_one(name):
        unit = tree / NATIVE / name
        obj = name + '.o'
        if name.endswith('.cu'):
            run(nvcc, '-forward-unknown-to-host-compiler', '-ccbin=' + str(cxx), *common,
                '--generate-code=arch=compute_86,code=[sm_86]', '-x', 'cu', '-c', unit, '-o', obj)
        else:
            run(cxx, *common, '-Wall', '-Wextra', '-o', obj, '-c', unit)
        print('COMPILED', name, flush=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(compile_one, UNITS))
    require(sha(dest / 'sampler.cpp.o') == SAMPLER and sha(dest / 'gsq_draw.cpp.o') == DRAW_OBJECT,
            'sampler objects changed')
    run('ar', 'rcs', LIBS[0], *(u + '.o' for u in UNITS))
    link('strata-hy4')
    exe = dest / 'strata-hy4'
    require(c.manifest(tree) == sources and sha(exe) != tuned.NATIVE and
            'Sampler::pick_draw(' in sp.check_output(['nm', '-Cu', dest / 'serve.cpp.o'], text=True) and
            'Sampler::pick_draw(' in sp.check_output(['nm', '-C', exe], text=True), 'missing active native call')
    abi = bundle.audit_elf(exe)
    dump = cuda / 'bin/cuobjdump'
    images = sp.check_output([dump, '--list-elf', exe], text=True).splitlines()
    require(len(images) == 61 and all('sm_86' in name for name in images) and
            'No PTX file' in sp.check_output([dump, '--list-ptx', exe], text=True, stderr=sp.STDOUT), 'CUDA targets')
    print('NATIVE_ENGINE_BUILT', sha(exe), abi['glibc_floor'], len(images), 'SM86', flush=True)


if __name__ == '__main__':
    root, output = sys.argv[1:]
    build(Path(root).resolve(strict=True), Path(output).absolute())
