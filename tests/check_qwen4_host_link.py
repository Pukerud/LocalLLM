"""Build-only audit, separate from the CPU tests. Python 3.11+ on Linux.

python3 -ISB tests/check_qwen4_host_link.py {suffix,admission} SOURCE STOCK_BUILD NEW_SCRATCH
Use the trusted .74 Ninja build and its original GCC/CUDA kit. Never launch,
install or change the mode of the real-CUDART outputs (0600 from creation).
"""
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts/qwen4'))
import package_cuda74_pair as base
import slot_stages
import suffix_reset

SPEC = 'libstrata_spec.a'
FIRST = 'suffix_drafter.cpp.o'
MEMBERS = [FIRST, 'controller.cpp.o', 'draft_policy.cpp.o', 'draft_source.cpp.o']
SPEC_OBJECT = 'CMakeFiles/strata_spec.dir/src/spec/'+FIRST
KIT = {
    'stubs/libcuda.so': 'ff4e21d441a9c2b734ec8e988ded2224108f50b727ad002e8e55775e9c0245ef',
    'libculibos.a': '5d40c715335829f8c3564255169433efad83802ce456d67821308cbc92bd2122',
    'libcudadevrt.a': '2cc071df1f6c4d532cb1703fe970ffc21f6d2ff5b648e797d86ac74b40f49d7d',
    'libcudart_static.a': 'c5d91439cd095c7c158763ca0ee4968ede70608a1536634f6b2abbf1826f5356',
    **{name.removesuffix('.12'): sha for name, sha in base.LINK_LIBS.items()},
}


def run(*cmd, cwd):
    return subprocess.check_output(cmd, cwd=cwd, stdin=subprocess.DEVNULL, timeout=410)


def commands(source, build, admission):
    """Compare complete argument vectors. Never execute a shell string from the build."""
    compiler = os.environ['CXX']
    cuda = Path(os.environ['CUDACXX']).parents[1]
    assert cuda.is_absolute() and Path(compiler).is_absolute() and compiler == os.environ['CUDAHOSTCXX']
    assert run(compiler, '-dumpfullversion', cwd=build).strip() == b'11.2.0'
    lib = cuda/'lib64'
    real = lib.resolve(strict=True)
    for name, sha in KIT.items():
        assert base.digest(lib/name) == sha, name
    unit = 'engine/src/program/generate.cpp' if admission else suffix_reset.CPP
    obj = base.PROGRAM if admission else SPEC_OBJECT
    defines = ['CUBLASLT_MXFP8=1', 'KV_FP8=1', 'Q4_OPT=1', 'Q6K_EXPERTS=1', 'VERIFY_MAX_T=8',
               'VERSION="0.1.74"', 'WITH_LOOP=1']
    includes = ['-I'+str(build/'strata_geometry'), '-I'+str(source/'engine/include')]
    opts = ['-O3', '-DNDEBUG', '-std=c++20']
    if admission:
        defines += ['HAVE_DFLASH2=1', 'HAVE_QWEN35=1', 'NATIVE_EXPERTS=1', 'OWN_CPU_QUANT=1', 'PREFILL_FUSED=1']
        includes += ['-isystem', str(real.parent/'include')]
        opts += ['-Wall', '-Wextra']
    flags = [compiler, *('-DSTRATA_'+x for x in sorted(defines)), *includes, *opts]
    cc, = [v for v in json.loads((build/'compile_commands.json').read_bytes()) if v['file'] == str(source/unit)]
    assert cc['directory'] == str(build) and cc['output'] == obj
    assert shlex.split(cc['command']) == flags + ['-o', obj, '-c', str(source/unit)]
    link = [compiler, '-O3', '-DNDEBUG', base.PROGRAM, '-o', 'strata', '-L'+str(real/'stubs'), '-L'+str(real),
            '-Wl,-rpath,'+str(lib), 'libstrata_engine.a', 'libstrata_prefill.a', SPEC, str(lib/'libcudart.so'),
            'libstrata_qwen35.a', 'libstrata_prefill.a', 'libstrata_engine.a', 'libstrata_pf_own.a',
            str(real/'stubs/libcuda.so'), 'libstrata_kernels.a', 'libstrata_core.a', '-ldl', str(lib/'libcublas.so'),
            str(lib/'libculibos.a'), str(lib/'libcublasLt.so'), 'libstrata_pf_fp4.a', str(lib/'libcudart.so'),
            'libstrata_kernels_cpu.a', 'libstrata_quant.a', '-lcudadevrt', '-lcudart_static', '-lrt', '-lpthread', '-ldl']
    line = run('ninja', '-t', 'commands', 'strata', cwd=build).decode().splitlines()[-1]
    assert line.startswith(': && ') and line.endswith(' && :') and shlex.split(line[5:-5]) == link
    return flags, link, obj


def archive(build, obj):
    """Rebuild in original order from the authenticated archive, changing just member zero."""
    out = obj.parent
    old = build/SPEC
    new = out/SPEC
    assert run('ar', 't', old, cwd=out).decode().splitlines() == MEMBERS
    for name in MEMBERS[1:]:
        with (out/name).open('xb') as f:
            f.write(run('ar', 'p', old, name, cwd=out))
    run('ar', 'qcD', new, *MEMBERS, cwd=out)
    run('ranlib', '-D', new, cwd=out)
    assert run('ar', 't', new, cwd=out).decode().splitlines() == MEMBERS
    for name in MEMBERS:
        assert run('ar', 'p', new, name, cwd=out) == (out/name).read_bytes()
    return new


def check(mode, source, build, out):
    if (not __debug__ or not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode or
            sys.version_info < (3, 11) or sys.platform != 'linux' or os.getuid() != 1000 or os.geteuid() != 1000 or
            os.getenv('CUDA_VISIBLE_DEVICES') != '' or os.getenv('NVIDIA_VISIBLE_DEVICES') != 'void' or
            mode not in ('suffix', 'admission') or not out.is_absolute() or out.parent.resolve(strict=True) != out.parent or
            out.parent.stat().st_uid != 1000 or out.parent.stat().st_mode & 0o077 or
            any(out.is_relative_to(p) for p in (source, build, ROOT))):
        raise ValueError('Use python3 -ISB, UID1000, hidden GPUs and private scratch outside the inputs')
    os.umask(0o077)
    out.mkdir(mode=0o700)
    os.environ['TMPDIR'] = str(out)
    git = ['git', '--no-replace-objects']
    assert run(*git, 'rev-parse', 'HEAD', 'HEAD:engine', cwd=source).decode().splitlines() == [base.SOURCE, base.TREE]
    run(*git, 'diff', '--quiet', 'HEAD', '--', 'engine', cwd=source)
    config = (build/'CMakeCache.txt').read_text().splitlines()
    for entry in ('STRATA_ENABLE_CUDA:BOOL=ON', 'STRATA_ENABLE_HIP:BOOL=OFF', 'STRATA_ENABLE_SYCL:BOOL=OFF',
                  'CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=86-real', 'STRATA_GEOMETRY:STRING=q4_lite'):
        assert [s for s in config if s.startswith(entry.split(':')[0]+':')] == [entry]
    pins = dict(base.BASE, **{
        SPEC_OBJECT: 'c7dd113d149c563f4dd57c8011d54b43d0b38ebc3c15e33edb7f45c0af32159c',
        'strata_geometry/strata/core/geometry_selected.hpp': 'c0deb98422f4c16afb28d4c9046a118125f975d5d8ec23e12dcf38cd48c6bfb3',
        'strata': base.digest(build/'strata'),  # build-local RUNPATH; require exact disabled reproduction
    })
    base.verify(build, pins)
    admission = mode == 'admission'
    flags, link, target = commands(source, build, admission)
    generated = out/'variant'
    (slot_stages if admission else suffix_reset).emit(source, generated)
    cpp = generated/Path(target).stem
    switch = 'LOCAL_Q4_SLOT_STAGES' if admission else suffix_reset.FLAG
    imports = run('nm', '-Du', build/'strata', cwd=build)
    for enabled in (False, True):
        tag = 'enabled' if enabled else 'disabled'
        work = out/tag
        work.mkdir(mode=0o700)
        obj = work/Path(target).name
        extra = ['-D'+switch+'=1'] if enabled else []
        run(*flags, *extra, '-o', obj, '-c', cpp, cwd=build)
        assert (base.digest(obj) == pins[target]) == (not enabled)
        key = target if admission else SPEC
        replacement = obj if admission else archive(build, obj)
        assert (base.digest(replacement) == pins[key]) == (not enabled)
        exe = work/(tag+'.strata')
        args = link.copy()
        args[args.index(key)] = str(replacement)
        args[args.index('strata')] = str(exe)
        mask = os.umask(0o177)
        try:
            run(*args, cwd=build)
        finally:
            os.umask(mask)
        st = exe.lstat()
        assert st.st_mode == (stat.S_IFREG | 0o600) and st.st_nlink == 1 and st.st_uid == 1000
        assert (base.digest(exe) == pins['strata']) == (not enabled)
        assert run('nm', '-Du', exe, cwd=build) == imports
        print(mode, tag, 'object', base.digest(obj), 'link input', base.digest(replacement),
              'link only', base.digest(exe), 'bytes', st.st_size, flush=True)
    base.verify(build, pins)
    run(*git, 'diff', '--quiet', 'HEAD', '--', 'engine', cwd=source)
    print('PASS disabled identity and matching imports; neither engine executed')


if __name__ == '__main__':
    mode, src, build, dest = sys.argv[1:]
    check(mode, Path(src).resolve(strict=True), Path(build).resolve(strict=True), Path(dest))
