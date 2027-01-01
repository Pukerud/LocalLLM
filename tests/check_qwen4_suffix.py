"""Differential CPU test for .74 suffix reset; no engine launch or model.

python3 -ISB tests/check_qwen4_suffix.py SOURCE CUDA_BUILD NEW_SCRATCH
Use UID 1000, hidden GPUs and a pinned, GPU-free host compiler (CXX).
"""
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'scripts/qwen4'))
import suffix_reset as patch


def run(*args, cwd, env=None):
    return subprocess.check_output(args, stdin=subprocess.DEVNULL, cwd=cwd, env=env, timeout=180)


def report(text, switch):
    assert re.fullmatch(rf'parity Q4={switch} proposals=\d+ nonempty=\d+ wrapped=8 mixed=24', text.splitlines()[0])
    assert text.endswith('PASS CPU suffix only; no model or CUDA execution\n')
    rows = defaultdict(list)
    for line in text.splitlines():
        if not line.startswith('sample '):
            print(line)
            continue
        _, prev, new, group, arm, reset, append, total = line.split()
        r, a, t = map(float, (reset, append, total))
        assert 0 <= r <= t and 0 < a <= t and abs(r+a-t) < 0.000002
        rows[int(prev), int(new)].append((int(group), int(arm), r, a, t))
    if switch == '0':
        assert not rows
        return
    assert list(rows) == [(3508,3508), (3515,3515), (3508,28588), (28588,3508), (28588,28588),
                          (32768,3508), (32769,3508), (131072,3508), (1048576,3508),
                          (3700,28588), (28780,3515), (3516,3515), (3509,3508), (28589,3508)]
    print('(previous,next); medians in ms, ABBA x6: reference vs opt-in (reset, append, combined)')
    for n, series in rows.items():
        assert [r[:2] for r in series] == [(g,arm) for g in range(6) for arm in (0,1,1,0)]
        values = [[median(r[i] for r in series if r[1] == arm) for i in (2,3,4)] for arm in (0,1)]
        print(n, *[' '.join(f'{v:.6f}' for v in row) for row in values])


def check(source, build, out):
    if not __debug__ or not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode:
        raise RuntimeError('Use python3 -ISB, never -O')
    os.umask(0o077)
    if (not out.is_absolute() or out.parent.resolve(strict=True) != out.parent or
            out.parent.stat().st_uid != 1000 or out.parent.stat().st_mode & 0o077 or
            any(out.is_relative_to(p.resolve()) for p in (source,build,HERE.parent)) or
            os.getuid() != 1000 or os.geteuid() != 1000 or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or
            os.environ.get('NVIDIA_VISIBLE_DEVICES') != 'void'):
        raise ValueError('Need private GPU-hidden scratch outside source and build')
    out.mkdir(mode=0o700)
    version = run('git','--no-replace-objects','rev-parse','HEAD','HEAD:engine',cwd=source)
    assert version.decode().splitlines() == ['119f81f2eff98c9a4516fe563c90cb51ff9fd9f3',
                                            '5111bcf367ab813a6709fdefd19268972a51bf3e']
    run('git','--no-replace-objects','diff','--quiet','HEAD','--','engine',cwd=source)
    config = (build/'CMakeCache.txt').read_text().splitlines()
    for entry in ('STRATA_ENABLE_CUDA:BOOL=ON', 'STRATA_ENABLE_HIP:BOOL=OFF', 'STRATA_ENABLE_SYCL:BOOL=OFF',
                  'CMAKE_CUDA_ARCHITECTURES:UNINITIALIZED=86-real', 'STRATA_GEOMETRY:STRING=q4_lite'):
        assert [s for s in config if s.startswith(entry.split(':')[0]+':')] == [entry]
    ref = build/'CMakeFiles/strata_spec.dir/src/spec/suffix_drafter.cpp.o'
    assert hashlib.sha256(ref.read_bytes()).hexdigest() == 'c7dd113d149c563f4dd57c8011d54b43d0b38ebc3c15e33edb7f45c0af32159c'
    variant = out/'variant'
    patch.emit(source, variant)
    try:
        patch.emit(source, variant)
    except FileExistsError:
        pass
    else:
        raise AssertionError('Reused existing scratch')
    cpp = variant/'suffix_drafter.cpp'
    original = source/patch.CPP
    cxx = Path(os.environ['CXX'])
    assert cxx.is_absolute() and run(cxx,'-dumpfullversion',cwd=out).strip() == b'11.2.0'
    common = ['-O3','-std=c++20','-I'+str(source/'engine/include')]
    flags = ['-DNDEBUG','-DSTRATA_Q4_OPT=1']
    enable = '-D'+patch.FLAG+'=1'
    excluded = ['STRATA_USE_HIP','__HIPCC__','STRATA_HIP_GFX906','STRATA_USE_SYCL','STRATA_GPU_METAL']
    baseline = run(cxx,*common,*flags,'-E','-P',original,cwd=out)
    for opts in ([], ['-D'+patch.FLAG+'=0'], [enable,'-USTRATA_Q4_OPT'],
                 [enable,'-USTRATA_Q4_OPT','-DSTRATA_Q4_OPT=0'], *[[enable,'-D'+x] for x in excluded]):
        assert run(cxx,*common,*flags,*opts,'-E','-P',cpp,cwd=out) == baseline
    for name, opts in [('disabled',[]), ('enabled',[enable])]:
        obj = out/(name+'.o')
        run(cxx,*common,*flags,*opts,'-c',cpp,'-o',obj,cwd=out)
        assert (obj.read_bytes() == ref.read_bytes()) == (not opts)
        print(name, hashlib.sha256(obj.read_bytes()).hexdigest(), flush=True)

    # Grant read access only in the isolated fixture. Require that its
    # enabled object is bit-identical to the normal opt-in compilation.
    header = (source/patch.HEADER).read_text()
    assert header.count('private:') == 1
    header = header.replace('private:', 'private:\n    friend struct SuffixInspector;')
    include = out/'inspect'
    (include/'strata/spec').mkdir(parents=True)
    for path, data in [(include/'strata/spec/suffix_drafter.hpp', header),
                       (include/'reference.hpp', header.replace('SuffixDrafter','ReferenceDrafter'))]:
        with path.open('x') as f:
            f.write(data)
    test = [cxx,'-I'+str(include),*common,*flags]
    run(*test,enable,'-c',cpp,'-o','inspect.o',cwd=out)
    assert (out/'inspect.o').read_bytes() == (out/'enabled.o').read_bytes()
    run(*test,'-DSuffixDrafter=ReferenceDrafter','-c',original,'-o','reference.o',cwd=out)
    exe = out/'proof'
    run(*test,'-UNDEBUG','-Wall','-Wextra','-Werror',HERE/'qwen4_suffix.cpp',
        source/'engine/src/spec/draft_policy.cpp','inspect.o','reference.o','-o',exe,cwd=out)
    dyn = run('readelf','-d',exe,cwd=out).decode()
    libs = re.findall(r'\(NEEDED\).*?\[(.*?)\]',dyn)
    assert libs and set(libs) <= {'libc.so.6','libstdc++.so.6','libm.so.6','libgcc_s.so.1','libpthread.so.0'}
    assert not re.search('RPATH|RUNPATH|AUDIT|FILTER|TEXTREL',dyn)
    assert not re.search(rb'cuda|\bcu[A-Z]|strata|dlopen',run('nm','-Du',exe,cwd=out),re.I)
    print('host dependencies:', sorted(libs), flush=True)
    for switch in ('0','1'):
        env = {'PATH':'/usr/bin:/bin','CUDA_VISIBLE_DEVICES':'','NVIDIA_VISIBLE_DEVICES':'void','STRATA_Q4_OPT':switch}
        data = run(exe,cwd=out,env=env)
        with (out/('q4-'+switch+'.log')).open('xb') as f:
            f.write(data)
        report(data.decode(), switch)
    off, on = [(out/('q4-'+s+'.log')).read_text().splitlines()[:2] for s in ('0', '1')]
    assert off[0].replace('Q4=0', 'Q4=1') == on[0] and off[1] == on[1]
    run('git','--no-replace-objects','diff','--quiet','HEAD','--','engine',cwd=source)


if __name__ == '__main__':
    src, build_dir, dest = map(Path, sys.argv[1:])
    check(src.resolve(strict=True),build_dir.resolve(strict=True),dest)
