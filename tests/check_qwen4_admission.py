"""CPU-only .74 admission regression. Linux, UID 1000, private GPU-hidden scratch.

Use a pinned engine source, configured q4_lite build and an empty new path.
CXX and CUDAHOSTCXX point at the same GNU toolchain, CUDACXX at nvcc (only
its include directory is used). No model, CUDA library or engine executable.
"""
import hashlib
import os
from pathlib import Path
import re
import resource
import socket
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'scripts/qwen4'))
import slot_stages as patch


def section(text, a, b):
    if text.count(a) != 1:
        raise ValueError('Ambiguous .74 input: '+a)
    start = text.index(a)
    return text[start:text.index(b, start)]


def check(source, build, out):
    if (not __debug__ or not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode or
            sys.platform != 'linux' or resource.getrlimit(resource.RLIMIT_CORE)[0] or
            socket.if_nameindex() != [(1, 'lo')] or any(k.startswith('STRATA_') for k in os.environ)):
        raise RuntimeError('Use python -ISB in a private offline namespace without cores or overrides')
    os.umask(0o077)
    if (os.getuid() != 1000 or os.geteuid() != 1000 or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or
            os.environ.get('NVIDIA_VISIBLE_DEVICES') != 'void' or not out.is_absolute() or
            out.parent.resolve(strict=True) != out.parent or out.parent.stat().st_uid != 1000 or
            out.parent.stat().st_mode & 0o077 or any(out.is_relative_to(p.resolve()) for p in (source, build, HERE.parent))):
        raise ValueError('Use new private GPU-hidden scratch outside the original source and build')
    out.mkdir(mode=0o700)
    engine = source/'engine'
    git = ['git', '-C', str(source)]
    assert subprocess.check_output(git+['rev-parse', 'HEAD:engine'], text=True).strip() == '5111bcf367ab813a6709fdefd19268972a51bf3e'
    subprocess.run(git+['diff', '--quiet', 'HEAD', '--', 'engine'], check=True)
    selected = build/'strata_geometry/strata/core/geometry_selected.hpp'
    assert hashlib.sha256(selected.read_bytes()).hexdigest() == 'c0deb98422f4c16afb28d4c9046a118125f975d5d8ec23e12dcf38cd48c6bfb3'
    patch.emit(source, out/'variant')
    try:
        patch.emit(source, out/'variant')
    except FileExistsError:
        pass
    else:
        raise AssertionError('Reused scratch')
    text = (engine/'src/program/generate.cpp').read_text()
    variant = (out/'variant/generate.cpp').read_text()
    # Exercise exactly the original StageThreads, the original serial loop,
    # and the branch that will be compiled into the admission site.
    start = '        auto copy_to_slot = [&]('
    end = '            if (batch_df2) {'
    original = section(text, start, end)
    assert original == section(variant, start, end)
    serial = '            for (size_t k = 0; k < bslot_ss.size(); ++k) {'
    loop = original[original.index(serial):]
    # Full hand-back or prefix checkpoint: only the stock host-image loop,
    # never the earlier direct-copy/ckpt_kv_direct branches.
    reverse = '        auto copy_from_slot = [&]('
    back = section(text, reverse, end)
    assert back == section(variant, reverse, end) and back.count(serial) == 2
    # Test the stock direct path separately, including its own switches and
    # both directions. Stop at the unsupported drafter branches; the fixture
    # has neither a drafter nor a real conversation manager.
    env_fn = section(text, 'bool slot_copy_batchsync_env() {', '// perf-review D-4:')
    forward = section(text, '        static const bool slot_copy_direct = [] {', end)
    assert forward.endswith(original) and forward == section(variant, forward.splitlines()[0], end)
    direct = forward + '            return true;\n        };\n' + back + '            return true;\n        };\n'
    back = back[back.rindex(serial):]
    assert 'conversation_kv_copy(' not in back and 'conversation_kv_restore(' in back
    threads = section(text, 'class StageThreads {', '// --control-vector-scaled: llama.cpp')
    # Include the actual continue decision and failure handling, stopping
    # immediately before the first publication step. Keep the native tail intact.
    begin = '                bool cont = !cancelled && produced_n == 1'
    publish = '                    ver.set_slot_sampling(admit_slot, req_sp);'
    admit = section(variant, begin, publish)
    assert admit.count(patch.ADMISSION) == 1 and patch.ANCHOR in admit
    assert variant[variant.index(publish):] == text[text.index(publish):]
    assert admit.endswith('                if (cont) {\n')
    for name, body in [('threads.inc', threads), ('serial.inc', loop), ('reverse.inc', back), ('admit.inc', admit),
                       ('direct.inc', direct), ('copy_flags.inc', env_fn), ('stock_admit.inc', section(text, begin, publish))]:
        with (out/name).open('x') as f:
            f.write(body)
    cxx = Path(os.environ['CXX'])
    include = Path(os.environ['CUDACXX']).parent.parent/'targets/x86_64-linux/include'
    assert cxx.is_absolute() and str(cxx) == os.environ['CUDAHOSTCXX'] and include.is_dir()
    assert hashlib.sha256(cxx.read_bytes()).hexdigest() == 'b5e3d8e5fe2eb4552b39c1f2e5266b1ec0d71697e4eba4f639fd0a177ce8865a'
    assert hashlib.sha256((include/'cuda_runtime.h').read_bytes()).hexdigest() == '1aaa84ed2ac4086acdf908390e4f742d28ecfb1bca94766944b9691fb2d47a13'
    env = {'PATH':'/usr/bin:/bin', 'CUDA_VISIBLE_DEVICES':'', 'NVIDIA_VISIBLE_DEVICES':'void', 'TMPDIR':str(out)}
    # Test guard expansion independently: CUDART headers must not be parsed as HIP/SYCL.
    flags = ['-DSTRATA_Q4_OPT=1', '-DCUDART_VERSION=12090', '-DLOCAL_Q4_SLOT_STAGES=1']
    exclusions = ['STRATA_USE_HIP', '__HIPCC__', 'STRATA_HIP_GFX906', 'STRATA_GPU_METAL', 'STRATA_USE_SYCL']
    for options in [flags, *[flags[:i]+flags[i+1:] for i in range(3)], *[flags+['-D'+x] for x in exclusions],
                    flags[1:]+['-DSTRATA_Q4_OPT=0'], flags[:2]+['-DLOCAL_Q4_SLOT_STAGES=0']]:
        output = subprocess.check_output([cxx, '-x', 'c++', '-E', '-P', *options, '-'], text=True,
                                         input=patch.GUARD+'candidate\n#endif\n', cwd=out)
        assert output.strip() == ('candidate' if options == flags else '')
    exe = out/'mock'
    args = [cxx, '-std=c++20', '-pthread', '-O2', '-Wall', '-Wextra', '-Werror', '-UNDEBUG', '-ffunction-sections', '-fdata-sections',
            '-Wl,--gc-sections', '-DSTRATA_Q4_OPT=1', '-DSTRATA_KV_FP8=1', '-DSTRATA_WITH_LOOP=1',
            '-DLOCAL_Q4_SLOT_STAGES=1',
            '-I'+str(out), '-I'+str(out/'variant'), '-I'+str(build/'strata_geometry'), '-I'+str(engine/'include'),
            '-isystem', str(include), HERE/'qwen4_admission.cpp', engine/'src/core/conversation_state.cpp',
            engine/'src/core/conversation_snapshot.cpp', '-o', exe]
    subprocess.run(args, cwd=out, check=True, timeout=125)
    libs = re.findall(r'\(NEEDED\).*?\[(.*?)\]', subprocess.check_output(['readelf', '-d', exe], text=True))
    assert libs and set(libs) <= {'libc.so.6', 'libstdc++.so.6', 'libm.so.6', 'libgcc_s.so.1', 'libpthread.so.0'}
    undefined = subprocess.check_output(['nm', '-Du', exe], text=True)
    assert not re.search(r'cuda|\bcu[A-Z]|strata|dlopen', undefined, re.I)
    print('host-only dependencies:', sorted(libs), flush=True)
    for switch in ('0', '1'):
        subprocess.run([exe], env=dict(env, STRATA_Q4_OPT=switch), cwd=out, check=True, timeout=120)
    # The Linux multi-slot defaults are established in check_qwen4_startup.
    # Supply them explicitly here, then vary one control per fresh process.
    baseline = dict(env, STRATA_Q4_OPT='1', STRATA_SLOT_COPY_DIRECT='1', STRATA_SLOT_COPY_BATCHSYNC='1')
    for label, overrides in [('queued', {}), ('blocking', {'STRATA_SLOT_COPY_BATCHSYNC':'0'}),
                             ('prefix', {'STRATA_SLOT_CKPT_KV_DIRECT':'1'}),
                             ('resident', {'STRATA_KV_COPY_RESIDENT':'1'})]:
        subprocess.run([exe, label], env=baseline | overrides, cwd=out, check=True, timeout=120)


if __name__ == '__main__':
    source, build, out = map(Path, sys.argv[1:])
    check(source, build, out)
