"""Replay .74 Linux startup decisions and record SM86 dispatch on the CPU.

python3 -ISB tests/check_qwen4_startup.py SOURCE STOCK_BUILD MATRIX NEW_SCRATCH
Use the original private .74 build and paired matrix. No engine, model, driver
or runtime. Only two defaults objects and three host-stub units are linked.
The launch recorder validates selection, not GPU execution or performance.
"""
import json
import os
from pathlib import Path
import re
import resource
import shlex
import socket
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts/qwen4'), str(ROOT)]
import package_cuda74_pair as base

ENGINE = 'libstrata_engine.a'
KERNELS = 'libstrata_kernels.a'
DEFAULTS = {
    'arch_defaults.cpp.o': 'b8ac13bda3710b8930c2d56c95298ee5e41a8eff9d45b330e47fa85f84018aab',
    'nv_defaults.cpp.o': 'e2735dfe57abe0a17af5b5782fd96c12a6fe57744a76f170454034cc0a4e7d3f',
}
STUBS = {
    'sampler.cu.o': '4bb14d1791f7b3522fb63d5758eb714538f7fc01c99fb072b60cbc1a17e14b91',
    'iq_kernels.cu.o': 'c118470d1647356eebe14b3a5a71142f16ce04e84c1a55b42ab83f53ccb5eac7',
    'verify_kernels.cu.o': '0026af9d54678189efe6ca2a4cdcb08ab222a69b0dcb176dc8d84d213712a804',
}
# Entire argument vectors, including order, architecture and build paths.
VECTORS = {
    'arch_defaults.cpp.o': 'ebff06d7c19bc40f096a88c49f5bfc3235f0a077a525d576965f529aed873222',
    'nv_defaults.cpp.o': '94f12442de2e2e0be41c1f0c21725561f65b2188aa36e9f46e57e1a0dcae6c4f',
    'sampler.cu.o': 'a28841fc8d380e07e6f09999ddebb61a3d332b2de17043fcc57a7404c6adf974',
    'iq_kernels.cu.o': '0f30552fc458566ffe65f93bbf760acec02eb358f33ce79d520f50d85cfa02da',
    'verify_kernels.cu.o': '5f9f9b9eb7654a3153ec07f9171450fc78aa46bec516f2be040d4038d8e04e1a',
    'generate.cpp.o': 'f1af989d93b2d4ba5432a89174b580d6b61e9e80b9e7e7c2d8144cf298c16b20',
}
BUILD = {
    'compile_commands.json': '2cc0f40c35dbf1f04ef6894c2696d633d7397aed01a58853cedc46a5c5c7369b',
    'CMakeCache.txt': '4df9643709707265eac055881072e205dc514cd15c732a82dd0e221f43c9edb6',
    'build.ninja': '650b256dd751ed077a87890a118becd8508a5fdba23d1a2d536349fbba7b483e',
    'strata_geometry/strata/core/geometry_selected.hpp': 'c0deb98422f4c16afb28d4c9046a118125f975d5d8ec23e12dcf38cd48c6bfb3',
    **{k: base.BASE[k] for k in (base.PROGRAM, ENGINE, KERNELS)},
}
GENERATE = 'engine/src/program/generate.cpp'
PARALLEL = dict(CKPT_POOL='1', CKPT_POOL_READY='4', SLOT_CKPT_MOVE='1', SLOT_COPY_DIRECT='1',
                SLOT_COPY_BATCHSYNC='1', BATCH_GDN_GROUPS='1', BATCH_ATTN_ROWS='1',
                BATCH_SELF_COMMIT='1', QSA_SLOTS='1')
GDN = dict(GDN_TC='1', GDN_CONVL2='2')
SM86 = dict(ADAPT_LAG='2', CPU_IQ_ALL_EXACT1='1', SIDE_MIXER='2', ATTN_DAILY='1', GR_UP75='1',
            GU_SWIGLU='1', QSA_ROWS='1', B6_MMVQ_ROWS='1', DEQUANT_SIDE='1', LFUSE='1',
            PLE_COMPACT='1', PLE_COPY_STREAM='1', PF_FUSED_KQ='1', HC_UPMIX='1', Q80_ROWS1='1',
            EXP_MODE='8', PREFILL_CPU_SHARE_NT='32')


def recipe():
    pins = {'qwen4_cuda74.py': '0166ddd2a87dda7daf1aef3d9398e8b2f35f59ab174c03bb1d4279122c4f59b2',
            'qwen4_heretic_profile.py': '3a9398250e99865d0edcbed2db09b42dfcd60db42935a3982e1270a7e100832b'}
    for name, digest in pins.items():
        assert base.digest(ROOT/'localllm/qwen4'/name) == digest
    from localllm.qwen4 import qwen4_heretic_profile as p
    cfg = p.configuration(p.C74.OVERLAP)
    assert cfg['parallel'] == 4 and cfg['gpu'] == [0, 1, 3, 2] and cfg['layer_split'] == '8,20,32'
    assert cfg['args'][cfg['args'].index('--batch-groups')+1] == '2' and cfg['drafting'] == 'off'
    assert cfg['sampling'] == dict(temperature=1.0, top_p=0.95, top_k=20)
    env = cfg['env'].copy()
    assert env.pop('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID' and all(k.startswith('STRATA_') for k in env)
    assert len(env) == 18 and cfg['env'] == p.configuration(p.C74.OVERLAP, trial=True)['env']
    return {k[7:]: v for k, v in env.items()}


def verify(source, build, matrix):
    git = ('git', '--no-replace-objects')
    assert base.run(*git, 'rev-parse', 'HEAD', 'HEAD:engine', cwd=source).decode().splitlines() == [base.SOURCE, base.TREE]
    assert not base.run(*git, 'status', '--porcelain', '-uall', '--', 'engine', cwd=source)
    base.verify(source, {GENERATE: '107d59c6d8d62d9e885df467e39c12a3c44c9fd37ad8a11d93d80a13bd7620ec',
                         'engine/src/core/nv_defaults.cpp': 'df7cfab72a3f4c93015cdb9ef1c9d4fe287e23377abd5fc3cd2c31084aa39bbc',
                         'engine/src/core/arch_defaults.cpp': 'd259a354bdf3364174098f4224e9077c922d6841eed1f08e9d854d7f94e69b8f',
                         'engine/include/strata/core/emulate.hpp': '1b3d85eeb9179b20d70b260b267d52bed3d3b3b5f32b204608cf5998a995a636'})
    base.verify(build, BUILD)
    if matrix is not None:
        base.verify(matrix/'both-expert', base.DIRECT)
        base.verify(matrix/'on', base.OBJECTS)
    db = json.loads((build/'compile_commands.json').read_bytes())
    objects = {}
    for name, digest in VECTORS.items():
        row, = [r for r in db if Path(r['output']).name == name]
        args = shlex.split(row['command'])
        assert base.sha('\0'.join(args).encode()) == digest and row['directory'] == str(build)
        assert Path(row['file']).is_relative_to(source/'engine')
        if name in STUBS:
            assert args[0] == os.environ['CUDACXX'] and '-ccbin='+os.environ['CXX'] in args
        else:
            assert args[0] == os.environ['CXX']
        objects[name] = row['output']
    base.verify(build, {objects[k]: v for k, v in (DEFAULTS | STUBS).items()})
    for folder in ((build, matrix/'both-expert') if matrix is not None else (build,)):
        for lib, names in ((ENGINE, DEFAULTS), (KERNELS, STUBS)):
            members = base.run('ar', 't', folder/lib, cwd=build).decode().splitlines()
            for name in names:
                assert members.count(name) == 1
                expected = build/objects[name] if lib == ENGINE or folder == build else matrix/'on'/name
                assert base.run('ar', 'p', folder/lib, name, cwd=build) == expected.read_bytes()
    return {k: build/objects[k] for k in DEFAULTS | STUBS}


def excerpts(source, out):
    # Strata .74 MIT; no new main(), parsing, GPU discovery, or engine calls.
    text = (source/GENERATE).read_text()
    def block(start, end):
        assert text.count(start) == 1
        pos = text.index(start)
        return text[pos:text.index(end, pos)]
    policy = block('int ckpt_pool_env_state() {', '// perf-review D-4: the lent slots')
    startup = (block('    strata::core::apply_parallel_defaults_cuda(true, o.batch);', '#endif') +
               block('    bool kq_line_pending = false, kq_line_fused = false;', '\n#endif\n#if !defined(STRATA_USE_HIP)') + '\n' +
               block('        static const bool slot_copy_direct = [] {', '        auto direct_slot_copy =') +
               block('            static const bool ckpt_kv_direct = [] {', '            if (slot_copy_direct && at == nullptr)'))
    assert startup.count('strata::core::apply_') == 5
    for name, body in [('switches.inc', policy), ('startup.inc', startup)]:
        with (out/name).open('x') as f:
            f.write(body)


def recorder(source, build, objects, out, direct, *, mode8=None):
    assert mode8 is None or (type(mode8) is bool and not direct)
    exe = out/('mode8' if mode8 else 'direct' if direct else 'reference')
    extra = [] if mode8 is None else [f'-DTEST_MODE8={int(mode8)}']
    cxx = Path(os.environ['CXX'])
    headers = Path(os.environ['CUDACXX']).parents[1]/'targets/x86_64-linux/include'
    assert cxx.is_absolute() and str(cxx) == os.environ['CUDAHOSTCXX'] and headers.is_absolute()
    assert base.digest(cxx) == 'b5e3d8e5fe2eb4552b39c1f2e5266b1ec0d71697e4eba4f639fd0a177ce8865a'
    assert base.digest(headers/'cuda_runtime.h') == '1aaa84ed2ac4086acdf908390e4f742d28ecfb1bca94766944b9691fb2d47a13'
    assert base.run(cxx, '-dumpfullversion', cwd=out).strip() == b'11.2.0'
    base.run(cxx, '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror', '-UNDEBUG', '-DSTRATA_Q4_OPT=1',
             '-DTEST_STARTUP=1', f'-DTEST_EXPERT={int(direct)}', *extra, '-I'+str(out), '-I'+str(build/'strata_geometry'),
             '-I'+str(source/'engine/include'), '-isystem', headers, ROOT/'tests/qwen4_launches.cpp',
             *objects.values(), '-Wl,--wrap=dlopen,--wrap=dlsym,--wrap=dlclose', '-pthread', '-o', exe, cwd=out)
    st = exe.lstat()
    assert st.st_mode == (stat.S_IFREG | 0o700) and st.st_uid == 1000 and st.st_nlink == 1
    dyn = base.run('readelf', '-d', exe, cwd=out).decode()
    deps = re.findall(r'\(NEEDED\).*?\[(.*?)\]', dyn)
    assert deps and set(deps) <= {'libstdc++.so.6', 'libm.so.6', 'libgcc_s.so.1', 'libc.so.6', 'libpthread.so.0'}
    assert not re.search('RPATH|RUNPATH|AUDIT|FILTER|TEXTREL', dyn)
    imports = base.run('nm', '-Du', exe, cwd=out)
    assert not re.search(rb'cuda|\bcu[A-Z]|strata|dl(open|sym|close|mopen|vsym)|\b(fork|system|socket|exec)', imports)
    print(exe.name, 'CPU only:', sorted(deps))
    return exe


def cases(profile):
    yield 'overlap', 4, 'full', profile
    for batch in (0, 1, 2, 4, 8):
        yield 'bare'+str(batch), batch, 'full', {}
    for inventory in ('small', 'unknown', 'none', 'mixed', 'error', 'early'):
        yield inventory, 4, inventory, {}
    for v in ('0', ''):
        yield 'override-'+(v or 'empty'), 4, 'full', {key: v for key in PARALLEL | GDN | SM86}
    for name, delta in [('table-off', dict(SM86_PERF='0')), ('q4-off', dict(Q4_OPT='0')),
                        ('mode-zero', dict(EXP_MODE='0')), ('mode-empty', dict(EXP_MODE='')),
                        ('expdec', dict(EXP_MODE='0', EXPDEC='1')), ('old', dict(DEFAULTS='026')),
                        ('spec', dict(SPEC_ADAPT_SM86='1', SPEC_ADAPT_WARM='0')),
                        ('kq-off', dict(NV_KQ_DEFAULT='0', PF_FUSED='0')),
                        ('ckpt', dict(SLOT_CKPT_KV_DIRECT='1', CKPT_POOL_READY='27'))]:
        yield name, 4, 'full', profile | delta


def expected(batch, inventory, overrides):
    # Independently enumerated table; a supplied value, including '', wins.
    env = dict(GDN)
    if batch >= 2:
        env.update(PARALLEL)
    if inventory not in ('none', 'error', 'mixed') and overrides.get('SM86_PERF') != '0':
        env.update(SM86)
        if overrides.get('Q4_OPT') != '0':
            env.update(QFUSE='1', SMALL_UNR='3')
        if inventory == 'small':
            env.update(ADAPT_FETCH='2')
        elif inventory != 'unknown':
            env.update(VERIFY_DEVICE_HITS='1')
        if overrides.get('SPEC_ADAPT_SM86') == '1':
            env.update(SPEC_ADAPT_EVERY='2', SPEC_ADAPT_WARM='200')
    if inventory != 'none' and overrides.get('NV_KQ_DEFAULT') != '0' and overrides.get('DEFAULTS') != '026':
        env.update(MMQ_KQ='1')
    return env | overrides


def run_case(exe, direct, label, batch, inventory, overrides, *, mode8=None):
    env = {'CUDA_VISIBLE_DEVICES': '', 'NVIDIA_VISIBLE_DEVICES': 'void', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
           **{'STRATA_'+key: value for key, value in overrides.items()}}
    result = subprocess.run([exe, str(batch), inventory], stdin=subprocess.DEVNULL, env=env, cwd=exe.parent,
                            capture_output=True, text=True, timeout=8)
    if result.returncode:
        raise RuntimeError((label, result.returncode, result.stderr))
    want = expected(batch, inventory, overrides)
    policy, *lines = result.stdout.splitlines()
    flags = (want.get('SLOT_COPY_DIRECT') == '1', want.get('SLOT_COPY_BATCHSYNC', '0') != '0',
             want.get('SLOT_CKPT_KV_DIRECT') == '1', want.get('SLOT_CKPT_MOVE', '0') != '0',
             min(16, int(want.get('CKPT_POOL_READY') or 0)), -1 if 'CKPT_POOL' not in want else want['CKPT_POOL'] != '0',
             want.get('Q4_OPT') != '0', 'MMQ_KQ' in want and 'MMQ_KQ' not in overrides,
             inventory != 'none' and want.get('PF_FUSED') != '0' and want.get('PF_FUSED_KQ') != '0')
    assert policy == 'policy '+' '.join(str(int(i)) for i in flags), (label, policy, flags)
    if inventory in ('early', 'full'):
        fused = want.get('EXP_MODE') == '8' and inventory != 'early'
        if mode8 is not None and fused:
            blocked = any(want.get(k, '')[:1] not in ('', '0') for k in ('EXPDEC','NO_SUB16_GU','OLD_IQ_MMVQ'))
            allow = flags[6] and not blocked and not want.get('KQ_SPLIT', '').startswith('1')
            probes = lines.pop()
            assert probes == f'mode8 launches 58 specialized {4 if mode8 and allow else 0}', (label, probes)
            if label in ('overlap', 'q4-off', 'eight-expdec', 'old-iq', 'no-sub', 'split', 'split-2', 'zeroes', 'empty'):
                print(exe.name, label, probes)
        trace = lines.pop()
        enabled = direct and flags[6]
        fixed = enabled and not fused and want.get('EXPDEC') != '1'
        assert trace == (f'recorder {64+2*enabled-7*fused} fused-pairs {7*fused} fixed-launches {4*fixed} '
                         f'tiled {5*enabled} explicit-pick {2*enabled}'), (label, trace)
        if label in ('overlap', 'mode-zero', 'early', 'q4-off'):
            print(exe.name, label, policy, trace)
    assert sorted(lines) == sorted(f'STRATA_{key}={value}' for key, value in want.items()), label


def prepare(out, *inputs):
    if (not __debug__ or not sys.flags.isolated or not sys.flags.no_site or not sys.dont_write_bytecode or
            sys.version_info < (3, 11) or sys.platform != 'linux' or (os.getuid(), os.geteuid()) != (1000, 1000) or
            os.getenv('CUDA_VISIBLE_DEVICES') != '' or os.getenv('NVIDIA_VISIBLE_DEVICES') != 'void' or
            any(k.startswith('STRATA_') for k in os.environ) or resource.getrlimit(resource.RLIMIT_CORE)[0] != 0 or
            socket.if_nameindex() != [(1, 'lo')] or not out.is_absolute() or out.parent.resolve(strict=True) != out.parent or
            out.parent.stat().st_uid != 1000 or out.parent.stat().st_mode & 0o077 or
            any(out.is_relative_to(p) for p in (*inputs, ROOT))):
        raise ValueError('Use python3 -ISB, offline UID1000, hidden GPUs, no overrides or cores and new private scratch')
    os.umask(0o077)
    out.mkdir(mode=0o700)
    os.environ.update(TMPDIR=str(out), GIT_ALLOW_PROTOCOL='file', GIT_NO_LAZY_FETCH='1')


def check(source, build, matrix, out):
    prepare(out, source, build, matrix)
    profile = recipe()
    objects = verify(source, build, matrix)
    excerpts(source, out)
    for name in ('LICENSE', 'LICENSE.ggml'):
        data = (matrix/name).read_bytes()
        assert base.sha(data) == base.NOTICES[name]
        with (out/name).open('xb') as f:
            f.write(data)
    count = 0
    for direct in (False, True):
        units = objects.copy()
        if direct:
            units.update({name: matrix/'on'/name for name in STUBS})
        exe = recorder(source, build, units, out, direct)
        for args in cases(profile):
            run_case(exe, direct, *args)
            count += 1
    assert verify(source, build, matrix) == objects and recipe() == profile
    print('PASS', count, 'fresh processes; simulated visibility, no engine, CUDA runtime, driver or GPU execution')


if __name__ == '__main__':
    source, build, matrix, out = map(Path, sys.argv[1:])
    check(*(p.resolve(strict=True) for p in (source, build, matrix)), out)
