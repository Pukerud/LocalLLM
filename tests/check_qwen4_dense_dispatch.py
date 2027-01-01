"""CPU-only .74 decode dispatch audit, not a benchmark or the full Verifier.

python3 -ISB tests/check_qwen4_dense_dispatch.py SOURCE STOCK_BUILD NEW_SCRATCH

Use the original private build and an offline namespace as in check_qwen4_startup.
Never link an engine, CUDA runtime or driver. The source excerpts and original
host stubs are Strata MIT; keep the notices in the private output directory.
"""
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_qwen4_startup as startup
from check_qwen4_startup import base

# Object, complete NUL-separated compile vector, source. Compiler paths and
# switches are part of the pin, including the per-unit fast-math distinction.
EXTRA = {
    'native_mmvq': ('178ae328eacb9f4406106c59c264b61a4629651753547ce1d7ce034167faf989',
                    '770998b2cc7935429c4c946680408cd53fedbea5ced8d8493628c390909387f8',
                    'aac58f2e15b3ef16e274663e3e9e6e17e7d65ec7b57aea3719ece775ee0db24f'),
    'shared_expert': ('094eea258a436397a3ebb88deed9c765e4627aca6c4ffb16529bf1dafa9c93e9',
                      'ec102633bc5647aa4dbd915b23e6d4c85dc1b20134e3b877855dec7236793e1c',
                      '8d490debf238209e25ac14e090cb5a413f43a7ccd29aaf09f749292bd9629be0'),
    'native_bf16': ('1378bae7cb61e33e234bcf8935b3abcb960814074fe18a64e07c4fa8539fa5de',
                    '83dd4437bdfb8f6801e74012d896f14a5fba6812c38c483bd9e7121d5fcf6c52',
                    '1e89cc0dd9039f3b51e2926f7bb09eed5ac88de85703bc6a0f7eb66737c4368e'),
    'native_moe': ('693e57f14b264fe6ecf76e3ad8096dcd185e6700dccb802f4d1cf855b143249f',
                   '5e80a6ad8b7c69379c8ee49a0bd8262ccf480be94ad8785c765da6f6a058fa0c',
                   '814c1edd8426a7b5371b6fc8631459d60ae754e63ed6e5d63b21fb5e11e779ac'),
    'native_router': ('0f0cdc5d543337071daa3f38a476617ba3f669268321b56b0f6dddde35907031',
                      '909d2ec03bfd061dcbcf9e3fd68c446d73a7260cbe2d6893e485a1178df69187',
                      'a7a775f408dbd706fa83a43405a710167d695b76c43cb6fb13472eeda7e43b9e'),
    'rdna_mmvq': ('b213bb7f2c29fdb4503a9f3125037b6d88176ea1629d11f399950c05b545fa92',
                  '3757ba45bce5420ab23cba6adf8aca576e8b4a37ae7464d9b27a9d035037d653',
                  'ae575ca40e5b4ec5a0234ed65c279b996debe6a64f94ff48fc2ef15c420bb469'),
    'dense_i8_tc': ('bad9f88fb2d7791af78923e0f36cc4e3f785697386b911c380258f3d252a5729',
                    '5412a8e22182d03f73313843f0c04d63b30960fcbe8aee053367b7d69ca3df9b',
                    'b12b041db252675cb8383541174d27297c61227d3fb403db545fd899c961dacb'),
}
REGISTRATIONS = dict(native_mmvq=1026, shared_expert=11, native_bf16=139, native_moe=5,
                     native_router=5, rdna_mmvq=0, dense_i8_tc=31, sampler=12,
                     iq_kernels=730, verify_kernels=76)
HEADERS = {
    'bf16_gemv': 'b199bb72184f8b8bc11e572cc7fc8a815b1a357ab74540a23f644a3b00b3c7eb',
    'dense_i8_tc': '6dd947d5ae3ccb1569e16839bf714a9afb33ec177c05eecc30634c59150413e8',
    'fused_gr': '0793678298b861aa1f33b568a5309a8b24cdad6ea3683509579a57c77d47a2cf',
    'iq_kernels': '7c0045a905ba44bab4cfb0bd2f3d9a88896bb4a47e70c09fd1eb94874562a4f5',
    'loop_adapter': 'd25dcaf54eaf7e8fc6e4b7da9b5fdfe72d89b515bc7bba1dc91e40e512764c74',
    'native_mmvq': '315de8947961c5154778c6b4665c16291253a6869ad63959bb680dbb15cfdd1d',
    'native_moe': '4224a4cdc885f91dbea879895ef66cd34b13e3f8d1fcfa90a24b0320b3e61d47',
    'native_router': 'bc16ccdf55eb96af7ea12561c8929738e098af6d3d21e3c190c06791b2f63990',
    'nvfp4_decode_sm120': '4e57b7ae5cb3d8ac23cd026a4cc3bf367f5a3e84373583a5ab5ecdf7e3650592',
    'quantize_act': '0bdfc76213db12dffd25e507acafcaf1f7dff3b289555212675ec1116c1a4c6e',
    's_gemv': '2b30f81c764ba1ea86025dddb7484c1ced1eafcd0be2c7a32cc7bedcb59a9615',
    's2_gemv_q8': '5c2ccbdc5b3f3a66b9afef5bc799ae2a83bcb2103b258bb84e8d82aad06b4eb1',
    'sampler': '50fcabe5ceb0e8b04394542d23802236113f1d3b6125d76ec3b9eaa170218d8a',
    'shared_expert': '16047668f4728db791293a68213d746bd6ccd601cf67df94394f5a017e02f9d0',
    'verify_kernels': '79fbb1a9563f481c8caf747d4328a645cc29c838c561228d71b1b3ecc11bd16c',
    'window_limits': '6a230fa85dc4e3d245fe3bed3ce3ad2e653961d776c73cb3a446bc8c35a5cd71',
}


def inputs(src, build):
    objects = startup.verify(src, build, None)
    eng = src/'engine'
    base.verify(eng/'include/strata/kernels', {name+'.hpp': pin for name, pin in HEADERS.items()})
    base.verify(eng, {
        'include/strata/artifact/model_family.hpp': '27a43852ed18e6621f0e3bbb7116190e97b327c8bd256beaec63bf1252174418',
        'include/strata/core/batch_rows.hpp': 'cb5189ea66bfc217e8e0f0ec586e147d89893c6f44230a611a4386dcc92a9952',
        'include/strata/core/defaults_026.hpp': '8334976dff3bcf991dc54c52d413a0fdc00e15d40420f04d100e8370deac07b0',
        'include/strata/program/batch_groups.hpp': '0d3a45e4bd13ad80e8b0af47bebc70f7025972527dac0bd8d558f1f9b00fdf84',
        'include/strata/core/geometry.hpp': '175775db467519ede2abf16deb923922264b85d1824631f4229ced24b33eff93',
        'include/strata/core/geometry_checks.hpp': 'd7533814729ff0a7aca28fbe5a2c55d31e18e30eb9b0e1e927870e9f14f36203',
        'include/strata/core/geometries/q4_lite.hpp': '5440bdf36c8e0f5794a222a22c28a9b8bd77705a698910376b6ff32c090e9c0f',
        'include/strata/core/lookup_default.hpp': '4c58e4dfa66512b07effc71e2eae4a2561b784bffe2df23e3653f6756529e4d0',
        'include/strata/core/q4_opt.hpp': 'd1700e9938e1066c7a02349fdf5f95c866796c15c278084759aafac7e3830cb1',
        'include/strata/core/sm120_series.hpp': '506b5d0b5bf3369f2f5551188f4fe8203dbad0d8e742e6d303053aea23529f67',
        'include/strata/prefill/staged_fo_rule.hpp': '4e4ec5943888304efaa357aaafe96ce10e650274ce3508ab4347c677a35cc503',
        'include/strata/core/verify.hpp': '73bd83de44104558a9d8db0e7e1d994bbc88028f57e0130afe2c08256e2524ec',
        'src/core/verify.cpp': '5d3427f564228e2a59a30eabac3cca756f2332f7efb9be412eccaff870e01160',
        'src/core/layer.cpp': 'd63fc001474630dba296c862dafd144ece88a73dbdd192da65c66de9e3ebc59e',
        'src/prefill/prefill.cpp': '9fe752e664124e65f880968696a523b77e9a14cda7ec5f0b09d5c393f08613b7',
        'src/kernels/cuda/fused_gr.cu': '08abda7726be6bc67dfcddf97bbc1651da3433c6e53e96e2ad264941da0a6234',
        'src/kernels/cuda/iq_kernels.cu': '1adb3dff13fd454c410c08b79f6949caca6ce9c3dfc43ddc617178efa278882c',
        'src/kernels/cuda/sampler.cu': '09ca20b240e47c0504a041b84f83972be496af536bc62b924c564646e5bac603',
        'src/kernels/cuda/verify_kernels.cu': 'd7afc49a80f8278763c05111adfa1681b57335fcf11a7572cc4747d70e90c033',
        **{'src/kernels/cuda/'+k+'.cu': v[2] for k, v in EXTRA.items()},
    })
    db = json.loads((build/'compile_commands.json').read_bytes())
    archive = build/startup.KERNELS
    members = base.run('ar', 't', archive, cwd=build).decode().splitlines()
    for unit, count in REGISTRATIONS.items():
        name = unit+'.cu.o'
        row, = [r for r in db if Path(r['output']).name == name]
        obj = build/row['output']
        args = shlex.split(row['command'])
        assert row['directory'] == str(build) and Path(row['file']) == eng/'src/kernels/cuda'/(unit+'.cu')
        assert args[0] == os.environ['CUDACXX'] and '-ccbin='+os.environ['CXX'] in args
        assert '--generate-code=arch=compute_86,code=[sm_86]' in args and '-DSTRATA_VERIFY_MAX_T=8' in args
        assert ('--use_fast_math' in args) == (unit in ('native_mmvq','native_bf16','native_router','native_moe'))
        if unit in EXTRA:
            pin, vector, _ = EXTRA[unit]
            assert base.sha('\0'.join(args).encode()) == vector
            base.verify(build, {row['output']: pin})
            assert members.count(name) == 1 and base.run('ar', 'p', archive, name, cwd=build) == obj.read_bytes()
            objects[name] = obj
        assert objects[name] == obj
        assert base.run('readelf', '-rW', obj, cwd=build).count(b' __cudaRegisterFunction ') == count, name
    assert set(objects) == set(startup.DEFAULTS) | {k+'.cu.o' for k in REGISTRATIONS}
    return objects


def excerpts(src, out):
    # One-based ranges of immutable sources, including the original preprocessor
    # choices. Only the named decisions are replayed. No real allocations,
    # device code, GGUF loading, transfers, stream waits or graph capture.
    for name, path in [('LICENSE', HERE.parent/'scripts/hy41-strata/LICENSE.strata'),
                       ('LICENSE.ggml', src/'engine/third_party/ggml/LICENSE')]:
        data = path.read_bytes()
        assert base.sha(data) == base.NOTICES[name]
        with (out/name).open('xb') as f:
            f.write(data)
    startup.excerpts(src, out)

    def take(path, *spans):
        lines = (src/'engine'/path).read_text().splitlines(True)
        pieces = []
        for span in spans:
            first, last = (span, span) if isinstance(span, int) else span
            assert 0 < first <= last <= len(lines)
            pieces += [f'#line {first} "{path}"\n', *lines[first-1:last]]
        return ''.join(pieces)

    def v(*spans):
        return take('src/core/verify.cpp', *spans)

    def pf(*spans):
        return take('src/prefill/prefill.cpp', *spans)

    def gen(*spans):
        return take('src/program/generate.cpp', *spans)

    def gr(*spans):
        return take('src/kernels/cuda/fused_gr.cu', *spans)

    bodies = {
        'options': gen(1041, 1042, 1075, 1084, 1090, 1094, (1162,1163), 1180, 1182, 1186, 1193, 1195, 1206, 1217, 1219),
        'split_limit': gen((1740,1741)),
        'split': gen((4990,5016), (5048,5053)),
        'multi': gen(5063),
        'lookup': gen((1567,1586)),
        'windows': gen((5253,5272), (5305,5316), (8160,8178), (8185,8199)),
        'groups': gen((8235,8242), (8249,8258), (8266,8276), (8285,8293), (8298,8310),
                      (13707,13711), (16946,16951), (18079,18080), 18082, (18086,18091)),
        'active': gen((18155,18158)),
        'padding': gen(18729, (18801,18811)),
        'read_class': pf((411,429)),
        'read_device': pf((3626,3637)),
        'read_allowed': gen((20895,20896), (20903,20909)),
        'read_size': gen(21109),
        'rows': v((6413,6414)),
        'self_commit': v((353,356), (374,375), (414,420)),
        'slot_init': v((1036,1037), (5392,5395)),
        'slot_settings': take('include/strata/core/verify.hpp', (151,154), (353,359), (364,367), 369),
        'slot_stage': v((6114,6118)),
        'slot_flags': v((6582,6597), (6606,6608)),
        'slot_verdict': gen((18622,18625)),
        'key': take('include/strata/core/verify.hpp', (529,540)),
        'native': gen((5388,5389), (6388,6389), 6391),
        'flags': v(136, (199,201), 205, (233,250), 331, (432,442), (6553,6559)),
        'resident': take('include/strata/core/verify.hpp', 652),
        'res_init': v((1488,1490), (1494,1506)),
        'refresh': v((3798,3806)),
        'capacity': take('include/strata/core/verify.hpp', 890) + v((1254,1258)),
        'select': v(1683, 1686, 1722, (1724,1732), (2997,3003), 3018, (3022,3028)),
        'fork': v(3004, (3006,3008)),
        'router': v((3054,3074)),
        'route_plan': v((3108,3109), (3116,3121)),
        'shared': v((3171,3176), (3187,3202)),
        'signal': v(3207, (3209,3210)),
        'plan': v(3222, (3255,3262), 3266),
        'grouped': v((3286,3287)),
        'resident_call': v(3297),
        'head_flags': v(132, (469,483)) + gr((50,54), (255,259)),
        'head_args': v(1680, (3231,3240)),
        'head_image': gr((4261,4285)),
        'head_mix': v((3584,3592), (3596,3647)),
        'join': v((3419,3421)),
        'combine': v((3423,3427), (3434,3438)),
        'single': take('src/core/layer.cpp', 535),
        'head': v((3660,3700)),
        'row': v((6351,6366)),
        'full_logits': v(6616),
        'sample': v((6391,6405)),
        'pf_flags': pf((978,982), (988,1000), (1059,1062)),
        'pf_gate': pf((5338,5339)),
    }
    for name, body in bodies.items():
        with (out/(name+'.inc')).open('x') as f:
            f.write(body)


def build_recorder(src, build, objects, out):
    cxx = Path(os.environ['CXX'])
    headers = Path(os.environ['CUDACXX']).parents[1]/'targets/x86_64-linux/include'
    assert cxx.is_absolute() and str(cxx) == os.environ['CUDAHOSTCXX'] and headers.is_absolute()
    assert base.digest(cxx) == 'b5e3d8e5fe2eb4552b39c1f2e5266b1ec0d71697e4eba4f639fd0a177ce8865a'
    assert base.digest(headers/'cuda_runtime.h') == '1aaa84ed2ac4086acdf908390e4f742d28ecfb1bca94766944b9691fb2d47a13'
    assert base.run(cxx, '-dumpfullversion', cwd=out).strip() == b'11.2.0'
    exe = out/'dispatch'
    base.run(cxx, '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror', '-UNDEBUG', '-DSTRATA_Q4_OPT=1',
             '-DSTRATA_WITH_LOOP=1', '-DSTRATA_VERIFY_MAX_T=8', f'-DREGISTRATIONS={sum(REGISTRATIONS.values())}',
             '-I'+str(out), '-I'+str(build/'strata_geometry'), '-I'+str(src/'engine/include'), '-isystem', headers,
             HERE/'qwen4_dense_dispatch.cpp', *objects.values(), '-Wl,--wrap=dlopen,--wrap=dlsym,--wrap=dlclose,--wrap=fopen',
             '-pthread', '-o', exe, cwd=out)
    st = exe.lstat()
    assert st.st_mode == stat.S_IFREG | 0o700 and st.st_uid == 1000 and st.st_nlink == 1
    dyn = base.run('readelf', '-d', exe, cwd=out).decode()
    libs = re.findall(r'\(NEEDED\).*?\[(.*?)\]', dyn)
    assert libs and set(libs) <= {'libstdc++.so.6','libm.so.6','libgcc_s.so.1','libc.so.6','libpthread.so.0'}
    assert not re.search('RPATH|RUNPATH|AUDIT|FILTER|TEXTREL', dyn)
    imports = base.run('nm', '-Du', exe, cwd=out)
    assert not re.search(rb'cuda|\bcu[A-Z]|strata|dl(open|sym|close|mopen|vsym)|\b(fork|system|socket|exec|posix_spawn|popen|fopen|connect)', imports)
    print('CPU recorder', sorted(libs), len(objects), 'objects;', sum(REGISTRATIONS.values()), 'registrations')
    return exe


CONTROLS = {
    'overlap': {}, 'b6-off': dict(B6_MMVQ_ROWS='0'), 'q80-off': dict(Q80_ROWS1='0'),
    'two': dict(NO_MMVQ_ROWS2='0'), 'one': dict(NO_MMVQ_ROWS2='1'), 'empty': dict(NO_MMVQ_ROWS2=''),
    'tc3': dict(DENSE_I8_TC_MIN_T='3'), 'tc-off': dict(DENSE_I8_TC_MIN_T='3', DENSE_I8_TC='0'),
    'lfuse-off': dict(LFUSE='0'), 'gate-off': dict(LFUSE_GATE='0'), 'pair-off': dict(LFUSE_PAIR='0'),
    'shared-off': dict(SH_STREAM='0'), 'profile': dict(VERIFY_PROFILE='1'), 'route-stats': dict(ROUTE_STATS='1'),
    'unroll': dict(SMALL_UNR='2'), 'tsum': dict(TSUM='1'), 'mmvf-rows': dict(MMVF_ROWS='1'),
    'gu-off': dict(GU_SWIGLU='0'), 'swiglu-off': dict(FUSED_SWIGLU_Q81='0'), 'il-off': dict(MMVQ_IL='0'),
    'q4-off': dict(Q4_OPT='0'), 'arg-off': dict(ARGMAX_ROWS='0'), 'multi-off': dict(MULTI_BLOCK_ARGMAX='0'),
    'nan-off': dict(NAN_GUARD='0'), 'hc-off': dict(HC_UPMIX='0'), 'hc-min': dict(PF_SWITCH_MIN_T='128'),
}


def run_case(exe, label, profile):
    env = {'CUDA_VISIBLE_DEVICES': '', 'NVIDIA_VISIBLE_DEVICES': 'void', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
           **{'STRATA_'+k: v for k,v in profile.items()}}
    p = subprocess.run([exe], cwd=exe.parent, stdin=subprocess.DEVNULL, env=env,
                       capture_output=True, text=True, timeout=7)
    want = startup.expected(4, 'full', profile)
    added = [k for k in (*startup.SM86, 'SMALL_UNR', 'VERIFY_DEVICE_HITS') if k in want and k not in profile]
    message = (f'strata: sm_86 (Ampere): {len(added)} exact speed switches on by default '
               '(STRATA_SM86_PERF=0 turns them off; a switch you set is kept): '+' '.join(added)+'\n')
    if p.returncode or p.stderr != message:
        raise RuntimeError((label, p.returncode, p.stderr))
    *lines, trace = p.stdout.splitlines()
    assert sorted(lines) == sorted('STRATA_'+k+'='+v for k,v in want.items()), label
    # Two ordinary batch widths, four solo widths, then four diagnostic
    # widths outside the profile. Counts are coverage, not execution costs.
    q4 = label != 'q4-off'
    aux = 0 if label in ('q4-off','lfuse-off','gate-off') else 10 if label == 'mmvf-rows' else 6
    pairs = 0 if label in ('lfuse-off','pair-off') else 8
    fork = 0 if label in ('shared-off','profile') else 10
    plan = 10 if q4 and label != 'route-stats' else 0
    arg = 0 if label in ('arg-off','multi-off') else 10
    guard = 0 if label == 'nan-off' else 10
    prefix = (f'profile-aux {min(aux,6)} profile-pairs {pairs//2} all-aux {aux} all-pairs {pairs} '
              f'fork {fork} fused-plan {plan} argmax {arg} guard {guard} launches ')
    # Projection probes: 12*8, optional 9/16, one pair and two packed. Per
    # window: router, (fused or separate) plan, shared, routed, combine, head.
    probes = 99 + 2*(label != 'tc-off')
    routing = 10 + 10*q4 + 20*(label == 'route-stats')
    shared = 10*7 - pairs - 2*aux + 10*(label == 'swiglu-off')
    expert_and_combine = 10*4
    # Over 16 masks each slot is live 8 times. Each group's leading
    # slot also pads 4 times: first with greedy, then with sampled state.
    live, pads = 4*8, 2*4
    batch_draws = 2*(live + live + pads)
    # Four split draws, capture, sync error, two no-scratch one-block draws.
    head_and_draws = 10*3 + guard + 2 + batch_draws + 8 + 1 + 2 + 2
    total = probes + routing + shared + expert_and_combine + head_and_draws
    assert trace == prefix+str(total), (label, trace, total)
    print(label, trace)
    return total


def check(src, build, out):
    startup.prepare(out, src, build)
    assert not any(k in os.environ for k in ('LD_PRELOAD','LD_AUDIT','CPATH','CPLUS_INCLUDE_PATH','C_INCLUDE_PATH',
                                             'GCC_EXEC_PREFIX','COMPILER_PATH','LIBRARY_PATH'))
    profile = startup.recipe()
    from localllm.qwen4 import qwen4_heretic_profile as p
    cfg = p.configuration(p.C74.OVERLAP)
    assert not cfg.get('split_skip_if_fits') and not cfg.get('split_engine_note')
    args = cfg['args']
    assert args.count('--native') == args.count('--spec') == 1 and args[args.index('--spec')+1] == '2'
    assert not set(args).intersection(('--spec-split', '--mtp', '--draft', '--batch-mtp', '--lookup-max-t',
                                       '--lookup-chain', '--suffix-draft', '--mtp-max-t', '--split-skip-if-fits',
                                       '--split-device', '--peer-device', '--short-read', '--batch', '--slots', '--parallel'))
    assert args[args.index('--native')+1] == args[args.index('--native-dense-gguf')+1]
    assert profile['QFUSE'] == profile['HC_Q8'] == profile['VHEAD_BITPLANE'] == '0'
    assert args.count('--batch-groups') == args.count('--no-prefill-borrow') == 1
    assert not set(profile).intersection(('PIPED_MTP', 'PIPED_LOOKUP', 'BATCH_MTP', 'BATCH_DF2', 'SLOT_READ',
                                          'SLOT_READ_WIDE', 'HEAD_HOST', 'PEER_HEAD_SPLIT', 'ADMIT_MERGE_FIRST',
                                          'PIPELINE_SWITCH', 'CKPT_REREAD', 'FUSE_HEAD_GR', 'HEAD_MIX_MULTI', 'NAN_INJECT'))
    objects = inputs(src,build)
    excerpts(src,out)
    exe = build_recorder(src,build,objects,out)
    digest = base.digest(exe)
    counts = {label: run_case(exe,label,profile | override) for label,override in CONTROLS.items()}
    assert counts['gate-off'] == counts['overlap']+12 and counts['pair-off'] == counts['overlap']+8
    assert counts['route-stats'] == counts['overlap']+20 and counts['swiglu-off'] == counts['overlap']+10
    assert counts['mmvf-rows'] == counts['overlap']-8 and counts['nan-off'] == counts['overlap']-10
    assert inputs(src,build) == objects and profile == startup.recipe() and base.digest(exe) == digest
    print('PASS', len(counts), 'fresh CPU processes;', sum(counts.values()), 'checked launches; no engine or GPU execution')


if __name__ == '__main__':
    source, build, out = map(Path,sys.argv[1:])
    check(source.resolve(strict=True),build.resolve(strict=True),out)
