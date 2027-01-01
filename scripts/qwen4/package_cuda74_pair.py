"""Relink the reviewed SM86 .74 reference and direct-Q8 experiment for private qualification.

Input: pinned Strata source, original Ninja build, main matrix output and a
new directory outside them. Use the same isolated GCC/CUDA toolchain as the
matrix. No downloads, GPU use, engine execution, activation or model access.
Neither local source build is the signed .74 release.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

SOURCE = '119f81f2eff98c9a4516fe563c90cb51ff9fd9f3'
TREE = '5111bcf367ab813a6709fdefd19268972a51bf3e'
PROGRAM = 'CMakeFiles/strata.dir/src/program/generate.cpp.o'
BASE = {
    PROGRAM: 'd4aa3d73d1024bfa9de8cdbcbf5d55d6e353c393efd2fe8e1eb80074c3767b2b',
    'libstrata_engine.a': '79e6236ef5c5d30865762e41cc5d0b8505af55d82e1022a3d727596c4c65872f',
    'libstrata_kernels.a': 'c21357e676302b0ac62a7d8f1162810b00380a20c9625388842f7a169db8a731',
    'libstrata_prefill.a': 'd8f332d4682133ac55d6ed695769d73c553692d2647a6b4a7359ddf929808efe',
    'libstrata_pf_own.a': 'b7871c654dc72291284fcee8f1e354c3094e00531bce44bb0dfaec1ca4da89bb',
    'libstrata_pf_fp4.a': '443ecf01f5c182ab6fd94ec8157fadb8c80c0f8ce3f51522a92e2f5a61c485c4',
    'libstrata_spec.a': 'ce6242a03f548ed71350c3084542af5e90573127c5a8cf3f31c4a11ebe9c0805',
    'libstrata_qwen35.a': '4325092881aa1715389aaaaa6f43320c95d2d449a236c84506745ec09b6281b4',
    'libstrata_core.a': 'e853daa3d0469cce5986259a364c7a13439045b127c13c66b6e4344dfb597e14',
    'libstrata_kernels_cpu.a': 'e9d474637eca97e2767ba636d64c7aaae6973b697000752b39df44f21783a72a',
    'libstrata_quant.a': '7fa5e8cd3d71e8601e4da7a3b1930026a0f1aa80bf5652d239b1f0d279c223a8',
}
DIRECT = {
    'libstrata_engine.a': 'e8698c7786a57f5ed82876f41795171c35f450c05e80513690b83bc22d0a05a9',
    'libstrata_kernels.a': '4b59a0c2cf17964903eb3bdafaa35620eea2f37e245c6603cfa362e521f8d248',
}
OBJECTS = {
    'verify.cpp.o': '47c58c21aec6a61d021b3c5970ac1bb505014607109897411fb76c66f56c823e',
    'verify_kernels.cu.o': 'f5f7e84338a4f870278e45ac8c38982c6fa70f9df901ea5dfc55976610e39bf6',
    'sampler.cu.o': 'aef535a67976789eed26721f31e21dac8ad9df89daead561a1223a248cceda65',
    'iq_kernels.cu.o': 'a5e396bee18b20dca17a551d8bb4ebf540435bcefb64cb9494e244a5f94e9d2e',
}
NOTICES = {
    'LICENSE': '949b9b0aada7476006469e58ee4ffb0e0f68c2d9137e90a356757b61a09d37f0',
    'LICENSE.ggml': '94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d',
    'strata-static-components.txt': 'f97bbda06aaa8aac6160b93afbbf02f92b7982e02f837d5dcea71d8481e88107',
    'nvidia-cuda-runtime.txt': '119821dbcfec261b8874373d9110615e93c0409aab5526fecdda0b0078289d9e',
}
LINK_LIBS = {
    'libcudart.so.12': '256e6409e4f06f618e1fb53d4844a6b81cdded1013afa8ade40c22f99eb133b7',
    'libcublas.so.12': '5757ab5839fb4f203ca47ecb336110d10f4a5606b1e097f195fbca89774569e2',
    'libcublasLt.so.12': '2c9006a75c74b3bea2dc7ae2ec38ab038b0e45ea02cb4b717a915e8a5796acb1',
}


def check(ok, name):
    if not ok:
        raise ValueError('Unexpected .74 link input or output: '+name)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(folder, pins):
    for name, wanted in pins.items():
        p = folder/name
        st = p.lstat()
        check(stat.S_ISREG(st.st_mode) and st.st_uid == 1000 and not st.st_mode & 0o022 and
              st.st_nlink == 1 and p.resolve(strict=True) == p and digest(p) == wanted, name)


def run(*args, cwd):
    return subprocess.check_output(args, cwd=cwd, stdin=subprocess.DEVNULL, timeout=90)


def archives(build, direct):
    changed = {}
    for name in DIRECT:
        left, right = build/name, direct/name
        members = run('ar', 't', left, cwd=build).decode().splitlines()
        check(members == run('ar', 't', right, cwd=build).decode().splitlines()
              and len(members) == len(set(members)), 'archive order')
        for member in members:
            a, b = (sha(run('ar', 'p', path, member, cwd=build)) for path in (left, right))
            if a != b:
                check(member not in changed, member)
                changed[member] = b
    check(changed == OBJECTS, 'only the verifier, picker, sampler and expert objects may change')


def link(cxx, lib, build, folder, output, experiment):
    # The Ninja build's RUNPATH points inside the build kit. Reproduce the link
    # order without embedding a loader path. Use the same worker CUDA libs on
    # both arms, not copies of local ones or the CUDA driver stub at runtime.
    engine, kernels = (folder/f'libstrata_{name}.a' for name in ('engine', 'kernels'))
    run(cxx, '-O3', '-DNDEBUG', PROGRAM, '-o', output, '-L'+str(lib/'stubs'), '-L'+str(lib),
        engine, 'libstrata_prefill.a', 'libstrata_spec.a', lib/'libcudart.so.12',
        'libstrata_qwen35.a', 'libstrata_prefill.a', engine, 'libstrata_pf_own.a',
        lib/'stubs/libcuda.so', kernels, 'libstrata_core.a', '-ldl', lib/'libcublas.so.12',
        lib/'libculibos.a', lib/'libcublasLt.so.12', 'libstrata_pf_fp4.a', lib/'libcudart.so.12',
        'libstrata_kernels_cpu.a', 'libstrata_quant.a', '-lcudadevrt', '-lcudart_static',
        '-lrt', '-lpthread', '-ldl', cwd=build)
    st = output.lstat()
    check(st.st_mode == stat.S_IFREG | 0o700 and st.st_nlink == 1 and st.st_uid == 1000, 'link provenance')
    dyn = run('readelf', '-d', output, cwd=build).decode()
    libs = re.findall(r'\(NEEDED\).*?\[(.*?)\]', dyn)
    check(not re.search('RPATH|RUNPATH|AUDIT|FILTER|TEXTREL', dyn) and len(libs) == 7 and
          set(libs) == set(LINK_LIBS) | {'libstdc++.so.6','libm.so.6','libgcc_s.so.1','libc.so.6'}, 'dynamic libraries')
    symbols = run('nm', '-C', output, cwd=build).decode()
    for key in ('native_expert_grouped(', 'sample_tokens(', 'argmax_rows_wanted('):
        check('strata::kernels::'+key in symbols, key)
    for key in ('checked_pick::reduce(', 'q4_checked_pick(', 'tile_top20::stage(',
                'fixed_q8::project<true, false>', 'fixed_q8::project<false, false>'):
        check((key in symbols) == experiment, key)
    check(not re.search(r'fixed_q8::project<\w+, true>|q8_stripes::|__wrap_cudaLaunchKernel', symbols), 'unselected probes')
    return run('nm', '-Du', output, cwd=build)


def package(source, build, matrix, dest):
    check(__debug__ and sys.flags.isolated and sys.flags.no_site and os.getuid() == os.geteuid() == 1000 and
          os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('NVIDIA_VISIBLE_DEVICES') == 'void', 'isolation')
    check(not any(dest.is_relative_to(p) for p in (source, build, matrix, Path(__file__).resolve().parents[2])), 'output')
    os.umask(0o077)
    cxx = Path(os.environ['CXX'])
    lib = (Path(os.environ['CUDACXX']).parents[1]/'lib64').resolve(strict=True)
    check(cxx.is_absolute() and run(cxx, '-dumpfullversion', cwd=build).strip() == b'11.2.0', 'host compiler')
    git = ('git', '--no-replace-objects')
    check(run(*git, 'rev-parse', 'HEAD', 'HEAD:engine', cwd=source).decode().splitlines() == [SOURCE, TREE], 'source')
    direct = matrix/'both-expert'
    verify(build, BASE)
    verify(direct, DIRECT)
    verify(matrix/'on', OBJECTS)
    for name, wanted in LINK_LIBS.items():
        check(digest(lib/name) == wanted, name)
    archives(build, direct)
    dest.mkdir(mode=0o700)
    for name, wanted in NOTICES.items():
        raw = ((matrix/name).read_bytes() if name.startswith('LICENSE') else
               run(*git, 'show', SOURCE+':tools/packaging/notices/'+name, cwd=source))
        check(sha(raw) == wanted, name)
        with (dest/name).open('xb') as f:
            f.write(raw)
    manifest = dict(version='0.1.74', source=SOURCE, engine_tree=TREE, geometry='q4_lite', cuda_arch='86-real',
                    signed_release=False, activation_allowed=False, notices=NOTICES, engines={})
    imports = None
    for arm, folder in (('reference', build), ('experiment', direct)):
        (dest/arm).mkdir(mode=0o700)
        path = dest/arm/'strata'
        names = link(cxx, lib, build, folder, path, arm == 'experiment')
        check(imports is None or names == imports, 'dynamic imports')
        imports = names
        manifest['engines'][arm] = dict(bytes=path.stat().st_size, sha256=digest(path),
                                        objects=OBJECTS if arm == 'experiment' else {})
    verify(build, BASE)
    verify(direct, DIRECT)
    with (dest/'pair.json').open('xb') as f:
        f.write((json.dumps(manifest, sort_keys=True, separators=(',', ':'))+'\n').encode())
    for name in ('reference/strata', 'experiment/strata', 'pair.json'):
        print(name, (dest/name).stat().st_size, digest(dest/name))


if __name__ == '__main__':
    package(*(Path(p).resolve() for p in sys.argv[1:]))
