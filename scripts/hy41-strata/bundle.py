"""Prepare and audit an inactive local CUDA build. Never contacts or installs on a worker.

No model download, auth, CUDA inference, hardware query or operating-system package change.
The output is an offline review candidate. It cannot authorize a trial or a LAN deployment.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile

from candidate import HERE, REV, ROOT, manifest, offline, recipe, require, sha, tokenizer

PARTS = ['engine', 'tools/hy4_flash', 'terminal/serve', 'terminal/strata_control', 'terminal/tools']
LIBS = ('libcudart.so.12', 'libcublas.so.12', 'libcublasLt.so.12')
INPUTS = {'LICENSE.strata': '949b9b0aada7476006469e58ee4ffb0e0f68c2d9137e90a356757b61a09d37f0',
          'gsq_dual.inc': '8a79a91cae7e1eb87b854e356c5dde536c0f8bf05d1255be1310fbb99dc853b6',
          'vision.patch': '126ff77ce14d43208cb1ae93d460cc938ddd5f1ccddf9af907c2691c6cf8d4be',
          'strata.patch': '11063542faf4a0bd112844be76cb25cdff23501ea83a861e0e129d9402ccc3f2'}
BUILD_TOOLS = ('bundle.py', 'candidate.py', 'build.sh', 'dependencies.py', 'frontend.py')
TUNE = HERE.parent / 'hy41-tuning'
TUNING = {
    'turns.patch': '890d7d17113c80b19051e228b1240fc1bd236ffd921ab4d6593cb5572bb7d394',
    'linear.patch': '8f27ffb6b7771cf347c9ff7a9cf2c2ee8dd3b8a36b419b5f12e417d06b024d83',
    'sample.patch': 'f921973bb8fe71683706a3363b542a0a03e4f6bbcf18d89cbae25b33dfae25cf',
    'gsq_sample.inc': '9d4e94fd00d252a64fd573b5c3f1b47dd76bdf5b92f25eb1255eef615c38ca7e',
    'vision_tile.inc': '2f99dae5088c441b96e473cf53957082f501857ccd319740c85deaba20547e4f',
}
TUNED_LOOP = '93c85247ec8b8318485f6769ebbf1f3280297370aba3a16e341f1318b8587058'


def check_tuning():
    require(all(sha(TUNE / name) == pin for name, pin in TUNING.items()), 'changed host tuning inputs')


CUDA_PINS = dict(zip(LIBS, (
    '256e6409e4f06f618e1fb53d4844a6b81cdded1013afa8ade40c22f99eb133b7',
    '5757ab5839fb4f203ca47ecb336110d10f4a5606b1e097f195fbca89774569e2',
    '2c9006a75c74b3bea2dc7ae2ec38ab038b0e45ea02cb4b717a915e8a5796acb1')))
TOKENS = {'chat_template.jinja': '61fc74543432c190f570cbcdbc09079893ba7022ca7a52f8a851f351725636a3',
          'merges.txt': 'fd62cf9ad198e3252758cda475c00ac2e2398974d666064af81811bdfff5ea19',
          'token_type.json': '7764d59fe6e3932ccf7e1d648480b49d7a94070259e7d9b00a1664253b378396',
          'tokenizer.json': '22b80f1b4f1c994b5dd0bf85ff4422e76805bbb115cde647855d13f6da51949b',
          'vocab.json': 'ad6c0cb94e4ec278a1ad22f3dcca53c5a5a0a07f14ae04002de1c6648bc6d0c6'}


def prepare(repo, tree):
    git = ['git', '--no-replace-objects', '-c', 'core.autocrlf=false', '-C', repo]
    require(sp.check_output([*git, 'rev-parse', '--verify', REV + '^{commit}']).decode().strip() == REV,
            'missing upstream revision')
    require(sp.check_output([*git, 'cat-file', 'blob', REV + ':LICENSE']) == (HERE / 'LICENSE.strata').read_bytes(),
            'upstream attribution differs')
    tree.mkdir(mode=0o700)
    # git archive can rewrite CRLF even with autocrlf disabled. Read committed
    # blobs, independent of export attributes, external filters and working copy.
    blobs = []
    for line in sp.check_output([*git, 'ls-tree', '-r', '-z', REV, *PARTS]).decode().split('\0')[:-1]:
        meta, name = line.split('\t', 1)
        mode, typ, oid = meta.split()
        require(mode in ('100644', '100755') and typ == 'blob' and not Path(name).is_absolute() and
                '..' not in Path(name).parts, 'unexpected pinned object')
        blobs.append((name, oid, mode))
    with tempfile.TemporaryFile() as stream:
        sp.run([*git, 'cat-file', '--batch'], input=''.join(oid + '\n' for _, oid, _ in blobs).encode(),
               stdout=stream, check=True)
        stream.seek(0)
        for name, expected, mode in blobs:
            actual, kind, size = stream.readline().decode().split()
            require(actual == expected and kind == 'blob', 'source differs: ' + name)
            data = stream.read(int(size))
            require(len(data) == int(size) and stream.read(1) == b'\n', 'truncated Git object')
            dest = tree / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as f:
                f.write(data)
            if mode == '100755':
                dest.chmod(0o700)
        require(not stream.read(1), 'unexpected Git object')
    for name in ('strata.patch', 'vision.patch'):
        require(sha(HERE / name) == INPUTS[name], 'unreviewed source patch')
        apply = ['git', 'apply', '--no-index', '--whitespace=error', HERE / name]
        sp.run([*apply, '--check'], cwd=tree, check=True)
        sp.run(apply, cwd=tree, check=True)
        sp.run([*apply, '--reverse', '--check'], cwd=tree, check=True)
    native = tree / 'engine/src/hy4flash_gguf'
    shutil.copyfile(HERE / 'gsq_dual.inc', native / 'gsq_dual.inc')
    check_tuning()
    for name in TUNING:
        if name.endswith('.patch'):
            apply = ['git', 'apply', '--no-index', '--whitespace=error', TUNE / name]
            for options in (['--check'], [], ['--reverse', '--check']):
                sp.run([*apply, *options], cwd=native, check=True)
        else:
            require(not (native / name).exists(), 'include collision')
            shutil.copyfile(TUNE / name, native / name)
    require(sha(native / 'gsq_dual.inc') == TUNED_LOOP, 'unexpected scheduler')
    print('PINNED_PATCH_OK', len(blobs), 'original blobs; host tuning', flush=True)


def audit_elf(exe):
    dyn = sp.check_output(['readelf', '-dW', exe], text=True)
    require(re.findall(r'\((?:RUNPATH|RPATH)\).*?\[(.*?)\]', dyn) == ['$ORIGIN'], 'unsafe SDK search path')
    needed = set(re.findall(r'\(NEEDED\).*?\[(.*?)\]', dyn))
    require(set(LIBS) <= needed <= set(LIBS) | {'libc.so.6', 'libm.so.6', 'libgcc_s.so.1', 'ld-linux-x86-64.so.2'},
            'unexpected runtime dependencies')
    ver = sp.check_output(['readelf', '-VW', exe], text=True)
    glibc = max(tuple(map(int, n.split('.'))) for n in re.findall(r'Name: GLIBC_([\d.]+)', ver))
    require(glibc <= (2, 35) and 'GLIBCXX_' not in ver, 'requires a newer C/C++ runtime')
    return {'glibc_floor': '.'.join(map(str, glibc)), 'needed': sorted(needed), 'runpath': '$ORIGIN'}


def audit_build(tree, build):
    txt = (build / 'CMakeCache.txt').read_text()
    cache = dict(re.findall(r'^([^#/:\n][^:\n]*):\w+=(.*)$', txt, re.M))
    expect = {'CMAKE_HOME_DIRECTORY': str(tree / 'engine'), 'CMAKE_BUILD_TYPE': 'Release',
              'STRATA_ENABLE_CUDA': 'ON', 'STRATA_BUILD_HY4_FLASH': 'ON', 'STRATA_BUILD_HY4': 'OFF',
              'STRATA_PORTABLE': 'ON', 'STRATA_BUILD_TESTS': 'OFF', 'CMAKE_CUDA_ARCHITECTURES': '86-real'}
    require(all(cache.get(k) == v for k, v in expect.items()), 'mismatched CMake configuration')
    out = sp.check_output(['ninja', '-C', build, '-n', 'strata-hy4'], text=True)
    require('no work to do.' in out and '[1/' not in out, 'incomplete or stale build')
    exe = build / 'strata-hy4'
    require(not exe.is_symlink() and exe.is_file() and exe.stat().st_uid == 1000, 'bad build executable')
    api = audit_elf(exe)
    cuda = Path(cache['CUDAToolkit_ROOT'])
    lib = cuda / 'lib64'
    versions = {n: (lib / n).resolve().name for n in LIBS}
    require(versions == {'libcudart.so.12': 'libcudart.so.12.9.79', 'libcublas.so.12': 'libcublas.so.12.9.2.10',
                         'libcublasLt.so.12': 'libcublasLt.so.12.9.2.10'}, 'unexpected CUDA runtime')
    api.update(versions=versions, external_sha256={n: sha(lib / n) for n in LIBS})
    require(api['external_sha256'] == CUDA_PINS, 'CUDA runtime bytes differ')
    nvcc = sp.check_output([cache['CMAKE_CUDA_COMPILER'], '--version'], text=True)
    require('V12.9.86' in nvcc, 'wrong CUDA compiler')
    dump = cuda / 'bin/cuobjdump'
    elf = sp.check_output([dump, '--list-elf', exe], text=True)
    ptx = sp.check_output([dump, '--list-ptx', exe], text=True, stderr=sp.STDOUT)
    images = re.findall(r'\bsm_\d+\w*', elf)
    require(len(images) == 61 and set(images) == {'sm_86'} and 'No PTX file' in ptx, 'wrong CUDA targets')
    api['sm86_cubins'] = len(images)
    api.update(nvcc='12.9.86', arch='86-real', cxx=sp.check_output(
        [cache['CMAKE_CXX_COMPILER'], '-dumpfullversion'], text=True).strip())
    require(api['cxx'] == '11.2.0', 'wrong host compiler')
    env = {'CUDA_VISIBLE_DEVICES': '', 'NVIDIA_VISIBLE_DEVICES': 'void', 'LD_LIBRARY_PATH': str(lib),
           'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'}
    require(sp.check_output([exe, '--version'], env=env, text=True, timeout=10).strip() == 'strata-hy4 0.1.97',
            'unexpected upstream version')
    help_text = sp.check_output([exe, '--help'], env=env, stderr=sp.STDOUT, text=True, timeout=10)
    require('usage: strata-hy4' in help_text and '--vision-shard' in help_text, 'CLI load failed')
    return api


def bundle(repo, tree, build, header, output):
    require(not output.exists() and not output.is_relative_to(tree) and not output.is_relative_to(build),
            'give a fresh, separate destination')
    with tempfile.TemporaryDirectory() as d:
        reference = Path(d) / 'source'
        prepare(repo, reference)
        require(manifest(tree) == manifest(reference), 'working source differs from pinned patch')
    abi = audit_build(tree, build)
    print('ELF_AND_CLI_OK', abi['glibc_floor'], flush=True)
    sp.run([sys.executable, '-B', ROOT / 'tests/hy41_strata_dual.py', tree, header], check=True, timeout=90)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'candidate'
        stage.mkdir(mode=0o700)
        shutil.copyfile(HERE / 'LICENSE.strata', stage / 'LICENSE.strata')
        shutil.copyfile(build / 'strata-hy4', stage / 'strata-hy4')
        # No launch permission. Staging is not a reviewed installation.
        (stage / 'strata-hy4').chmod(0o400)
        for source in sorted((tree / 'terminal').rglob('*')):
            relative = source.relative_to(tree)
            web = relative.parts[:3] == ('terminal', 'serve', 'web')
            if not source.is_file() or source.name.startswith('test_') or 'tests' in relative.parts:
                continue
            if not web and source.suffix not in ('.py', '.jinja', '.json'):
                continue
            dest = stage / relative
            dest.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
            shutil.copyfile(source, dest)
        tokenizer(stage, header, stage / 'tokenizer')
        require(manifest(stage / 'tokenizer') == TOKENS, 'changed tokenizer bytes')
        # Test the staged handler, tokenizer and web files, not the larger source tree.
        sp.run([sys.executable, '-B', ROOT / 'tests/hy41_strata_http.py', tree, header, '--packaged', stage],
               check=True, timeout=90)
        sp.run([sys.executable, '-B', ROOT / 'tests/hy41_strata_guard.py', tree], check=True, timeout=90)
        from serve import server
        plan = recipe()
        args = plan['native_args'][1:]
        cfg = dict(arch='hy4-flash', backend='cuda', parallel=2, drafting='off', session_cache_dir='off', args=args)
        require(server.engine_args(cfg, announce=False) == args, 'server changed args')
        plan.update(abi=abi, sources=INPUTS, tuning=TUNING, files=manifest(stage),
                    external_python=python_deps(), build_tools={n: sha(HERE / n) for n in BUILD_TOOLS})
        (stage / 'offline.json').write_text(json.dumps(plan, indent=2, sort_keys=True) + '\n')
        require(not output.exists(), 'destination collision')
        stage.rename(output)
    pin = sha(output / 'offline.json')
    verify(output, pin)
    print('OFFLINE_ONLY_OK', sha(output / 'strata-hy4'), pin)


def python_deps():
    from importlib.metadata import version
    import regex
    import platform
    return {'python': platform.python_version(), 'regex_module': regex.__version__,
            **{name: version(name) for name in ('Pillow', 'Jinja2', 'MarkupSafe')}}


def verify(folder, expected):
    check_tuning()
    require(folder.resolve() == folder and not folder.is_symlink(), 'redirected output')
    data = manifest(folder)
    require(re.fullmatch('[0-9a-f]{64}', expected) and data.pop('offline.json') == expected,
            'supply a trusted external inventory pin')
    saved = json.loads((folder / 'offline.json').read_bytes())
    require(all(saved.get(k) == v for k, v in json.loads(json.dumps(recipe())).items()) and
            saved['tuning'] == TUNING and saved['abi']['external_sha256'] == CUDA_PINS and
            saved['files'] == data and saved['sources'] == INPUTS and
            saved['build_tools'] == {n: sha(HERE / n) for n in BUILD_TOOLS} and
            manifest(folder / 'tokenizer') == TOKENS and data['LICENSE.strata'] == INPUTS['LICENSE.strata'] and
            (folder / 'strata-hy4').stat().st_mode & 0o777 == 0o400, 'not the exact inactive candidate')
    print('INVENTORY_OK', len(data), 'pinned files; target runtime not certified')


def main():
    offline()
    os.environ.update(GIT_NO_LAZY_FETCH='1', GIT_TERMINAL_PROMPT='0', LC_ALL='C')
    require(all(sha(HERE / name) == pin for name, pin in INPUTS.items()), 'kit changed')
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='mode', required=True)
    for cmd, names in [('source', ['repo', 'tree']), ('bundle', ['repo', 'tree', 'build', 'header', 'output'])]:
        parser = sub.add_parser(cmd)
        for name in names:
            parser.add_argument(name, type=Path)
    check = sub.add_parser('verify')
    check.add_argument('output', type=Path)
    check.add_argument('expected')
    a = ap.parse_args()
    if a.mode == 'source':
        prepare(a.repo.resolve(), a.tree.absolute())
    elif a.mode == 'verify':
        verify(a.output.absolute(), a.expected)
    else:
        bundle(a.repo.resolve(), a.tree.resolve(), a.build.resolve(), a.header.resolve(), a.output.absolute())


if __name__ == '__main__':
    main()
