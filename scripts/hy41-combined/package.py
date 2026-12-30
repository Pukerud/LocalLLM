"""Independently reconstruct, test and archive an inert combined build. No worker I/O."""
import argparse
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess as sp
import sys
import tempfile
import zipfile

from source import HERE, KIT, EXTRA, ROUTER, SERVER, bundle, c, host, inventory, prepare, require, sha
from dependencies import DEP_PIN

TREE = '4fe1350af1d4a4d943ae25180bc9d79bf29c1b74dbd0360924464a2a888c5a89'
TOOLS = ('compile.sh', 'source.py', 'package.py')


def archive(runtime, deps, out):
    """Private carrier only. Match the same add-only publication format as 199b3749."""
    require(inventory(c.manifest(deps)) == DEP_PIN and len(c.manifest(runtime)) == 499, 'wrong carrier contents')
    with out.open('xb') as stream, zipfile.ZipFile(stream, 'w') as z:
        for folder, source in [('runtime', runtime), ('deps310', deps)]:
            for name, pin in sorted(c.manifest(source).items()):
                path = source / name
                member = zipfile.ZipInfo(folder + '/' + name)
                member.external_attr = (stat.S_IFREG | 0o400) << 16
                member.create_system = 3
                z.writestr(member, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=3)
                require(sha(path) == pin, 'file changed while packing')
    out.chmod(0o400)
    import publish
    digest = sha(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp)
        publish.tree(out, dest)
        require(c.manifest(runtime) == c.manifest(dest / 'runtime') and
                inventory(c.manifest(dest / 'deps310')) == DEP_PIN and sha(out) == digest,
                'private archive roundtrip failed')
    print('PRIVATE_ROUNDTRIP_OK', out.stat().st_size, digest)


def package(repo, base, prior, deps, header):
    c.offline()
    require(sys.version_info[:3] == (3, 10, 12) and os.getgid() == os.getegid() == 1000 and
            inventory(c.manifest(deps)) == DEP_PIN, 'wrong build environment')
    tree, build = base / 'clean/tree', base / 'clean/build'
    output = base / 'reviewed'
    require(not output.exists() and not output.is_symlink() and base.stat().st_uid == 1000 and
            not base.stat().st_mode & 0o077, 'need an unused private destination')
    previous = host.inventory(host.PIN, prior, offline_copy=True)
    require(previous['build_tools'] == host.tools(True) and previous['sources'] == bundle.INPUTS and
            previous['external_python'] == bundle.python_deps() and
            all(previous[k] == v for k, v in json.loads(json.dumps(c.recipe())).items()), 'different control')
    tools = {name: sha(HERE / name) for name in TOOLS}
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        root = Path(tmp)
        source = prepare(repo, root / 'verify')
        require(inventory(source) == TREE and source == c.manifest(tree), 'unreviewed native or browser source')
        require(bundle.audit_build(tree, build) == previous['abi'], 'ABI or target changed')
        print('COMBINED_ELF_AND_CLI_OK: SM86 only, no PTX, previous ABI', flush=True)
        stage = root / 'candidate'
        shutil.copytree(prior, stage, copy_function=shutil.copyfile)
        for name, src in [('strata-hy4', build / 'strata-hy4'), (SERVER, tree / SERVER)]:
            shutil.copyfile(src, stage / name)
        (stage / 'strata-hy4').chmod(0o400)
        c.tokenizer(stage, header, root / 'tokens')
        require(c.manifest(root / 'tokens') == c.manifest(stage / 'tokenizer') == bundle.TOKENS,
                'different template or tokenizer')
        from serve import server
        args = c.recipe()['native_args'][1:]
        config = dict(arch='hy4-flash', backend='cuda', parallel=2, drafting='off', session_cache_dir='off', args=args)
        require(Path(server.__file__).resolve() == stage / SERVER and server.engine_args(config, announce=False) == args,
                'different native arguments')
        files = c.manifest(stage)
        require(files.pop('offline.json') == host.PIN and files[SERVER] == ROUTER and
                files['strata-hy4'] == sha(build / 'strata-hy4') != host.NATIVE and
                files == {**previous['files'], SERVER: ROUTER, 'strata-hy4': files['strata-hy4']}, 'payload delta')
        saved = dict(previous, files=files, combined={'source': TREE, 'inputs': EXTRA, 'tools': tools, 'prior': host.PIN})
        pinfile = stage / 'offline.json'
        pinfile.write_text(json.dumps(saved, indent=2, sort_keys=True) + '\n')
        pin = sha(pinfile)
        tests = c.ROOT / 'tests'
        for test, params in [('hy41_combined.py', ['protocol', tree, header]),
                             ('hy41_combined.py', ['http', tree, header, '--packaged', stage]),
                             ('hy41_strata_guard.py', [tree])]:
            sp.run([sys.executable, '-Bu', tests / test, *params], check=True, timeout=180)
        require(c.manifest(stage) == {**files, 'offline.json': pin} and c.manifest(tree) == source and
                all(sha(HERE / k) == v for k, v in tools.items()) and
                host.inventory(host.PIN, prior, offline_copy=True) == previous, 'check inputs changed')
        archive(stage, deps, base / f'hy41-strata-{pin[:8]}.zip')
        require(not output.exists() and not output.is_symlink(), 'destination taken')
        stage.rename(output)
    print('COMBINED_INACTIVE_ONLY', pin, files['strata-hy4'], (output / 'strata-hy4').stat().st_size)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('repo', 'base', 'prior', 'deps', 'header'):
        parser.add_argument(arg, type=lambda s: Path(s).resolve(strict=True))
    package(**vars(parser.parse_args()))
