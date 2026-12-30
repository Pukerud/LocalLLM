"""Freeze one locally built engine in a private, non-executable test package.

python3.10 -Bu freeze.py CLEAN NATIVE_SHA256 TUNED_PAYLOAD DEPS GGUF_HEADER
No installation, permission, GPU or worker I/O. Use build.py's output and hash.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

from build import HERE, INPUTS, LIBRARIES, TREE, bundle, c, inventory, require, sha, tuned
from dependencies import DEP_PIN
# Reuse just the private archive writer/roundtrip, not its source overlays.
sys.path.insert(0, str(HERE.parent / 'hy41-combined'))
from package import archive


def freeze(clean, digest, prior, deps, header):
    c.offline()
    base, tree, build = clean.parent, clean / 'tree', clean / 'build'
    out = base / 'offline'
    require(not out.exists() and not out.is_symlink() and base.stat().st_uid == 1000 and
            not base.stat().st_mode & 0o077, 'need fresh private destination')
    previous = tuned.inventory(tuned.PIN, prior, offline_copy=True)
    require(inventory(c.manifest(tree)) == TREE and inventory(c.manifest(deps)) == DEP_PIN and
            previous['external_python'] == bundle.python_deps() and
            all(previous[k] == v for k, v in json.loads(json.dumps(c.recipe())).items()) and
            all(sha(HERE.parent / f) == pin for f, pin in INPUTS.items()), 'unexpected build inputs')
    exe = build / 'strata-hy4'
    require(sha(build / 'control') == tuned.NATIVE != digest == sha(exe) and not exe.is_symlink() and
            exe.stat().st_uid == 1000 and all(previous['abi'][k] == v for k, v in bundle.audit_elf(exe).items()) and
            'Sampler::pick_draw(' in sp.check_output(['nm', '-C', exe], text=True), 'wrong engine or ABI')
    lib = Path(os.environ['CUDA_HOME']) / 'lib64'
    require(all(sha(lib / f) == pin for f, pin in bundle.CUDA_PINS.items()), 'wrong CUDA libraries')
    env = dict(CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void', LD_LIBRARY_PATH=str(lib), PATH='/usr/bin:/bin')
    require(sp.check_output([exe, '--version'], env=env, timeout=8).strip() == b'strata-hy4 0.1.97' and
            b'--vision-shard' in sp.check_output([exe, '--help'], env=env, stderr=sp.STDOUT, timeout=8), 'CLI failed')
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        stage = Path(tmp) / 'runtime'
        shutil.copytree(prior, stage, copy_function=shutil.copyfile)
        shutil.copyfile(exe, stage / 'strata-hy4')
        (stage / 'strata-hy4').chmod(0o400)
        files = c.manifest(stage)
        require(files.pop('offline.json') == tuned.PIN and files == {**previous['files'], 'strata-hy4': digest} and
                c.manifest(stage / 'tokenizer') == bundle.TOKENS, 'only the engine may change')
        desc = dict(source=TREE, prior=tuned.PIN, inputs=INPUTS, link_inputs=LIBRARIES,
                    tools={name: sha(HERE / name) for name in ('build.py', 'freeze.py')})
        info = stage / 'offline.json'
        info.write_text(json.dumps(dict(previous, files=files, native_decode=desc), indent=2, sort_keys=True) + '\n')
        pin = sha(info)
        sp.run([sys.executable, '-Bu', c.ROOT / 'tests/hy41_native.py', clean, stage, header], timeout=165, check=True)
        require(c.manifest(stage) == {**files, 'offline.json': pin} and not out.exists() and not out.is_symlink(),
                'stage changed')
        archive(stage, deps, base / f'hy41-strata-{pin[:8]}.zip')
        stage.rename(out)
    print('PRIVATE_NATIVE_ONLY', pin, digest, '497 other payload files unchanged')


if __name__ == '__main__':
    clean, digest, prior, deps, header = sys.argv[1:]
    freeze(Path(clean).resolve(strict=True), digest, *(Path(s).resolve(strict=True) for s in (prior, deps, header)))
