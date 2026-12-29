"""Offline CPython 3.10.12 dependency staging. No pip, network or package hooks.

Supply the four pinned upstream Linux wheels in one private directory. The output
is an isolated directory for the UID1000 commissioning frontend, not a venv or an
installation. Do not add it to the supervisor's sys.path.
"""
import argparse
import hashlib
import json
from pathlib import Path
import stat
import tempfile
import zipfile

from candidate import manifest, offline, require, sha

DEP_PIN = 'eb4abf2932d8e0cd2e16a9a6a98ca0ae19af8c59bcc93eb4c7455f0ddc04ed3d'
TAG = 'cp310-cp310-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl'
WHEELS = {
    'jinja2-3.1.6-py3-none-any.whl': '85ece4451f492d0c13c5dd7c13a64681a86afae63a5f347908daf103ce6d2f67',
    'markupsafe-3.0.3-' + TAG: 'f42d0984e947b8adf7dd6dde396e720934d12c506ce84eea8476409563607591',
    'regex-2026.9.10-' + TAG: 'c3d95d7d9538b5b726dd6fcd7b6117a71e6565202f6d64f5845fb4d8f203f533',
    'pillow-12.3.0-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl':
        'f0606c8bf2cdefea14a43530f7657cbbb7ecf1c4222512492ef4a4434a9501ec',
}


def inventory(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode('ascii')).hexdigest()


def stage(wheels, output):
    offline()
    require(not output.exists() and not output.is_symlink(), 'fresh directory required')
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / 'packages'
        dest.mkdir(mode=0o700)
        for name, expected in WHEELS.items():
            source = wheels / name
            require(not source.is_symlink() and source.is_file() and source.stat().st_size < 20 << 20 and
                    sha(source) == expected, 'unverified wheel: ' + name)
            with zipfile.ZipFile(source) as z:
                for item in z.infolist():
                    path = Path(item.filename)
                    require(not path.is_absolute() and '..' not in path.parts and path.suffix != '.pth' and
                            not stat.S_ISLNK(item.external_attr >> 16), 'unexpected wheel entry')
                    if item.is_dir():
                        continue
                    f = dest / path
                    f.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    with f.open('xb') as stream:
                        stream.write(z.read(item))
            require(sha(source) == expected, 'wheel changed during staging')
        files = manifest(dest)
        require(inventory(files) == DEP_PIN and len(files) == 192, 'private CPython inventory differs')
        require(not output.exists() and not output.is_symlink(), 'destination collision')
        dest.rename(output)
    print('PRIVATE_DEPS_OK', len(files), inventory(files))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('wheels', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    stage(args.wheels, args.output.absolute())
