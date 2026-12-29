"""Private, inert transfer artifact. Never publish the archive or install from an unverified tree.

GPU-hidden UID1000 only. Both the archive pin and offline.json pin must come
from the separate build host. This does not run or install the bundled code.
"""
import argparse
from pathlib import Path
import stat
import tempfile
import zipfile

import bundle
import candidate as c
from dependencies import DEP_PIN, inventory


def check(runtime, deps, pin):
    bundle.verify(runtime, pin)
    files = c.manifest(deps)
    c.require(len(files) == 192 and inventory(files) == DEP_PIN, 'wrong private dependencies')


def pack(runtime, deps, pin, out):
    check(runtime, deps, pin)
    with out.open('xb') as stream, zipfile.ZipFile(stream, 'w') as z:
        for base, root in [('runtime', runtime), ('deps310', deps)]:
            for name, expected in sorted(c.manifest(root).items()):
                path = root / name
                item = zipfile.ZipInfo(base + '/' + name)
                item.external_attr = (stat.S_IFREG | 0o400) << 16
                item.create_system = 3
                z.writestr(item, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=3)
                c.require(c.sha(path) == expected, 'changed during packing')
    out.chmod(0o400)
    print('PRIVATE_TRANSFER', out.stat().st_size, c.sha(out))


def unpack(archive, digest, pin, out):
    c.require(not out.exists() and not out.is_symlink() and not archive.is_symlink() and
              archive.is_file() and archive.stat().st_size < 200 << 20 and c.sha(archive) == digest,
              'missing fresh destination or untrusted archive')
    with tempfile.TemporaryDirectory(dir=out.parent) as d:
        root = Path(d) / 'review'
        size = 0
        with zipfile.ZipFile(archive) as z:
            c.require(len(z.infolist()) == 691, 'wrong number of entries')
            for item in z.infolist():
                path = Path(item.filename)
                size += item.file_size
                c.require(path.parts and path.parts[0] in ('runtime', 'deps310') and '..' not in path.parts and
                          path.as_posix() == item.filename and item.external_attr >> 16 == stat.S_IFREG | 0o400 and
                          item.compress_type == zipfile.ZIP_DEFLATED and size < 180 << 20, 'unexpected member')
                dest = root / path
                dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                with dest.open('xb') as f:
                    f.write(z.read(item))
                dest.chmod(0o400)
        check(root / 'runtime', root / 'deps310', pin)
        c.require(c.sha(archive) == digest and not out.exists() and not out.is_symlink(), 'mutation or collision')
        root.rename(out)
    print('INACTIVE_TRANSFER_OK 691 files including inventory; no install or launch')


if __name__ == '__main__':
    c.offline()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('pack', 'unpack'))
    p.add_argument('source', type=Path)
    p.add_argument('deps_or_digest')
    p.add_argument('inventory_digest')
    p.add_argument('destination', type=Path)
    a = p.parse_args()
    if a.action == 'pack':
        pack(a.source.absolute(), Path(a.deps_or_digest).absolute(), a.inventory_digest, a.destination.absolute())
    else:
        unpack(a.source.absolute(), a.deps_or_digest, a.inventory_digest, a.destination.absolute())
