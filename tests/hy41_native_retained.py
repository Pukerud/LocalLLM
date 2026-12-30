"""GPU-hidden installation rehearsal on copies of all five real inventories."""
from contextlib import ExitStack
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

from hy41_strata_dual import KIT, require
from hy41_strata_guard import refused
sys.path.insert(0, str(KIT))
import commission as m
import native_review as new
import seal


def check(temp, sources, deps, cuda):
    def copy(home, src):
        for name, path in [('runtime', src), ('deps310', deps)]:
            folder = home / name
            shutil.copytree(path, folder, symlinks=True)
            for p in folder.rglob('*'):
                require(not p.is_symlink(), 'unexpected link in fixture')
                if p.is_file():
                    p.chmod(0o555 if p == home / 'runtime/strata-hy4' else 0o444)

    def file(p, uid):
        require(uid == 0, 'missing production root check')
        return m.files.checked_file(p, 1000)

    def folder(p):
        m.need(p.is_dir() and p.resolve() == p, 'untrusted test folder')

    homes = [(temp / root.name, pin) for root, pin in seal.RETAINED]
    require([v[:8] for _, v in homes] == ['4a784b40', '1f1905f4', '199b3749', 'd412d005'], 'wrong retained pins')
    for (root, pin), path in zip(homes, sources[:-1], strict=True):
        require(m.c.sha(path / 'offline.json') == pin, 'wrong predecessor')
        copy(root, path)
    with refused():
        seal.root_dir(temp)
    dest = temp / seal.HOME.name
    payload = dest / 'runtime'
    with ExitStack() as scope:
        for key, val in dict(HOME=dest, PAYLOAD=payload, DEPENDENCIES=dest/'deps310', NATIVE=payload/'strata-hy4',
                             RETAINED=homes, root_dir=folder, checked_file=file, CUDA=cuda,
                             PYTHON=Path(sys.executable).resolve()).items():
            scope.enter_context(patch.object(seal, key, val))
        before = seal.retained_stamp(installed=False)
        stamp = lambda: seal.retained_stamp(installed=True)
        with refused():
            stamp()
        copy(dest, sources[-1])
        require(stamp() == before and len(seal.release_stamp()) == 695, 'publication changed a release')
        new.compare(homes[1][0], homes[2][0], payload)
        seal.check_payload(new.PIN, payload, dest/'deps310', cuda)
        seal.check_retained()
        for home, _ in homes:
            with patch.object(seal, 'HOME', home), refused():
                stamp()
            real = Path.lstat
            with patch.object(Path, 'lstat', lambda p: real(dest if p == home else p)), refused():
                stamp()
        for home, _ in [*homes, (dest, new.PIN)]:
            current = home == dest
            guard = seal.release_stamp if current else stamp
            for rel in ('normal-hive.json', 'hive-commissioning.json'):
                extra = home / rel
                extra.touch()
                with refused():
                    guard()
                extra.unlink()
            extra = home / 'runtime/extra'
            extra.mkdir()
            with refused():
                guard()
            extra.rmdir()
            extra.symlink_to(dest, target_is_directory=True)
            with refused():
                guard()
            extra.unlink()
            for target in (home/'runtime/strata-hy4', home/'runtime/terminal/serve/server.py',
                           next(x for x in (home/'deps310').rglob('*') if x.is_file())):
                prior = guard()
                mode = target.stat().st_mode & 0o777
                target.chmod(0o600)
                with refused():
                    guard()
                with target.open('r+b') as f:
                    byte = f.read(1)
                    f.seek(0)
                    f.write(bytes([byte[0] ^ 1]))
                target.chmod(mode)
                require(guard() != prior, 'stamp missed drift')
                with refused():
                    if current:
                        seal.check_payload(new.PIN, payload, dest/'deps310', cuda)
                    else:
                        seal.check_retained()
                target.chmod(0o600)
                with target.open('r+b') as f:
                    f.write(byte)
                target.chmod(mode)
        seal.check_retained()
        seal.check_payload(new.PIN, payload, dest/'deps310', cuda)
    print('NATIVE_RETAINED_OK: five inventories, 15 roots, no alias, extra authority or binary/router/dependency drift')


if __name__ == '__main__':
    m.c.offline()
    *sources, deps, cuda = (Path(x).resolve(strict=True) for x in sys.argv[1:])
    with tempfile.TemporaryDirectory() as root:
        check(Path(root), sources, deps, cuda)
