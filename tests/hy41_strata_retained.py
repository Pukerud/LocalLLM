"""Offline five-release test. Read sealed packages; mutate only disposable CPU copies."""
import argparse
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
import hive_service as service
import seal


def check(args, scratch):
    retained = []
    require([pin[:8] for _, pin in seal.RETAINED] == ['4a784b40', '1f1905f4', 'd412d005', 'da6b2001'] and
            service.PIN == seal.host_review.PIN and service.PIN.startswith('199b3749'), 'wrong release roles')
    seal.check_payload(service.PIN, args.tuned, args.deps, args.cuda)
    for (root, pin), source in zip(seal.RETAINED, (args.original, args.asynchronous, args.combined, args.native),
                                   strict=True):
        require(m.c.sha(source / 'offline.json') == pin, 'wrong retained input')
        home = scratch / root.name
        for name, src in (('runtime', source), ('deps310', args.deps)):
            dest = home / name
            shutil.copytree(src, dest, symlinks=True)
            for p in dest.rglob('*'):
                require(not p.is_symlink(), 'unexpected fixture link')
                if p.is_file():
                    p.chmod(0o555 if p == home / 'runtime/strata-hy4' else 0o444)
        retained.append((home, pin))

    def file(path, uid):
        require(uid == 0, 'missing root ownership requirement')
        return m.files.checked_file(path, 1000)

    def directory(path):
        m.need(path.is_dir() and path.resolve() == path, 'bad fixture directory')

    tuned = scratch / seal.HOME.name
    for name in ('runtime', 'deps310'):
        (tuned / name).mkdir(parents=True)
    with refused():
        seal.root_dir(tuned)  # a real user-owned directory must never qualify

    # Substitute only the owner, interpreter and library paths. Keep real metadata,
    # manifests, file counts, hashes, permissions, and rejection of linked files.
    with ExitStack() as stack:
        for name, value in (('HOME', tuned), ('RETAINED', retained), ('root_dir', directory), ('checked_file', file),
                            ('PYTHON', Path(sys.executable).resolve()), ('CUDA', args.cuda)):
            stack.enter_context(patch.object(seal, name, value))
        seal.host_review.compare(retained[1][0], args.tuned)
        seal.check_retained()
        first = seal.retained_stamp()
        require(first == seal.retained_stamp() and len(seal.installation_ids()) == 15, 'unstable retained seal')
        with patch.object(seal, 'RETAINED', retained[:-1]), refused():
            seal.retained_stamp()  # old four-installation layout cannot qualify
        (tuned / 'normal-hive.json').touch()
        require(first == seal.retained_stamp(), 'grant creation invalidated physical identity')
        for root, _ in retained:
            with patch.object(seal, 'HOME', root), refused():
                seal.retained_stamp()
            real = Path.lstat
            with patch.object(Path, 'lstat', lambda p: real(tuned if p == root else p)), refused():
                seal.retained_stamp()  # model a bind alias with a different name
            with patch.object(seal, 'HOME', scratch / 'missing'), refused():
                seal.retained_stamp()
            empty = root / 'runtime/extra'
            empty.mkdir()
            with refused():
                seal.retained_stamp()
            empty.rmdir()
            empty.symlink_to(tuned, target_is_directory=True)
            with refused():
                seal.retained_stamp()
            empty.unlink()
            extra = root / 'normal-hive.json'
            extra.touch()
            with refused():
                seal.retained_stamp()
            extra.unlink()
            native = root / 'runtime/strata-hy4'
            native.chmod(0o755)
            with refused():
                seal.retained_stamp()
            native.chmod(0o555)
        require(seal.retained_stamp() != first, 'metadata replacement went unnoticed')
        targets = [root / 'runtime/strata-hy4' for root, _ in retained]
        for candidate, _ in retained[-2:]:
            targets.extend((candidate / 'runtime/offline.json', candidate / 'runtime/terminal/serve/server.py',
                            next(p for p in (candidate / 'deps310').rglob('*') if p.is_file())))
        for path in targets:
            mode = path.stat().st_mode & 0o777
            before = seal.retained_stamp()
            path.chmod(0o600)
            with path.open('r+b') as f:
                byte = f.read(1)
                f.seek(0)
                f.write(bytes([byte[0] ^ 1]))
            path.chmod(mode)
            require(seal.retained_stamp() != before, 'changed bytes left identical stamp')
            with refused():
                seal.check_retained()
            path.chmod(0o600)
            with path.open('r+b') as f:
                f.write(byte)
            path.chmod(mode)
        seal.check_retained()
        for candidate, pin in retained:
            try:
                seal.check_payload(pin, candidate / 'runtime', candidate / 'deps310', args.cuda)
            except RuntimeError as error:
                require(str(error) == 'not the reviewed host inventory', 'unexpected inventory rejection')
            else:
                raise RuntimeError('inactive package admitted as tuned')
    print('RETAINED_OK: five real inventories; metadata, conflicts, router, binary, dependency and role refusals')


if __name__ == '__main__':
    m.c.offline()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original', 'asynchronous', 'tuned', 'combined', 'native', 'deps', 'cuda'):
        parser.add_argument(name, type=Path)
    with tempfile.TemporaryDirectory() as temp:
        check(parser.parse_args(), Path(temp))
