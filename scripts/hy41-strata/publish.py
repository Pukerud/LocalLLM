"""Add-only inactive publication for one reviewed private archive. No CLI.

Separate, explicitly approved administrative step before preflight. No changes
to the worker checkout, selector, model files, service, config or permissions to
launch. A failure leaves its private staging directory for manual inspection.
"""
import ctypes
import json
import os
from pathlib import Path
import stat
import subprocess as sp
import tempfile
import zipfile

import backoff as b
import commission as m
import host_review
import joint_review
import seal

PREVIOUS_PIN = '4a784b40b78b488e8ee00b11556e6b5d8f17505d7ca3f313f47160aace31a42a'
PIN = joint_review.PIN
CARRIER = '45cbeef59a490587b40f930168ed07025bdc78d9fad558bf86050bebc9a9c1ae'
BYTES = 81740027


def predecessors():
    m.c.offline()
    for root, expected in ((seal.PREVIOUS, PREVIOUS_PIN), (seal.ASYNC, host_review.CONTROL),
                           (seal.TUNED, host_review.PIN)):
        files = m.c.manifest(root / 'runtime')
        m.need(files.pop('offline.json', None) == expected and len(files) == 498 and
               json.loads((root / 'runtime/offline.json').read_bytes())['files'] == files and
               m.inventory(m.c.manifest(root / 'deps310')) == m.DEP_PIN, 'unexpected previous release')


def tree(verified, dest):
    """Copy only from the already authenticated, immutable root-owned archive.

    Do not honor symlinks, file ownership, permissions, paths or hooks from
    archives. Before rechecking the copied tree even the engine is non-executable.
    """
    written = 0
    with zipfile.ZipFile(verified) as z:
        m.need(len(z.infolist()) == 691, 'wrong number of members')
        for member in z.infolist():
            rel = Path(member.filename)
            written += member.file_size
            m.need(len(rel.parts) > 1 and rel.parts[0] in ('runtime', 'deps310') and '..' not in rel.parts and
                   rel.as_posix() == member.filename and member.external_attr >> 16 == (stat.S_IFREG | 0o400) and
                   member.compress_type == zipfile.ZIP_DEFLATED and written < 180 << 20, 'unsafe member')
            target = dest / rel
            target.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            with target.open('xb') as f:
                f.write(z.read(member))
                f.flush()
                os.fchmod(f.fileno(), 0o444)
    for path in dest.rglob('*'):
        if path.is_dir():
            path.chmod(0o755)


def as_owner(code, *args, output=sp.DEVNULL):
    env = dict(PATH='/usr/bin:/bin', HOME='/home/user', USER='user', LOGNAME='user',
               CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void')
    prefix = 'import sys;sys.path.insert(0,sys.argv[1]);import seal;from candidate import sha,require;from pathlib import Path;'
    sp.run(['/usr/bin/nice', '-n', '19', '/usr/bin/ionice', '-c', '3', seal.PYTHON, '-ISB', '-c', prefix + code,
            m.c.HERE, *args], user=1000, group=1000, extra_groups=[], cwd=m.c.ROOT, env=env, check=True,
           timeout=60, stdin=sp.DEVNULL, stdout=output)


def no_replace(source, target):
    """Linux RENAME_NOREPLACE: even an empty directory must survive a race."""
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    if rename(-100, os.fsencode(source), -100, os.fsencode(target), 1):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def stock_for_publication(controller_sha256, *, installed=False):
    """Locked GSQ with a running stock miner. No endpoint or commissioning peer."""
    b.empty()
    proof = b.running()
    previous = seal.previous_stamp(), seal.async_stamp(), seal.tuned_stamp()
    disk = os.statvfs('/var/lib')
    m.need(proof['policies'] == controller_sha256 and all(len(v) == 695 for v in previous) and
           m.S.flight_sheet_current() and
           m.L.present(seal.HOME) == installed and disk.f_bavail * disk.f_frsize >= 129 << 30 and
           b.entry.ADDRESS[1:] not in Path('/proc/net/unix').read_bytes(), 'not an exclusive inactive publication')
    b.empty()
    return proof, previous


def inactive(archive, controller_sha256):
    m.need(os.getuid() == os.geteuid() == 0 and os.uname().nodename == 'OctaSpace-WorkerFifteen' and
           m.c.ROOT == Path('/home/user/LocalLLM') and m.inventory(m.policy_hashes()) == controller_sha256 and
           archive.parent.parent == Path('/home/user/.local/share') and
           archive.parent.name.startswith(f'hy41-strata-inactive-{PIN[:8]}-') and
           archive.name == f'hy41-strata-{PIN[:8]}.zip' and seal.fixed.TRIAL_ONLY and
           seal.ASYNC == seal.PREVIOUS.with_name(seal.PREVIOUS.name + '-' + host_review.CONTROL[:8]) and
           seal.TUNED == seal.PREVIOUS.with_name(seal.PREVIOUS.name + '-' + host_review.PIN[:8]) and
           seal.HOME == seal.PREVIOUS.with_name(seal.PREVIOUS.name + '-' + PIN[:8]) and
           len({seal.PREVIOUS, seal.ASYNC, seal.TUNED, seal.HOME}) == 4, 'unreviewed publication')
    m.Q.require_miner_environment()
    with m.Q.selector_reservation():
        baseline = stock_for_publication(controller_sha256)
        def idle():
            m.need(stock_for_publication(controller_sha256) == baseline,
                   'publication requires the original locked selection and live runner')
        as_owner('import publish;publish.predecessors()')
        idle()
        for ancestor in seal.HOME.parents:
            seal.root_dir(ancestor)
        st = m.files.checked_file(archive, 1000, private=True)
        m.need(st.st_size == BYTES and stat.S_IMODE(st.st_mode) == 0o400, 'wrong transfer size or mode')
        work = Path(tempfile.mkdtemp(prefix='.hy41-strata-', dir=seal.HOME.parent))
        seal.root_dir(work)
        # The root process never opens an operator-controlled archive for reading.
        # Capture exactly the allowed bytes; hash the private copy as UID1000.
        private = work / 'transfer.zip'
        with private.open('xb') as f:
            as_owner('sys.stdout.buffer.write(Path(sys.argv[2]).open("rb").read(int(sys.argv[3])+1))',
                     archive, str(BYTES), output=f)
        m.need(private.stat().st_size == BYTES, 'incomplete private copy')
        private.chmod(0o444)
        os.chown(work, 0, 1000)
        work.chmod(0o710)
        as_owner('require(sha(Path(sys.argv[2]))==sys.argv[3],"transport bytes differ")', private, CARRIER)
        idle()
        dest = work / 'candidate'
        dest.mkdir(mode=0o700)
        tree(private, dest)
        # No grant. Only the model group can traverse the private runtime subtrees.
        dest.chmod(0o755)
        for base in (dest / 'runtime', dest / 'deps310'):
            os.chown(base, 0, 1000)
            base.chmod(0o750)
        as_owner('d=Path(sys.argv[2]);seal.check_payload(sys.argv[3],d/"runtime",d/"deps310",seal.CUDA);'
                 'seal.joint_review.compare(seal.ASYNC,seal.TUNED,d/"runtime")', dest, PIN)
        idle()
        private.unlink()  # Only this new administrator-owned copy, not the original transfer.
        (dest / 'runtime/strata-hy4').chmod(0o555)
        no_replace(dest, seal.HOME)
        work.rmdir()
        m.need(len(seal.release_stamp()) == 695 and stock_for_publication(controller_sha256, installed=True) == baseline,
               'check post-publication operator state')
