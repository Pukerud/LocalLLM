"""Foreground, owner-only storage operations. No launch, package, selection or grant writes."""
from contextlib import contextmanager, ExitStack
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import secrets
import stat
import subprocess
import time
from urllib import request
from urllib.parse import urlsplit

from localllm.hive import model_library as lib
from localllm.hive.llama_files import need
from localllm.layout import REPO

BLOCK = 2 << 20
RATE = 64 << 20


class Guard:
    """One live read-only administrator. It never receives paths, URLs, or model bytes."""
    def __init__(self, process):
        self.process = process
        self.checked = time.monotonic()

    def ask(self, message, expected=b'OK\n'):
        if message:
            self.process.stdin.write(message)
            self.process.stdin.flush()
        need(self.process.stdout.readline() == expected, 'Worker safety check refused. Check sudo and worker status. No automatic retry.')
        self.checked = time.monotonic()

    def tick(self, *, force=False):
        if force or time.monotonic() - self.checked >= 2:
            self.ask(b'?')

    def live(self):
        need(self.process.poll() is None and time.monotonic() - self.checked < 5,
             'Commit window lost. Inspect storage before retrying.')


@contextmanager
def worker_guard(model, action, selected):
    # Authorize only the fixed inspection script; the data worker never runs as root.
    command = ['/usr/bin/sudo', '-n', '--', '/usr/bin/python3', '-ISB',
               str(REPO / 'scripts/model_storage_guard.py'), model.key, action, selected]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        guard = Guard(process)
        try:
            guard.ask(b'')
            yield guard
            process.stdin.write(b'.')
            process.stdin.flush()
        finally:
            process.stdin.close()
        need(process.wait() == 0, 'Guard failed at completion. Inspect storage before retrying.')


def check_owner():
    need(os.getuid() == os.geteuid() == 1000 and Path.home() == Path('/home/user') and
         os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('NVIDIA_VISIBLE_DEVICES') == 'void',
         'Run HostLLM as the regular Hive model owner (UID 1000), not root.')


@contextmanager
def directory(folder, *, create=False):
    """Walk by directory descriptor. Do not trust a symlink, mount or caller-supplied root."""
    relative = folder.relative_to(lib.SHARE)
    need('..' not in relative.parts and lib.SHARE.resolve(strict=True) == lib.SHARE, 'Unsafe storage root.')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        fd = os.open(lib.SHARE, flags)
        stack.callback(os.close, fd)
        device = os.fstat(fd).st_dev
        for part in (None, *relative.parts):
            if part is not None:
                if create:
                    try:
                        os.mkdir(part, 0o700, dir_fd=fd)
                    except FileExistsError:
                        pass
                fd = os.open(part, flags, dir_fd=fd)
                stack.callback(os.close, fd)
            st = os.fstat(fd)
            need(st.st_uid == 1000 and not st.st_mode & 0o022 and st.st_dev == device,
                 'Foreign owner, writable directory or different storage volume.')
        yield fd


class HTTPSRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.hostname or ''
        need(url.scheme == 'https' and not url.username and not url.password and url.port in (None, 443)
             and (host in ('huggingface.co', 'hf.co') or host.endswith(('.huggingface.co', '.hf.co'))),
             'Untrusted download redirect.')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def response(asset, start):
    need(asset.source.startswith('https://huggingface.co/'), 'No direct publisher download.')
    headers = {'Accept-Encoding': 'identity', 'User-Agent': 'LocalLLM/HostLLM'}
    if start:
        headers['Range'] = f'bytes={start}-'
    opener = request.build_opener(request.ProxyHandler({}), HTTPSRedirect())
    return opener.open(request.Request(asset.source, headers=headers), timeout=20)


def transfer(asset, stream, start, guard):
    with response(asset, start) as r:
        expected = f'bytes {start}-{asset.length - 1}/{asset.length}'
        need((not start and r.status == 200) or (r.status == 206 and r.headers.get('Content-Range') == expected),
             'Publisher did not honor the exact file range. Partial retained.')
        left = asset.length - start
        need(r.headers.get('Content-Encoding', 'identity') == 'identity' and
             int(r.headers.get('Content-Length', left)) == left, 'Unexpected publisher response size or encoding.')
        started = time.monotonic()
        while left:
            before = time.monotonic()
            chunk = r.read(min(left, BLOCK))
            guard.tick()
            need(chunk, 'Short download. Select again to resume.')
            fs = os.fstatvfs(stream.fileno())
            need(fs.f_bavail * fs.f_frsize >= lib.FLOOR + len(chunk), 'Disk reserve reached. Partial retained.')
            need(stream.write(chunk) == len(chunk), 'Short write.')
            left -= len(chunk)
            time.sleep(max(0, len(chunk) / RATE - (time.monotonic() - before)))
            progress('Download', asset.length - left, asset.length, started, start)
        need(not r.read(1), 'Unexpected excess data.')
        os.fsync(stream.fileno())


def progress(label, done, total, started, start=0):
    if done == total or done // (64 << 20) != (done - BLOCK) // (64 << 20):
        rate = (done - start) / max(.001, time.monotonic() - started)
        minutes, seconds = divmod(int((total - done) / rate), 60)
        print(f'\r  {label} {done * 100 / total:5.1f}%  {lib.size(done)} / {lib.size(total)}'
              f'  {rate / (1 << 20):5.1f} MiB/s  ETA {minutes:02}:{seconds:02}   ',
              end='\n' if done == total else '', flush=True)


def checked_stamp(fd):
    info = os.fstat(fd)
    need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_uid == 1000 and
         not info.st_mode & 0o022, 'Not an exclusive model-owner file.')
    return lib.identity(info)


def prepare(asset, original, download, guard):
    path = asset.part if download else asset.path
    print('  ' + asset.path.name, flush=True)
    with directory(path.parent, create=download) as parent:
        flags = os.O_NOFOLLOW | os.O_NONBLOCK | (os.O_RDWR if download else os.O_RDONLY)
        if original is None:
            need(download, 'Missing deletion target.')
            flags |= os.O_CREAT | os.O_EXCL
        fd = os.open(path.name, flags, 0o600, dir_fd=parent)
        with os.fdopen(fd, 'r+b' if download else 'rb', buffering=0) as stream:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            first = checked_stamp(fd)
            need(original is None or original == first, 'File changed since preview.')
            if download:
                need(stat.S_IMODE(first[-1]) == 0o600 and first[2] <= asset.length, 'Invalid partial file.')
                if first[2] < asset.length:
                    stream.seek(first[2])
                    transfer(asset, stream, first[2], guard)
            before = checked_stamp(fd)
            need(before[2] == asset.length, 'Wrong length.')
            stream.seek(0)
            digest = hashlib.sha256()
            started = time.monotonic()
            if not download:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
            while block := stream.read(BLOCK):
                guard.tick()
                need(stream.tell() <= asset.length, 'Input grew during verification.')
                digest.update(block)
                if not download and stream.tell() % (64 << 20) == 0:
                    # Don't displace the serving model's cache with hundreds of GiB of verified data.
                    os.posix_fadvise(fd, stream.tell() - (64 << 20), 64 << 20, os.POSIX_FADV_DONTNEED)
                progress('SHA-256 ', stream.tell(), asset.length, started)
            need(digest.hexdigest() == asset.sha256 and checked_stamp(fd) == before,
                 f'SHA-256 or identity mismatch. Nothing published or removed; inspect {path}.')
            return before


def rename_exclusive(parent, source, dest):
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    if rename(parent, os.fsencode(source), parent, os.fsencode(dest), 1):  # RENAME_NOREPLACE
        raise OSError(ctypes.get_errno(), 'Exclusive rename failed')


def commit(checked, download, guard):
    # Validate the *whole* set before touching the first name. No globs, directory
    # deletion, recursive cleanup, overwrite or rollback on ambiguous failure.
    with ExitStack() as stack:
        rows = []
        for asset, stamp in checked:
            path = asset.part if download else asset.path
            parent = stack.enter_context(directory(path.parent))
            fd = os.open(path.name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            need(checked_stamp(fd) == stamp, 'File changed after verification.')
            if download:
                need(lib.metadata(asset.path) is None, 'Final file appeared; no overwrite.')
            else:
                need(asset.removable, 'Protected asset.')
            rows.append((asset, stamp, path, parent, fd))
        for asset, stamp, path, parent, fd in rows:
            guard.live()
            need(checked_stamp(fd) == stamp and os.path.samestat(os.fstat(parent), path.parent.lstat()) and
                 lib.identity(os.stat(path.name, dir_fd=parent, follow_symlinks=False)) == stamp,
                 'File or parent changed during commit.')
            target = asset.path.name if download else '.hostllm-delete-' + secrets.token_hex(16)
            rename_exclusive(parent, path.name, target)
            # Rename changes ctime. Pin by the still-open descriptor and check the
            # moved entry before unlinking; never unlink a raced-in replacement.
            st = os.stat(target, dir_fd=parent, follow_symlinks=False)
            need(os.path.samestat(st, os.fstat(fd)) and st.st_nlink == 1 and st.st_size == asset.length and
                 st.st_mtime_ns == stamp[3], 'Name changed during commit. Inspect storage immediately.')
            if download:
                os.fchmod(fd, asset.mode)
                os.fsync(fd)
            else:
                os.unlink(target, dir_fd=parent)
            os.fsync(parent)


@contextmanager
def prepare_locks(paths):
    """Serialize with the independent PLE, Qwen4 and V3.1 fetch/preparation commands."""
    with ExitStack() as stack:
        for path in paths:
            parent = stack.enter_context(directory(path.parent, create=True))
            fd = os.open(path.name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=parent)
            stack.callback(os.close, fd)
            checked_stamp(fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def online_stamp():
    return tuple(lib.status.stamp(p.lstat()) for p in (lib.status.H.RUN, lib.status.CURRENT, lib.switch.q4h.APPROVAL))


def review_online(model, selected):
    check_owner()
    before = online_stamp()
    with worker_guard(model, 'delete-online', selected):
        need(online_stamp() == before, 'Hive changed during review.')
    return before


def execute(item, action, selected, *, reviewed=None, online=None):
    check_owner()
    download = action == 'download'
    targets = item.missing if download else item.deletable
    need(action in ('download', 'delete') and not item.invalid and targets, 'No eligible files.')
    need(selected and (download or selected != item.model.key), 'Unknown selection or selected model protected.')
    if online is not None:
        need(not download and selected == lib.switch.q4h.PROFILE and online_stamp() == online,
             'Hive changed since online review. Review the deletion again.')
    if download:
        need(not item.model.manual, 'No automatic download for this model.')
    else:
        need(reviewed == lib.deletion_records(item.model), 'Approval or review changed. Review the deletion again.')
    with directory(lib.SHARE) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mode = 'delete-online' if online is not None else action
        with worker_guard(item.model, mode, selected) as guard, \
                prepare_locks(item.model.download_locks if download else ()):
            need(online is None or online_stamp() == online, 'Hive changed since online review.')
            need(lib.scan(item.model) == item, 'Storage changed since preview.')
            if download:
                need(all(a.source for a, _ in targets) and (lib.free_space() or 0) >= lib.FLOOR + item.remaining,
                     'No pinned source or insufficient disk space.')
            checked = []
            for i, (asset, original) in enumerate(targets, 1):
                print(f'\n  File {i} of {len(targets)}', flush=True)
                guard.tick(force=True)
                checked.append((asset, prepare(asset, original, download, guard)))
            guard.ask(b'C', b'COMMIT\n')
            fresh = lib.scan(item.model)
            need(not fresh.invalid and fresh.present == item.present and fresh.setup == item.setup and
                 fresh.missing == (tuple(checked) if download else item.missing), 'Files changed before commit.')
            if download:
                need((lib.free_space() or 0) >= lib.FLOOR, 'Insufficient disk reserve.')
            else:
                need(lib.deletion_records(item.model) == reviewed, 'Approval changed during verification.')
            commit(checked, download, guard)
    for asset, _ in checked:
        print('  ' + ('Published ' if download else 'Deleted ') + asset.path.name)
