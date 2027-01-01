"""Offline Ajax CUDA runtime inventory and single-use descriptor copy primitives.

No SSH, system paths, unpickling, extraction, privilege changes, launches or grants.
The package administrator supplies a trusted manifest digest, an empty private
stage, the separately verified local CUDA file map and the foreground watch.
Only the unprivileged owner receives the data stream and writes/reads bytes.
"""
import hashlib
import json
import os
from pathlib import Path
import select
import socket
import stat
import time

BLOCK = 1 << 20
LIMIT = 64 << 20
MAX_PLAN = 20 << 20
MAX_BYTES = 10 << 30
TOP = {'app', 'router', 'python', 'odysseus', 'jeff', 'browsers', 'bwrap', 'agent-browser', 'hosts', 'passwd', 'group'}
MODES = {'dir': 0o755, 'file': 0o444, 'exec': 0o555}


def require(ok):
    if not ok:
        raise ValueError('Unexpected Ajax package data or handoff')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def transfer(source, size, *, output=None, throttle=None):
    h = hashlib.sha256()
    while size:
        block = source.read(min(size, BLOCK))
        require(block and len(block) <= size)
        if throttle:
            throttle(len(block))
        if output is not None:
            require(output.write(block) == len(block))
        h.update(block)
        size -= len(block)
    return h.hexdigest()


class Throttle:
    def __init__(self):
        self.start = time.monotonic()

    def __call__(self, count):
        self.start = max(time.monotonic(), self.start + count / LIMIT)
        time.sleep(max(0, self.start - time.monotonic()))


def describe(root):
    """Offline, from a fresh pinned build. Directory sizes vary across filesystems."""
    rows = []
    for p in sorted(root.rglob('*')):
        s = p.lstat()
        name = str(p.relative_to(root))
        if p.is_symlink():
            require(p.resolve(strict=True).is_relative_to(root))
            rows.append([name, 'link', s.st_size, os.readlink(p)])
        elif p.is_dir():
            rows.append([name, 'dir', 0, ''])
        else:
            require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and not s.st_mode & 0o6000)
            with p.open('rb') as f:
                tag = transfer(f, s.st_size)
                require(not f.read(1))
            rows.append([name, 'exec' if s.st_mode & 0o111 else 'file', s.st_size, tag])
    raw = json.dumps(rows, separators=(',', ':')).encode('ascii')
    plan(raw, digest(raw))
    return raw


def plan(raw, pin):
    # Check bytes *before* decoding paths. No symlink may be used as a parent.
    require(len(raw) <= MAX_PLAN and digest(raw) == pin)
    entries = {}
    total = 0
    for name, kind, size, tag in json.loads(raw):
        p = Path(name)
        require(p.parts and not p.is_absolute() and '..' not in p.parts and str(p) == name and '\0' not in name
                and p not in entries and p.parts[0] in TOP and '__pycache__' not in p.parts and p.suffix != '.pyc'
                and (len(p.parts) == 1 or entries[p.parent][0] == 'dir') and type(size) is int and 0 <= size <= 1 << 30)
        if kind == 'link':
            require(tag and not Path(tag).is_absolute() and '\0' not in tag and len(os.fsencode(tag)) == size)
            depth = len(p.parts) - 1
            for part in Path(tag).parts:
                depth += -1 if part == '..' else 1
                require(depth >= 0)
        elif kind == 'dir':
            require(not size and tag == '')
        else:
            require(kind in ('file', 'exec') and len(tag) == 64 and bytes.fromhex(tag).hex() == tag)
            total += size
        entries[p] = kind, size, tag
    require(total <= MAX_BYTES and {p.parts[0] for p in entries} == TOP)
    return entries


def with_engine(entries, engine):
    result = dict(entries)
    result[Path('cuda')] = ('dir', 0, '')
    for name, (size, pin) in engine.items():
        require(name not in ('', '.', '..') and Path(name).name == name and 0 < size <= 128 << 20
                and len(pin) == 64 and bytes.fromhex(pin).hex() == pin)
        result[Path('cuda') / name] = ('exec' if name == 'llama-server' else 'file', size, pin)
    return result


def serve(root, entries, stream):
    """Send only the verified regular files in manifest order; never transmit local engine files."""
    for p, (kind, size, pin) in entries.items():
        if kind in ('file', 'exec'):
            require(p.parts[0] in TOP and (root / p).resolve(strict=True) == root / p)
            with (root / p).open('rb') as f:
                require(transfer(f, size, output=stream) == pin and not f.read(1))


def write_one(channel, source, size, pin, throttle):
    # A single fresh write-only descriptor. Never ask the administrator to open
    # a path supplied by the data process or to chown a user-controlled tree.
    msg, fds, flags, _ = socket.recv_fds(channel, 1, 1)
    require(msg == b'F' and len(fds) == 1 and not flags & socket.MSG_CTRUNC)
    with os.fdopen(fds[0], 'wb') as out:
        s = os.fstat(out.fileno())
        require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1 and s.st_size == 0)
        require(transfer(source, size, output=out, throttle=throttle) == pin)
        out.flush()
        os.fsync(out.fileno())
    channel.sendall(b'.')


def receive(channel, stream, entries, engine):
    """GPU-hidden UID 1000 data path; engine is an independently sealed local source."""
    throttle = Throttle()
    for p, (kind, size, tag) in entries.items():
        if kind in ('file', 'exec'):
            if p.parts[0] == 'cuda':
                with (engine / p.name).open('rb') as f:
                    write_one(channel, f, size, tag, throttle)
                    require(not f.read(1))
            else:
                write_one(channel, stream, size, tag, throttle)
    require(not stream.read(1))
    channel.sendall(b'V')


def sync_dir(p):
    fd = os.open(p, os.O_NOFOLLOW | os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def assemble(root, entries, channel, tick):
    """Exclusive creation under a trusted private parent. Leave partial state on failure."""
    def ack(expected):
        until = time.monotonic() + 60
        while not select.select([channel], [], [], .35)[0]:
            tick()
            require(time.monotonic() < until)
        require(channel.recv(1) == expected)

    root.mkdir(mode=0o700)
    dirs = [root]
    for path, (kind, _, tag) in entries.items():
        tick()
        p = root / path
        if kind == 'dir':
            p.mkdir(mode=0o700)
            dirs.append(p)
        elif kind == 'link':
            p.symlink_to(tag)
        else:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o400)
            try:
                os.fchmod(fd, MODES[kind])
                require(socket.send_fds(channel, [b'F'], [fd]) == 1)
            finally:
                os.close(fd)
            ack(b'.')
    ack(b'V')
    for d in reversed(dirs):
        tick()
        d.chmod(MODES['dir'])
        sync_dir(d)


def fingerprint(root, entries, *, uid, full, tick):
    """Reproduce ajax_profile.tree using measured metadata and either pins or fresh reads."""
    result = hashlib.sha256()
    throttle = Throttle()
    found = set()
    for p in sorted(root.rglob('*')):
        tick()
        rel = p.relative_to(root)
        require(rel in entries)
        found.add(rel)
        kind, size, tag = entries[rel]
        st = p.lstat()
        require(st.st_uid == uid)
        if kind == 'link':
            require(p.is_symlink() and os.readlink(p) == tag and st.st_size == size
                    and p.resolve(strict=True).is_relative_to(root))
        else:
            require(stat.S_IMODE(st.st_mode) == MODES[kind])
            if kind == 'dir':
                require(stat.S_ISDIR(st.st_mode))
            else:
                require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size == size)
                if full:
                    with p.open('rb') as f:
                        require(transfer(f, size, throttle=throttle) == tag and not f.read(1))
        result.update(json.dumps([str(rel), st.st_mode, st.st_size, tag]).encode() + b'\n')
    require(found == entries.keys())
    return result.hexdigest()
