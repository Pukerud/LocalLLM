"""Foreground HostLLM [29] intake beside idle stock [25]. No miner or grant operations.

Installed separately from both sealed consoles. The administrator only inspects
and locks. One low-priority UID1000 child owns HTTPS, staging, SHA-256 and rename.
"""
from contextlib import contextmanager, redirect_stdout
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import select
import signal
import socket
import stat
import struct
import subprocess
import sys
import time
from urllib.error import HTTPError

ENTRY = Path('/opt/hostllm-ajax-fetch1')
SIDE = Path('/opt/hostllm-ajax1')
MANIFEST = '33a736e80117a4123fe7f2615891fcae7a86c3f2eb0eff121bdcfe6f70135a90'
PYTHON = '/usr/bin/python3.10'
POLL = 0.45
LIMIT = 1800


def trusted_sources():
    """Do not import an unverified overlay to decide whether it was verified."""
    hashes = {}
    for path in (ENTRY, SIDE.parent, SIDE, *SIDE.rglob('*')):
        st = path.lstat()
        if path.resolve(strict=True) != path or st.st_uid or st.st_mode & 0o022:
            raise ValueError('Untrusted operator input')
        if stat.S_ISDIR(st.st_mode) and path != ENTRY:
            continue
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_size > 1 << 20:
            raise ValueError('Unexpected operator input')
        if path != ENTRY:
            hashes[str(path.relative_to(SIDE))] = hashlib.sha256(path.read_bytes()).hexdigest()
    raw = json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode('ascii')
    if len(hashes) != 25 or hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError('Unexpected Ajax console release')


if __name__ == '__main__':
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and
            sys.pycache_prefix == '/dev/null' and sys.executable == PYTHON and Path(__file__) == ENTRY and
            os.uname().nodename == 'OctaSpace-WorkerFifteen' and os.getuid() == os.geteuid() and
            ((os.getuid() == 0 and sys.argv[1:] in (['check'], ['download'])) or
             (os.getuid() == 1000 and len(sys.argv) == 3 and sys.argv[1] == 'owner'))):
        sys.exit('Use the installed isolated Ajax storage command: check | download')
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ.clear()
    os.environ.update(HOME='/home/user', PATH='/usr/bin:/bin', QWEN38_OWNER_USER='user',
                      HOSTLLM_STATE_ROOT='/home/user/.local/state/hostllm', LANG='C.UTF-8',
                      CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void')
    trusted_sources()
    sys.path.insert(0, str(SIDE))

from scripts import hy41_to_qwen4 as stock

if __name__ == '__main__' and os.getuid() == 0:
    stock.sources(stock.ROOT, stock.KIT)

from scripts import ajax as op, model_storage_guard as admin
from localllm.hive import ajax_assets as A, ajax_profile as profile, model_library as lib, model_storage as files
from localllm.hive.llama_files import need


def inventory():
    model, = (m for m in lib.catalog() if m.key == A.PROFILE)
    need(model.number == 29 and not model.manual and not model.download_locks and
         len(model.assets) == len(A.PINS) == 19 and sum(a.length for a in model.assets) == 12860025577 and
         model.assets == tuple(lib.Asset(A.DATA / n, *pin, A.url(n), True) for n, pin in A.PINS.items()),
         'Not the reviewed Ajax release')
    item = lib.scan(model)
    need(not item.invalid and all(stamp[5] == 1000 and stat.S_IMODE(stamp[-1]) == 0o600
                                  for _, stamp in item.present) and (lib.free_space() or 0) >= lib.FLOOR + item.remaining,
         'Unsafe inventory or insufficient disk reserve')
    return item


def idle_count(raw, now):
    v = json.loads(raw, object_pairs_hook=op.W._unique_fields)
    engine, live, rows = v['engine'], v['live'], v['requests']
    need(engine['model'] == op.QWEN and engine['version'] == '0.1.74' and engine['max_context'] == 1048576 and
         type(live['parallel']) is int and type(live['slots']) is list and live['phase'] is None and
         all(type(s['slot']) is int for s in live['slots']) and type(rows) is list and
         type(v['time']) in (int, float) and all(type(r['time']) in (int, float) for r in rows),
         'Unexpected Qwen4 metrics')
    count = op.qwen_idle(now, v)
    need(len(rows) <= count, 'Inconsistent request accounting')
    return count


def lock_ids():
    return tuple((p, op.W.stamp(p.lstat())) for p in (op.H.ROOT / 'lifecycle.lock', admin.package.LOCK))


def staging_only():
    # The historical setup claim is neither a prefetch permit nor an interruption
    # of this independent storage command. Never consume, alter or replay it.
    need(all(admin.absent(p) for p in (A.PENDING, A.COMMISSION, A.ROOT, A.STATE,
         admin.package.ROOT / 'profiles' / A.PROFILE, admin.package.ROOT / 'profile-menu-v2.sh')),
         'Ajax deployment, state or competing operation present')
    need(os.isatty(0) and os.tcgetpgrp(0) == os.getpgrp(), 'Keep the foreground terminal open')


class Watch:
    def __init__(self, controller):
        self.m = controller
        self.deadline = time.monotonic() + LIMIT
        self.locks = lock_ids()
        staging_only()
        self.snapshot, self.extra, self.family = op.live(controller, op.QWEN)
        self.last_full = self.last_gpu = 0
        self.check(full=True)

    def check(self, *, full=False):
        staging_only()
        now = time.monotonic()
        need(now < self.deadline and lock_ids() == self.locks, 'Expired window or replaced lock')
        if full or not self.last_full or now - self.last_full >= 12:
            trusted_sources()
            stock.sources(stock.ROOT, stock.KIT)
            admin.hardware()
            need(op.live(self.m, op.QWEN) == (self.snapshot, self.extra, self.family) and
                 op.W.ready(op.W.target(op.QWEN)), 'Qwen4 service, package or requests changed')
            self.last_full = now
            full = True
        if full or now - self.last_gpu >= 1:
            jobs = op.H.gpu_jobs()
            need(len(jobs) == 1 and jobs[0] in self.family.values() and
                 jobs[0]['exe'] == str(op.S.q4h.C74.ENGINE), 'GPU owner changed')
            need(min(op.L.resources()['temp_c']) > 0, 'Missing temperature')
            self.last_gpu = now
        # Recheck even after a slow full proof. Never use stale idle metrics or
        # assume a request which finished between polls was harmless.
        need(admin.live_marker() == self.extra[0] and time.time() - op.H.RUN.lstat().st_ctime >= 120 and
             all(op.E.proc(pid) == identity for pid, identity in self.family.items()), 'Hive owner changed')
        raw = op.W.get(op.W.LOCAL, '/metrics')
        need(raw and idle_count(raw, time.time()) == self.extra[2] and
             not any(op.H.active_api_connections(p) for p in profile.PORTS), 'Client activity or missing metrics')
        need((lib.free_space() or 0) >= lib.FLOOR and time.monotonic() < self.deadline, 'Disk or time limit')
        staging_only()

    @contextmanager
    def publication(self):
        with admin.reservation() as locks:
            need(tuple(locks) == self.locks, 'Lock identity changed')
            admin.unused({A.DATA})
            self.check(full=True)
            need(lock_ids() == self.locks, 'Replaced lock at publication')
            yield
            need(lock_ids() == self.locks, 'Replaced lock during publication')


class Permit:
    """Synchronous per-file and per-block gates. No durable authorizations."""
    def __init__(self, channel):
        self.channel = channel
        self.checked = self.block = 0
        self.commit_until = 0
        self.report = time.monotonic()

    def ask(self, request):
        self.channel.sendall(request)
        need(self.channel.recv(1) == request, 'Lost administrator')
        self.checked = time.monotonic()

    def tick(self, *, force=False):
        # Bound local verification reads as well as the built-in HTTPS throttle.
        if not force:
            time.sleep(max(0, self.block + files.BLOCK / files.RATE - time.monotonic()))
        if force or not self.checked or time.monotonic() - self.checked >= POLL:
            self.ask(b'?')
        self.block = time.monotonic()
        if self.block - self.report >= 30:
            print('AJAX storage in progress; guard responding', flush=True)
            self.report = self.block

    def live(self):
        need(time.monotonic() < self.commit_until and not select.select([self.channel], [], [], 0)[0],
             'Publication window lost; inspect files')


def readback(rows, permit):
    for asset, stamp in rows:
        permit.tick(force=True)
        with files.directory(asset.path.parent) as parent:
            fd = os.open(asset.path.name, os.O_NOFOLLOW | os.O_NONBLOCK | os.O_RDONLY, dir_fd=parent)
            with os.fdopen(fd, 'rb', buffering=0) as handle:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                need(files.checked_stamp(fd) == stamp and stat.S_IMODE(stamp[-1]) == 0o600, 'Unsafe Ajax file')
                digest = hashlib.sha256()
                while block := handle.read(files.BLOCK):
                    permit.tick()
                    need(handle.tell() <= asset.length, 'Ajax file grew')
                    digest.update(block)
                need(handle.tell() == asset.length and digest.hexdigest() == asset.sha256 and
                     files.checked_stamp(fd) == stamp, 'Ajax read-back failed')


def fetch(permit):
    files.check_owner()
    permit.tick(force=True)
    with files.directory(lib.SHARE) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        item = inventory()
        if item.missing:
            readback(item.present, permit)
            checked = []
            for i, (asset, original) in enumerate(item.missing, 1):
                permit.tick(force=True)
                print(f'AJAX staging {i}/{len(item.missing)}: {asset.path.name}', flush=True)
                with open(os.devnull, 'w') as quiet, redirect_stdout(quiet):
                    checked.append((asset, files.prepare_download(asset, original, permit)))
            permit.ask(b'C')
            permit.commit_until = permit.checked + 4
            fresh = inventory()
            need(fresh.present == item.present and fresh.setup == item.setup and fresh.missing == tuple(checked),
                 'Storage changed before publication')
            files.commit(checked, True, permit)
            permit.ask(b'.')
        print('AJAX verifying all final files independently', flush=True)
        before = profile.stamps()
        final = inventory()
        need(not final.missing, 'Incomplete publication')
        readback(final.present, permit)
        need(profile.stamps() == before and inventory() == final, 'Files changed during read-back')
        permit.ask(b'V')
        need(profile.stamps() == before, 'Files changed at completion')


def receive(channel, watch, deadline):
    # Continue inspecting while DNS/TLS/read/fsync is blocked in the child.
    while time.monotonic() < deadline:
        if select.select([channel], [], [], min(POLL, max(0, deadline - time.monotonic())))[0]:
            msg = channel.recv(1)
            need(msg and time.monotonic() < deadline, 'Data worker exited or timed out')
            return msg
        watch.check()
    raise TimeoutError('Data worker stalled')


def supervise(channel, watch):
    published = False
    while True:
        msg = receive(channel, watch, time.monotonic() + 75)
        if msg == b'C' and not published:
            with watch.publication():
                channel.sendall(b'C')
                need(receive(channel, watch, time.monotonic() + 5) == b'.', 'Unconfirmed publication')
            published = True
            channel.sendall(b'.')
        elif msg in (b'?', b'V'):
            watch.check(full=msg == b'V')
            channel.sendall(msg)
            if msg == b'V':
                return
        else:
            raise ValueError('Unexpected storage protocol')


def run(watch):
    control, data = socket.socketpair()
    with control, data:
        argv = [PYTHON, '-ISB', '-X', 'pycache_prefix=/dev/null', str(ENTRY), 'owner', str(data.fileno())]
        env = dict(HOME='/home/user', PATH='/usr/bin:/bin', CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void')
        child = subprocess.Popen(['/usr/bin/nice', '-n', '15', '/usr/bin/ionice', '-c', '3', *argv],
                                 user=1000, group=1000, extra_groups=[], env=env, cwd=SIDE, start_new_session=True,
                                 pass_fds=(data.fileno(),), stdin=subprocess.DEVNULL, umask=0o077,
                                 preexec_fn=watch.m.parent_link())
        data.close()
        # Direct child is not reaped before obtaining its pidfd. No PID/signal
        # from the operator, the server or a saved process record is accepted.
        handle = os.pidfd_open(child.pid)
        identity = None
        try:
            need(receive(control, watch, time.monotonic() + 15) == b'R', 'Data worker did not identify itself')
            p = op.E.proc(child.pid)
            need(p and p['ppid'] == os.getpid() and p['uid'] == 1000 and p['exe'] == PYTHON and
                 p['pid'] == p['sid'] == p['pgid'] == child.pid and p['cmd'] == argv, 'Wrong data worker')
            identity = p
            watch.check(full=True)
            control.sendall(b'R')
            supervise(control, watch)
            need(child.wait(timeout=5) == 0, 'Data worker failed')
        finally:
            control.close()
            try:
                if child.poll() is None:
                    if identity and op.E.proc(child.pid) == identity:
                        try:
                            signal.pidfd_send_signal(handle, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    child.wait(timeout=5)
            finally:
                os.close(handle)


def main():
    if os.getuid() == 1000:
        with socket.socket(fileno=int(sys.argv[2])) as channel:
            pid, uid, _ = struct.unpack('3i', channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
            need(uid == 0 and pid == os.getppid() and os.getgid() == os.getegid() == 1000 and
                 not os.getgroups() and os.getpriority(os.PRIO_PROCESS, 0) >= 15, 'Wrong worker credentials')
            channel.settimeout(15)
            permit = Permit(channel)
            permit.ask(b'R')
            fetch(permit)
        return
    m = stock.controller().m
    need(op.S is m.S and op.H is m.H and lib is admin.library and profile.MENU == SIDE and
         all(Path(mod.__file__).is_relative_to(SIDE) for mod in (op, admin, files, lib, profile, A, op.W)) and
         all(Path(mod.__file__).is_relative_to(stock.ROOT) for mod in (op.S, op.H, op.E, op.L, op.Q)),
         'Controller or console import mismatch')
    watch = Watch(m)
    admin.unused({A.DATA})
    row = inventory()
    print(f'AJAX idle stock Qwen4; {len(row.present)}/19 files present, {row.remaining} bytes to fetch', flush=True)
    if sys.argv[1] == 'check':
        watch.check(full=True)
        print('AJAX check only; no storage change or reservation', flush=True)
        return
    run(watch)
    watch.check(full=True)
    need(not inventory().missing, 'Final inventory not confirmed')
    print('AJAX 19/19 SHA-256 verified; unchanged stock Qwen4 owner. No activation.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        # Never print signed URLs, metrics, credentials or any part of a request.
        detail = type(error).__name__
        if isinstance(error, HTTPError):
            detail = f'publisher HTTP {error.code}'
        elif isinstance(error, op.E.SafetyError):
            detail = str(error)
        print(f'HOLD Ajax storage: {detail}. Inspect before any manual resume.', flush=True)
        sys.exit(1)
