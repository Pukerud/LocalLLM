"""GPU-hidden Linux fixtures. Real private seqpackets, synthetic Hive, no worker operations."""
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import os
import secrets
import socket
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from hy41_strata_dual import KIT, require
from hy41_strata_guard import refused
sys.path.insert(0, str(KIT))
import hive_trial as t
from hive_trial import b, m, fixed


def identity(i, parent, exe, cmd, group=12):
    return dict(pid=i, ppid=parent, uid=0, start_ticks=i + 500, sid=group, pgid=group, exe=exe, cmd=cmd)


SCREEN = identity(11, 1, '/usr/bin/screen', ['SCREEN', '-dm', '-c', '/hive/etc/screenrc.miner', 'bash'], 11)
RUN = identity(12, 11, '/usr/bin/bash', ['bash', '/hive/bin/miner-run', 'custom', '1'])
SUB = dict(RUN, pid=16, ppid=12)
WRAP = identity(13, 16, '/usr/bin/bash', ['bash', str(m.S.WRAPPER)])
CHAIN = (SUB, WRAP)
WORKER = identity(14, 13, fixed.PYTHON, [*fixed.WORKER, '4'])
ADMIN = identity(15, 8, fixed.PYTHON, fixed.ADMIN, 15)
PROCS = {p['pid']: p for p in (SCREEN, RUN, SUB, WRAP, WORKER, ADMIN)}


def no(*a, **kw):
    raise AssertionError('unexpected lifecycle or subprocess operation')


def ancestry():
    listing = SimpleNamespace(returncode=0, stdout=' 11.miner (Detached)\n')
    with ExitStack() as s:
        mock = lambda *a, **kw: s.enter_context(patch.object(*a, **kw))
        mock(m.sp, 'run', return_value=listing)
        mock(m.E, 'proc', side_effect=PROCS.get)
        mock(m.S, 'proc', side_effect=PROCS.get)
        direct = {11: [12], 12: [16], 16: [13], 13: [14]}
        mock(b, 'children', side_effect=lambda p: direct[p['pid']])
        mock(m.S, 'owned_wrappers', return_value={13: WRAP})
        mock(m, 'stock_screen', return_value=SCREEN)
        require(b.runner() == (SCREEN, RUN) and b.chain(b.runner(), WORKER) == CHAIN, 'not normal Hive')
        with refused():
            b.chain((SCREEN, RUN), WORKER, normal=True)
        with patch.dict(WORKER, cmd=fixed.SERVICE):
            require(b.chain(b.runner(), WORKER, normal=True) == CHAIN, 'wrong normal supervisor')
            with refused():
                b.chain(b.runner(), WORKER)
        with patch.dict(direct, {12: [13]}), patch.dict(WRAP, ppid=12), refused():
            b.chain(b.runner(), WORKER)  # direct chain is not the reviewed stock script
        with patch.dict(direct, {16: [13, 77]}), refused():
            b.chain(b.runner(), WORKER)
        for i, field, value in ((11, 'uid', 1000), (12, 'cmd', ['bash']), (12, 'sid', 9), (12, 'ppid', 1),
                                (16, 'ppid', 1), (16, 'cmd', ['bash']), (16, 'exe', '/bin/sh'), (16, 'sid', 77),
                                (16, 'uid', 1000), (16, 'pgid', 24), (16, 'start_ticks', 511),
                                (13, 'cmd', ['bash']), (13, 'uid', 1000), (13, 'ppid', 1), (14, 'start_ticks', 8),
                                (14, 'sid', 1), (14, 'exe', 'python'), (14, 'cmd', [*fixed.WORKER, '-1'])):
            with patch.dict(PROCS[i], {field: value}), refused():
                b.chain(b.runner(), WORKER)
        with patch.object(m.E, 'proc', side_effect={**PROCS, 14: dict(WORKER, start_ticks=1010)}.get), refused():
            b.chain(b.runner(), WORKER)
        for extra in (' 99.miner (Attached)\n', ' 98.miner-queryA (Detached)\n'):
            with patch.object(listing, 'stdout', listing.stdout + extra), refused():
                b.runner()
        with patch.object(b, 'children', return_value=[12, 88]), refused():
            b.runner()
        with patch.object(m.S, 'owned_wrappers', return_value={13: WRAP, 19: WRAP}), refused():
            b.chain((SCREEN, RUN), WORKER)
    print('HIVE_ANCESTRY_OK: unique screen, exact stock child, no replacement')


def boundary():
    sleeper = identity(80, 12, '/usr/bin/sleep', ['sleep', '3'])
    state = SimpleNamespace(st_dev=1, st_ino=3, st_ctime_ns=5)
    want = dict(runner=(SCREEN, RUN), mark=((1, 2, 3), (1, 3, 5)))
    with ExitStack() as s:
        mock = lambda *a, **kw: s.enter_context(patch.object(*a, **kw))
        mock(m.H, 'RUN', SimpleNamespace(lstat=lambda: state))
        mock(b, 'children', return_value=[80])
        mock(b, 'empty', return_value=None)
        mock(b, 'exclusive', return_value=None)
        mock(b, 'snapshot', return_value=want)
        mock(m.E, 'proc', side_effect={**PROCS, 80: sleeper}.get)
        mock(m.E, 'docker_empty', return_value=None)
        mock(m.S, 'owned_wrappers', return_value={})
        mock(time, 'clock_gettime', return_value=sleeper['start_ticks'] / os.sysconf('SC_CLK_TCK') + .1)
        b.phase(want)
        for p, name, wrong in ((m.S, 'owned_wrappers', {13: WRAP}), (b, 'snapshot', {})):
            with patch.object(p, name, return_value=wrong), refused():
                b.phase(want)
        with patch.object(state, 'st_ctime_ns', 6), refused():
            b.phase(want)
        with patch.dict(sleeper, {'ppid': 1}), refused():
            b.phase(want)
        with patch.object(m.E, 'docker_empty', side_effect=m.E.SafetyError('rental')), refused():
            b.phase(want)
    print('HIVE_BOUNDARY_OK: sleep authority, changed marker, wrapper, owner and rental')


def denial():
    with patch.object(m.H, 'ROOT', m.STATE):
        for conflict in (*fixed.OTHER_RECORDS, fixed.STRATA_APPROVAL, m.H.STOP, m.S.JOURNAL,
                         m.STATE / 'pause.json', m.seal.AUTH, m.seal.PREVIOUS_AUTH, m.llama.APPROVAL,
                         m.llama.TRIAL_APPROVAL, m.llama.STATE / 'server.json'):
            with patch.object(m.L, 'present', side_effect=lambda p: p == conflict), refused():
                b.exclusive()
    with patch.object(fixed, 'ADDRESS', b'\0fixture.' + os.urandom(12)), patch.object(os, 'execve', side_effect=no), \
            patch.object(fixed, 'present', return_value=False):
        with patch.object(socket, 'socket', side_effect=no), patch.object(t, 'host', side_effect=no):
            require(fixed.dispatch() is False, 'unexpected trial rendezvous')
            with refused():
                t.qualify('0' * 64, no)
            with refused():
                t.entry()
        local, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with local, peer, refused():
            fixed.peer(local)  # real SO_PEERCRED must reject UID1000
        with patch.object(fixed, 'present', side_effect=lambda p: p == m.llama.APPROVAL), patch.object(socket, 'socket', side_effect=no):
            with patch.object(fixed, 'TRIAL_ONLY', True), refused():
                fixed.dispatch()
            with patch.object(fixed, 'TRIAL_ONLY', False), refused():
                fixed.dispatch()
        with patch.object(fixed, 'present', return_value=True), refused():
            fixed.dispatch()
    require(t.refusal(ValueError('private')) == ['hold', {'lines': []}], 'exception detail leaked')
    bad = t.SchedulerError((-9999, 1, 1000000, 'private'), False)
    require(t.refusal(bad) == ['hold', {'lines': [], 'idle': False, 'scheduler': [-1, 1, 3, None]}],
            'unbounded or private scheduler values')
    print('HIVE_DENIAL_OK: stale state, conflict, absent or unprivileged peer, normal route, bounded counters')


def session(fault):
    """Run the actual authority, monitor and stock policy, without starting a model."""
    release = {'runtime': 123}
    proof = dict(runner=(SCREEN, RUN), boot=hashlib.sha256(m.seal.BOOT.read_bytes()).hexdigest(),
                 policies='c'*64, release=m.inventory(release), mark=((1, 2, 3), (1, 3, 4)))
    seen, errors, phases = [], [], []
    address = b'\0fixture.' + os.urandom(16)
    def worker_thread():
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
                channel.settimeout(3)
                channel.connect(address)
                if fault == 'early':
                    t.send(channel, ['hold', {'lines': [12, 33]}])
                    require(channel.recv(16384) == b'ack', 'permission after early refusal')
                    return
                policy = t.HiveTrial(channel, WORKER)
                policy.run()
        except Exception as exc:
            errors.append(exc)
    worker = threading.Thread(target=worker_thread)
    original = socket.socket.listen
    def listen(sock, n):
        require(sock.getsockname() == address and n == 1, 'outside fixture')
        original(sock, n)
        worker.start()
    def peer(channel):
        return ADMIN if threading.current_thread() is worker else WORKER
    def measure(policy, guard, mode):
        policy.passed.add(mode)
        return dict(result={'ok': 1}, resources=[guard(True)])
    @contextmanager
    def trial(policy):
        policy.closed_clean, policy.passed = False, set()
        policy.checkpoint()
        require(policy.release_child(None, None), 'release not proved')
        def guard(idle):
            policy.checkpoint()
            return dict(vram_free_mib=[5000]*4, ram_mib=55000, temp_c=[56]*4)
        if fault == 'run':
            with patch.object(b, 'snapshot', return_value=dict(proof, mark='replaced')):
                policy.checkpoint()
        if fault == 'subshell':
            with patch.object(b, 'chain', return_value=(dict(SUB, start_ticks=513), WRAP)):
                policy.checkpoint()
        if fault == 'operator':
            with patch.object(fixed, 'peer', return_value=dict(ADMIN, start_ticks=30)):
                policy.checkpoint()
        if fault == 'rental':
            with patch.object(m.E, 'docker_empty', side_effect=m.E.SafetyError('rental')):
                policy.checkpoint()
        if fault == 'stop':
            policy.cancelled = True
            policy.checkpoint()
        if fault == 'grant':
            policy.grant['chunk'] = 64
            policy.checkpoint()
        if fault == 'hup':
            policy.channel.shutdown(socket.SHUT_RDWR)
            policy.checkpoint()
        if fault == 'drain':
            yield guard(True), guard
            return
        yield guard(True), guard
        policy.closed_clean = True
    def phase(want):
        require(want == proof, 'wrong baseline')
        phases.append(len(seen))
    def proc(i):
        return None if 'closed' in seen and len(phases) == 3 and i in (13, 14, 16) else PROCS[i]
    with ExitStack() as s:
        mock = lambda *a, **kw: s.enter_context(patch.object(*a, **kw))
        for obj, name in ((m.S, 'run'), (m.S, 'stop_owned_v31'), (m.H, 'action'), (m.H, 'begin'),
                          (m.H, 'write_lease'), (m.H, 'release'), (m.Q, 'start_grant'), (m.Q, 'remove_grant'),
                          (m.sp, 'Popen'), (m.signal, 'pidfd_send_signal')):
            mock(obj, name, side_effect=no)
        # Exercise the historical protocol only inside this synthetic trial fixture.
        mock(fixed, 'TRIAL_ONLY', True)
        mock(fixed, 'ADDRESS', address)
        mock(fixed, 'peer', side_effect=peer)
        mock(socket.socket, 'listen', listen)
        mock(m.E, 'proc', side_effect=proc)
        mock(m.E, 'docker_empty', return_value=None)
        mock(m.H, 'gpu_jobs', return_value=[])
        mock(m.Q, 'require_miner_environment', return_value=None)
        mock(m.Q, 'selector_reservation', side_effect=nullcontext)
        mock(m.llama, 'preflight', return_value=None)
        mock(m.W, 'checkpoint', return_value=proof['mark'])
        mock(m.L, 'present', return_value=False)
        mock(m.L, 'wait_for_hive_bootstrap', return_value=None)
        mock(m.S, 'owned_wrappers', return_value={13: WRAP})
        mock(m.seal, 'release_stamp', return_value=release)
        mock(m, 'trial', trial)
        mock(m, 'measure', side_effect=measure)
        mock(m, 'empty_port', return_value=None)
        mock(m, 'resources', return_value=None)
        mock(m, 'processes', return_value=None)
        mock(m, 'audit', return_value=None)
        mock(t, 'host', return_value=ADMIN)
        mock(os, 'getpid', return_value=15)
        mock(b, 'empty', return_value=None)
        mock(b, 'snapshot', return_value=proof)
        mock(b, 'chain', return_value=CHAIN)
        mock(b, 'exclusive', return_value=None)
        mock(b, 'phase', side_effect=phase)
        with refused() if fault else nullcontext():
            t.qualify(proof['policies'], lambda key, row: seen.append(key))
        worker.join(timeout=4)
        require(not worker.is_alive(), 'orphan controller')
        if not fault:
            require(not errors and seen == ['audit', 'ready', *t.MODES, 'closed', 'backoff'], 'bad ordered proof')
        elif fault == 'early':
            require(not errors and seen == ['audit', 'hold'], 'incorrect early refusal')
        else:
            require(len(errors) == 1 and isinstance(errors[0], (m.E.SafetyError, OSError)) and
                    'closed' not in seen and 'backoff' not in seen, 'false clean exit')
        now = time.monotonic_ns()
        nonce = secrets.token_hex(32)
        for checked, issued in ((now-91*10**9, now), (now-11*10**9, now-11*10**9), (now, now+10**9)):
            with refused():
                t.grant(proof, ADMIN, WORKER, CHAIN, nonce, checked, issued)
        issue = lambda n: t.grant(proof, ADMIN, WORKER, CHAIN, n, now, now)
        require(issue(nonce) != issue(secrets.token_hex(32)), 'reusable permission')


if __name__ == '__main__':
    m.c.offline()
    ancestry()
    boundary()
    denial()
    for fault in (None, 'early', 'run', 'subshell', 'operator', 'rental', 'stop', 'grant', 'hup', 'drain'):
        session(fault)
    print('HIVE_LIFETIME_OK: real seqpackets, one-shot permission, restart, expiry, rental, HUP, incomplete drain')
