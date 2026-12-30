"""One live operator + one genuine stock wrapper. Loopback only, never a LAN approval.

The operator audits all bytes before opening a single-use Linux abstract socket.
The next stock wrapper must prove the same runner, inputs, release and RUN marker.
The in-memory permission is bound to both ends and dies with either. Neither end
writes a grant, marker, lease or launcher receipt. No fallback or queued restart.
"""
import json
import os
from pathlib import Path
import re
import secrets
import select
import signal
import socket
import sys
import time
import traceback

import backoff as b
import commission as m
from commission import E, H, Q, ENDPOINT, need, seal
from localllm.models.hy41 import supervisor as fixed
from publish import PIN
from handoff import MODES, SchedulerError


def host():
    need(os.getuid() == os.geteuid() == os.getgid() == os.getegid() == 0 and
         sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and sys.pycache_prefix == '/dev/null' and
         sys.version_info[:3] == (3, 10, 12) and Path(sys.executable) == seal.PYTHON and
         Path.cwd() == m.c.ROOT == Path('/home/user/LocalLLM') and os.uname().nodename == 'OctaSpace-WorkerFifteen' and
         os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('NVIDIA_VISIBLE_DEVICES') == 'void' and
         H.inherited_launch_reservation_fd() is None and m.threading.active_count() == 1, 'wrong trial host')
    return E.proc(os.getpid())


def grant(proof, admin, worker, ancestry, nonce, checked_ns, issued_ns):
    """Bind the two fresh root peers and the full preflight without a durable pause."""
    need(type(checked_ns) is type(issued_ns) is int and 0 < checked_ns <= issued_ns <= time.monotonic_ns() and
         issued_ns - checked_ns < 90_000_000_000 and time.monotonic_ns() - issued_ns < 10_000_000_000 and
         re.fullmatch('[a-f0-9]{64}', nonce), 'stale or malformed review')
    binding = m.inventory([proof, admin, worker, ancestry, nonce, checked_ns, issued_ns])
    value = dict(phase='hive-commissioning', engine='strata-hy4-gsq-dual', profile=m.c.MODEL,
                 revision=m.c.REV, context=[m.c.CTX]*2, endpoint=list(ENDPOINT), boot_sha256=proof['boot'],
                 expires_monotonic=issued_ns // 10**9 + m.TRIAL_SECONDS, inventory_sha256=PIN,
                 runtime_sha256=proof['release'], supervisor_sha256=proof['policies'], frontend_sha256=m.c.sha(seal.ENTRY),
                 deps_sha256=m.DEP_PIN, plan_sha256=m.inventory(m.c.recipe(32)), chunk=32,
                 lease_sha256=binding, supervision='live-stock-wrapper')
    m.check_trial(value, dict(value), seal.BOOT.read_bytes(), time.monotonic())
    return value


def packet(channel):
    data = channel.recv(16385)
    need(0 < len(data) <= 16384, 'lost or oversized operator packet')
    return json.loads(data)


def send(channel, data):
    raw = json.dumps(data, allow_nan=False, separators=(',', ':')).encode('ascii')
    need(len(raw) <= 16384 and channel.send(raw) == len(raw), 'incomplete operator packet')


class HiveTrial:
    """Only the stock child constructs the policy and owns the two UID1000 processes."""
    chunk = 32

    def __init__(self, channel, worker):
        self.channel, self.worker = channel, worker
        self.admin = fixed.peer(channel)
        need(self.admin['cmd'] == fixed.ADMIN and channel.getpeername() == fixed.ADDRESS, 'wrong peer')
        self.plan = m.c.recipe(self.chunk)
        self.cancelled = False
        m.L.wait_for_hive_bootstrap(m.S.owned_wrappers(), lambda: self.cancelled)
        self.proof = b.snapshot()
        self.ancestry = b.chain(self.proof['runner'], self.worker)
        b.empty()
        self.release = seal.release_stamp()
        need(m.inventory(self.release) == self.proof['release'], 'changed release')
        nonce = secrets.token_hex(32)
        send(channel, [nonce, m.inventory(self.proof)])
        checked, issued, received = packet(channel)
        expected = grant(self.proof, self.admin, worker, self.ancestry, nonce, checked, issued)
        need(received == expected and m.inventory(received) == m.inventory(expected), 'wrong live grant')
        self.authority, self.grant = m.inventory(expected), expected
        self.checked_at, self.cut_at = checked / 1e9, issued / 1e9
        self.used = True

    def checkpoint(self, api=None, native=None):
        need(not self.cancelled and fixed.peer(self.channel) == self.admin and b.snapshot() == self.proof and
             b.chain(self.proof['runner'], self.worker) == self.ancestry, 'lost live Hive authorization')
        m.processes(api, native)
        need(m.inventory(self.grant) == self.authority, 'in-memory authority changed')
        m.check_trial(self.grant, dict(self.grant), seal.BOOT.read_bytes(), time.monotonic())
        self.channel.sendall(b'check')
        need(self.channel.recv(8) == b'live' and not self.cancelled, 'lost foreground operator')
        b.exclusive()
        E.docker_empty()
        return self.grant

    def release_child(self, api, native):
        self.checkpoint(api, native)
        need(not H.gpu_jobs(), 'GPU job before private release')
        m.empty_port(ENDPOINT[1])
        m.resources(startup=True)
        E.docker_empty()
        b.exclusive()
        need(not self.cancelled and b.chain(self.proof['runner'], self.worker) == self.ancestry and
             m.W.checkpoint(m.llama.PROFILE) == self.proof['mark'] and not select.select([self.channel], [], [], 0)[0],
             'release cancelled')
        return True

    def run(self):
        with m.trial(self) as (initial, guard):
            send(self.channel, ['ready', initial])
            for mode in MODES:
                data = m.measure(self, guard, mode)
                readings = data['resources']
                send(self.channel, [mode, dict(result=data['result'], samples=len(readings),
                     min_free_mib=[min(r['vram_free_mib'][i] for r in readings) for i in range(4)],
                     min_ram_mib=min(r['ram_mib'] for r in readings), max_c=max(max(r['temp_c']) for r in readings))])
        need(self.closed_clean and self.passed == set(MODES), 'incomplete trial')
        self.checkpoint()
        b.empty()
        send(self.channel, ['closed', {'clean': True}])
        # Remain identifiable until the operator has verified the final packet.
        need(self.channel.recv(8) == b'ack', 'operator did not observe clean drain')


def refusal(exc):
    detail = {'lines': [f.lineno for f in traceback.extract_tb(exc.__traceback__)[-6:]]}
    if type(exc) is SchedulerError:
        detail.update(idle=exc.idle, scheduler=exc.counters)
    if type(exc) is m.ProbeFailure:
        detail.update(probe=exc.lines, label=exc.label)
    need(m.numeric_report(detail), 'invalid refusal')
    return ['hold', detail]


def entry():
    """Only the fixed HY4 supervisor execs this entry with the connected descriptor."""
    need(fixed.TRIAL_ONLY, 'normal controller rejects commissioning')
    worker = host()
    fd = int(sys.argv[1])
    need(fd >= 3 and worker['cmd'] == [*fixed.WORKER, str(fd)], 'not the Hive entrypoint')
    with socket.socket(fileno=fd) as channel:
        channel.set_inheritable(False)
        channel.settimeout(8)
        try:
            need(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_SEQPACKET, 'no private channel')
            policy = HiveTrial(channel, worker)
            def cancel(*_):
                policy.cancelled = True
            for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                signal.signal(sig, cancel)
            policy.run()
        except Exception as exc:
            # Never send exceptions, argv, process identities or model output to Hive logs.
            try:
                send(channel, refusal(exc))
                channel.settimeout(1)
                channel.recv(8)
            except OSError:
                pass
            raise SystemExit(1) from None


def monitor(channel, admin, worker, permission, report):
    order = iter(('ready', *MODES, 'closed'))
    while True:
        data = channel.recv(16385)
        need(0 < len(data) <= 16384 and E.proc(admin['pid']) == admin and fixed.peer(channel) == worker,
             'trial owner disappeared')
        m.check_trial(permission, dict(permission), seal.BOOT.read_bytes(), time.monotonic())
        if data == b'check':
            b.exclusive()
            E.docker_empty()
            channel.sendall(b'live')
            continue
        key, values = json.loads(data)
        need(type(values) is dict and values and m.numeric_report(values), 'non-numeric report')
        if key == 'hold':
            channel.sendall(b'ack')
            report(key, values)
            raise E.SafetyError('stock trial stopped')
        need(key == next(order), 'wrong evidence order')
        report(key, values)
        if key == 'closed':
            need(values == {'clean': True}, 'unclean exit')
            channel.sendall(b'ack')
            return


def qualify(controller_sha256, report):
    """Explicit foreground operator call. No CLI, task queue, automated resume or retry."""
    need(fixed.TRIAL_ONLY, 'normal controller rejects commissioning')
    admin = host()
    need(admin['cmd'] == fixed.ADMIN, 'not the operator process')
    Q.require_miner_environment()
    b.empty()
    proof = b.snapshot()
    need(proof['policies'] == controller_sha256, 'unexpected controller bytes')
    b.phase(proof)
    m.llama.preflight(offline=True)
    begin = time.monotonic()
    m.audit(PIN)
    checked = time.monotonic_ns()
    report('audit', {'seconds': round(time.monotonic() - begin, 3)})
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listen:
        with Q.selector_reservation():
            Q.require_miner_environment()
            b.phase(proof)
            need(time.monotonic_ns() - checked < 60_000_000_000, 'stale audit')
            listen.bind(fixed.ADDRESS)
            listen.listen(1)
        listen.settimeout(6)
        channel, _ = listen.accept()
    with channel:
        channel.settimeout(12)
        nonce, sealed = packet(channel)
        worker = fixed.peer(channel)
        if nonce == 'hold':
            need(worker['cmd'][:-1] == fixed.WORKER and type(sealed) is dict and set(sealed) == {'lines'} and
                 m.numeric_report(sealed), 'invalid initial refusal')
            channel.sendall(b'ack')
            report('hold', sealed)
            raise E.SafetyError('wrapper refused before commissioning')
        with Q.selector_reservation():
            b.empty()
            need(E.proc(os.getpid()) == admin and sealed == m.inventory(proof) and b.snapshot() == proof,
                 'stock state changed since verification')
            ancestry = b.chain(proof['runner'], worker)
            issued = time.monotonic_ns()
            permission = grant(proof, admin, worker, ancestry, nonce, checked, issued)
            send(channel, [checked, issued, permission])
        monitor(channel, admin, worker, permission, report)
    with Q.selector_reservation():
        b.phase(proof)
        need(all(not E.proc(p['pid']) for p in (worker, *ancestry)), 'Hive trial still exiting')
    report('backoff', {'same_runner': True, 'no_trial': True})
