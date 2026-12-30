"""Foreground loopback qualification; no CLI, installation, waiting for idle or auto-start.

Use only inside a reviewed operator transaction. The baseline, cut, single trial
and explicit return use the same in-memory object. Never replay after a fault.
"""
from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import select
import signal
import socket
import stat
import subprocess as sp
import threading
import time

import candidate as c
from dependencies import DEP_PIN, inventory
from handoff import BENCH_MODES, MODES, QUALITY_MODES
from handoff import E, H, L, ENDPOINT, TOKEN_KEY, TRIAL_SECONDS, TrialPair, check_trial, bounds, llama, need, residency
import seal
from localllm.hive import hive_profile_switch as S, llama_files as files, install_ple_q8_profiles as package
from localllm.hive import switch_status as W
from localllm.qwen4 import qualify_qwen4_heretic as Q
from localllm.qwen4.qwen4_release_compare import stock_screen
from localllm.models.hy41.supervisor import STRATA_APPROVAL, OTHER_RECORDS
import host_review
import joint_review
import trial_results

STATE = Path('/home/user/.local/state/hostllm')
PURPOSE = 'hy41-gsq-strata-commissioning'


def resources(*, startup=False):
    s = L.resources(startup=startup, benchmark=True)
    disk = os.statvfs('/home/user')
    s['disk_bytes'] = disk.f_bavail * disk.f_frsize
    bounds(s['ram_mib'], s['vram_free_mib'], s['temp_c'], s['disk_bytes'], startup=startup)
    return s


def empty_port(port):
    need(not E.command_output(['ss', '-Hlnt', f'( sport = :{port} )']).strip() and
         not H.active_api_connections(port), 'occupied service port')


def native_processes():
    """Include the native executable even before it has a CUDA context or listener."""
    engines = []
    for item in Path('/proc').iterdir():
        if not item.name.isdecimal():
            continue
        try:
            argv = (item / 'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError):
            continue
        if argv and os.path.basename(argv[0]) == b'strata-hy4':
            engines.append(E.proc(int(item.name)))
    return engines


def processes(api=None, native=None):
    need(S.llm_processes() == ([] if api is None else [api]), 'unexpected launcher')
    need(native_processes() == ([] if native is None else [native]), 'unaccounted native engine')
    if api is None:
        need(E.active_engine() == 'none' and not H.gpu_jobs(), 'GPU or engine still occupied')


def coordination():
    """Pin the real launch lock and surrounding directory identities, not just a pause filename."""
    need(H.ROOT == STATE and H.inherited_launch_reservation_fd() is None, 'unexpected lifecycle root or lock')
    ids = []
    for path in (*reversed(STATE.parents), STATE, STATE / 'lifecycle.lock'):
        st = path.lstat()
        trusted = (0, 1000) if path.is_relative_to('/home/user') else (0,)
        kind = stat.S_ISDIR(st.st_mode) if path.name != 'lifecycle.lock' else (
            stat.S_ISREG(st.st_mode) and st.st_nlink == 1)
        need(kind and path.resolve() == path and st.st_uid in trusted and not st.st_mode & 0o022,
             'untrusted lifecycle directory or lock')
        ids.append((st.st_dev, st.st_ino, st.st_uid, st.st_gid, st.st_mode))
    return ids


def stock():
    Q.health_gate()
    package.trusted_layout()
    need(H.ROOT == STATE and H.service_state() == 'active' and not L.present(S.JOURNAL) and
         os.readlink(S.CURRENT) == 'profiles/' + llama.PROFILE and S.package_current(llama.PROFILE),
         'stock selection, package or admission changed')
    marker = W.checkpoint(llama.PROFILE)
    empty_port(ENDPOINT[1])
    need(marker and not L.present(STRATA_APPROVAL) and not native_processes() and not L.present(STATE / 'pause.json') and
         not any(L.present(p) for p in OTHER_RECORDS) and not L.present(seal.AUTH) and
         not L.present(llama.TRIAL_APPROVAL), 'not the unleased GSQ selection')
    p = S.llama_owned_idle(os.readlink(S.CURRENT), S.inspect_owned_workload())
    need(p and p['uid'] == 1000 and L.hive_identity(llama) == (p, llama.LAN) and S.llm_processes() == [p] and
         W.checkpoint(llama.PROFILE) == marker and llama.authorize_activation() == llama.contract(),
         'not the idle normal GSQ owner')
    return p, marker, coordination()


def policy_paths():
    # Hive imports retained profiles through the selector, including models not
    # used by this transaction. Include the entire local Python package, plus
    # all trial inputs, stock contract inputs and direct client dependencies.
    import bundle
    paths = set((c.ROOT / 'localllm').rglob('*.py')) | set(c.HERE.glob('*.py'))
    paths.update(c.HERE / name for name in (*bundle.INPUTS, *bundle.BUILD_TOOLS))
    paths.update(host_review.INPUT_DIR / name for name in host_review.INPUTS)
    paths.update(joint_review.sources())
    paths.update(c.ROOT / n for n in (*llama.POLICIES, 'tests/hy41_combined_turns.py', 'tests/hy41_strata_bench.py',
                                      'tests/hy41_strata_quality.py', 'tests/hy41_live_client.py',
                                      'tests/nano95_live_client.py', 'tests/llama_balance_client.py'))
    return sorted(paths)


def policy_hashes():
    out = {}
    parents = set()
    for path in policy_paths():
        for folder in path.parents:
            if folder in parents or not folder.is_relative_to(c.ROOT):
                break
            seal.root_dir(folder)
            parents.add(folder)
        files.checked_file(path, 0)
        out[str(path.relative_to(c.ROOT))] = c.sha(path)
    return out


def audit(pin, *, normal=False):
    """Read all serving inputs and verify the runtime, GPU-hidden as the model owner."""
    env = files.environment(seal.PAYLOAD, TOKEN_KEY, cpu=True)
    env['NVIDIA_VISIBLE_DEVICES'] = 'void'
    env.pop('LD_LIBRARY_PATH')
    code = 'import sys;sys.path.insert(0,sys.argv[1]);import seal;seal.audit(sys.argv[2],normal=sys.argv[3]=="normal")'
    sp.run(['/usr/bin/nice', '-n', '19', '/usr/bin/ionice', '-c', '3', seal.PYTHON, '-ISB', '-c', code,
            c.HERE, pin, 'normal' if normal else 'trial'], cwd=c.ROOT, env=env, user=1000, group=1000,
           extra_groups=[], check=True, timeout=600,
           preexec_fn=parent_link())


class Prepared:
    """One reviewed binary, one baseline owner and one short transition window."""
    def __init__(self, pin, controller_sha256, chunk=32):
        from publish import PIN
        need(pin not in (host_review.PIN, joint_review.PIN), 'No standalone or paused trial for this release')
        need(pin == PIN and os.getuid() == os.geteuid() == 0 and threading.active_count() == 1 and
             os.uname().nodename == 'OctaSpace-WorkerFifteen' and c.ROOT == Path('/home/user/LocalLLM') and
             re.fullmatch('[a-f0-9]{64}', pin) and H.inherited_launch_reservation_fd() is None,
             'not a reviewed controller')
        Q.require_miner_environment()
        self.pin, self.chunk, self.plan = pin, chunk, c.recipe(chunk)
        self.parent = E.proc(os.getpid())
        self.boot = seal.BOOT.read_bytes()
        self.used = False
        self.baseline = stock()
        self.release = seal.release_stamp()
        self.inputs = seal.model_stamp()
        self.policies = policy_hashes()
        need(inventory(self.policies) == controller_sha256, 'external supervisor pin differs')
        self.normal = inventory(llama.authorize_activation())
        llama.preflight()
        self.selector = seal.stamp(S.CURRENT.lstat())
        self.before = seal.stamp(files.checked_file(llama.APPROVAL, 0))
        self.checked_at = None
        # Only after explicit operator confirmation, with the baseline idle.
        # This is the slow pass. Do not store the result on disk for later reuse.
        audit(pin)
        self.checked_at = time.monotonic()
        self.recheck_before_cut()

    def unchanged(self):
        need(not L.present(STRATA_APPROVAL) and not L.present(seal.PREVIOUS_AUTH) and
             not any(L.present(p) for p in OTHER_RECORDS) and
             E.proc(os.getpid()) == self.parent and seal.BOOT.read_bytes() == self.boot and
             coordination() == self.baseline[2] and seal.stamp(S.CURRENT.lstat()) == self.selector and seal.model_stamp() == self.inputs and
             policy_hashes() == self.policies, 'changed parent, boot, model, policy or selector')

    def recheck_before_cut(self):
        self.unchanged()
        need(not self.used and 0 <= time.monotonic() - self.checked_at < 90 and
             self.before == seal.stamp(files.checked_file(llama.APPROVAL, 0)) and
             seal.release_stamp() == self.release and stock() == self.baseline, 'expired preflight or changed owner')

    def cut(self):
        """One explicitly requested stock stop. No grant can be issued until the drain is complete."""
        with Q.selector_reservation():
            Q.require_miner_environment()
            self.recheck_before_cut()
            need(inventory(llama.authorize_activation()) == self.normal and not L.present(STATE / 'pause.json'),
                 'original grant or lifecycle changed')
            self.used = True
            self.cut_at = time.monotonic()
            S.stop_owned_v31(llama.PROFILE)
            self.marker = S.llama_marker()
            self.unchanged()
            Q.health_gate()
            processes()
            stock_screen({})
            empty_port(llama.LAN[1])
            empty_port(ENDPOINT[1])
            need(not S.inspect_owned_workload() and not L.present(STATE / 'pause.json') and
                 not L.present(llama.STATE / 'server.json') and not L.present(H.RUN) and
                 H.service_state() == 'active' and not L.present(seal.AUTH), 'incomplete stock drain')
            lease = dict(version=1, phase='held', purpose=PURPOSE, lease_id=secrets.token_hex(32),
                         stop_value=None, stop_was_present=False, miner_was_running=True, osn_was_active=True,
                         admission_kept_running=True, port=ENDPOINT[1])
            self.unchanged()
            need(not L.present(STATE / 'pause.json'), 'lease appeared after drain')
            H.write_lease(lease)
            self.lease_record = files.checked_file(STATE / 'pause.json', 0)
            self.lease = lease
            self.held()
            original = files.checked_file(llama.APPROVAL, 0)
            need(seal.stamp(original) == self.before and inventory(llama.authorize_activation()) == self.normal,
                 'normal grant changed; refusing revocation')
            Q.remove_grant(llama.APPROVAL, original)
            grant = self._bind(lease, int(time.monotonic()) + TRIAL_SECONDS)
            self.record = Q.start_grant(seal.AUTH, grant)
            self.authority = seal.stamp(self.record)
            self.checkpoint()

    def _bind(self, lease, expires):
        self.unchanged()
        need(self.used and not hasattr(self, 'grant') and time.monotonic() - self.checked_at < 180 and
             not L.present(seal.AUTH) and lease.get('purpose') == PURPOSE and re.fullmatch('[0-9a-f]{64}', lease['lease_id']) and
             lease['phase'] == 'held' and lease['admission_kept_running'] is True and lease['port'] == ENDPOINT[1] and
             lease['miner_was_running'] is True and lease['osn_was_active'] is True and lease['stop_was_present'] is False and
             not lease.get('hardware_recovery_required'), 'missing fresh qualification lease')
        self.grant = dict(phase='hive-commissioning', engine='strata-hy4-gsq-dual', profile=c.MODEL,
                          revision=c.REV, context=[c.CTX, c.CTX], endpoint=list(ENDPOINT),
                          boot_sha256=hashlib.sha256(self.boot).hexdigest(), expires_monotonic=expires,
                          inventory_sha256=self.pin, runtime_sha256=inventory(self.release),
                          supervisor_sha256=inventory(self.policies), frontend_sha256=c.sha(seal.ENTRY),
                          deps_sha256=DEP_PIN, plan_sha256=inventory(self.plan), chunk=self.chunk,
                          lease_sha256=hashlib.sha256(lease['lease_id'].encode('ascii')).hexdigest())
        self.held()
        check_trial(self.grant, dict(self.grant), self.boot, time.monotonic())
        processes()
        empty_port(ENDPOINT[1])
        resources(startup=True)
        return dict(self.grant)

    def held(self):
        Q.health_gate()
        package.trusted_layout()
        seal.root_dir(seal.HOME)
        need(H.ROOT == STATE and H.read_lease() == self.lease and not L.present(S.JOURNAL) and
             seal.stamp(files.checked_file(STATE / 'pause.json', 0)) == seal.stamp(self.lease_record) and
             S.llama_marker() == self.marker and not L.present(H.RUN) and
             H.service_state() == 'active' and os.readlink(S.CURRENT) == 'profiles/' + llama.PROFILE and
             S.package_current(llama.PROFILE) and not S.owned_wrappers(), 'lost exclusive trial lease')
        stock_screen({})
        empty_port(llama.LAN[1])
        self.unchanged()

    def checkpoint(self, api=None, native=None):
        self.held()
        processes(api, native)
        need(self.authority == seal.stamp(files.checked_file(seal.AUTH, 0)) and seal.release_stamp() == self.release,
             'trial authorization or runtime replaced')
        grant = files.checked_json(seal.AUTH)
        check_trial(grant, self.grant, self.boot, time.monotonic())
        E.docker_empty()
        return grant

    def release_child(self, api, native):
        self.checkpoint(api, native)
        need(not H.gpu_jobs(), 'unexpected GPU job')
        empty_port(ENDPOINT[1])
        resources(startup=True)
        E.docker_empty()
        return True

    def return_to_llama(self):
        """Explicit operator action only. Never run in finally, after a fault, or with a live trial."""
        with Q.selector_reservation():
            Q.require_miner_environment()
            need(self.used and getattr(self, 'closed_clean', False) and not hasattr(self, 'return_requested'),
                 'no fresh clean drain')
            self.checkpoint()
            empty_port(ENDPOINT[1])
            resources(startup=True)
            llama.preflight(offline=True)
            current = llama.contract()
            need(inventory(current) == self.normal, 'rollback contract no longer matches')
            self.checkpoint()
            self.return_requested = True
            Q.remove_grant(seal.AUTH, self.record)
            self.held()
            processes()
            need(not any(L.present(x) for x in (seal.AUTH, llama.APPROVAL, llama.TRIAL_APPROVAL,
                                               llama.STATE / 'server.json')), 'conflicting authority')
            Q.start_grant(llama.APPROVAL, current)
            self.held()
            processes()
            E.launch_gate(ENDPOINT[1])
            E.launch_gate(llama.LAN[1])
            resources(startup=True)
            need(not L.present(seal.AUTH) and llama.authorize_activation() == current,
                 'exact normal authorization required')
            # Close only this root-created reservation. H.release also manages OSN and
            # manual stop markers, neither of which this trial is authorized to touch.
            self.held()
            Q.remove_grant(STATE / 'pause.json', self.lease_record)
            need(not L.present(STATE / 'pause.json') and not S.inspect_owned_workload() and
                 S.llama_marker() == self.marker and H.service_state() == 'active', 'lost rollback authority')
            stock_screen({})
            self.unchanged()
            Q.health_gate()
            S.run(S.miner_command('start', guarded=True), timeout=75)
            # This is only a stock request. Re-prove its new owner and readiness separately.


def parent_link():
    need(threading.active_count() == 1, 'trial launch must be single threaded')
    parent = os.getpid()
    libc = ctypes.CDLL(None)
    def linked():
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() != parent:
            os._exit(125)
    return linked


def spawn(policy, start, control, token):
    argv = [str(seal.PYTHON), '-ISB', str(seal.ENTRY), 'serve.server', str(start.fileno()),
            str(control.fileno()), str(policy.chunk), str(policy.grant['expires_monotonic'])]
    return spawn_owned(argv, policy.plan, start, control, token)


def spawn_owned(argv, plan, start, control, token):
    env = files.environment(seal.PAYLOAD, TOKEN_KEY, token=token)
    env.update(plan['environment_overrides'])
    # The frontend loads only -ISB stdlib + sealed Python trees. GPU libraries
    # are pinned separately; no user environment, shell, watcher or desktop CLI.
    env['LD_LIBRARY_PATH'] = str(seal.CUDA)
    return sp.Popen(argv, env=env, cwd=seal.PAYLOAD, user=1000, group=1000, extra_groups=[], umask=0o077,
                    start_new_session=True, stdin=sp.DEVNULL, stdout=sp.DEVNULL, stderr=sp.DEVNULL,
                    pass_fds=(start.fileno(), control.fileno()), preexec_fn=parent_link()), argv


def ready(pair, channel, policy):
    """No listener before full four-device ownership and a second permission check."""
    limit = min(time.monotonic() + 300, policy.grant['expires_monotonic'] - 15)
    while True:
        api, native = pair.live()
        policy.checkpoint(api, native)
        resources()
        L.gpu_owner(native, all_cards=False)
        need(time.monotonic() < limit, 'commissioning load deadline')
        if select.select([channel], [], [], 1)[0]:
            need(channel.recv(32) == b'primed', 'no native primer')
            break
    residency(native)
    empty_port(ENDPOINT[1])
    policy.checkpoint(*pair.live())
    channel.settimeout(6)
    channel.sendall(b'loopback')
    need(channel.recv(32) == b'listening', 'no private listener')
    return pair.observe(policy, policy.grant, idle=True)


def heartbeat(pair, channel, policy, idle):
    state = pair.observe(policy, policy.grant, idle=idle)
    channel.sendall(b'live')
    need(channel.recv(32) == b'live', 'lost supervised loopback service')
    return state


def drain(pair, channel, *, abort=False):
    """Prefer protocol shutdown. Never signal any process without fresh exact pair proofs."""
    acknowledged = False
    try:
        if pair.released and not pair.drained():
            if abort:
                # A rental, startup fault or lost gate cannot wait for cold loading.
                pair.live()
                signal.pidfd_send_signal(pair.native_fd, signal.SIGTERM)
            channel.settimeout(2 if abort else 6)
            channel.sendall(b'drain')
            acknowledged = channel.recv(32) == b'drained'
    except (OSError, E.SafetyError):
        pass
    finally:
        channel.close()
    try:
        pair.owner.wait(timeout=10)
    except sp.TimeoutExpired:
        if abort:
            raise E.SafetyError('failed trial still exiting; no further signals or restart')
        pair.live()
        signal.pidfd_send_signal(pair.native_fd, signal.SIGTERM)
        pair.owner.wait(timeout=20)
        raise E.SafetyError('trial required forced shutdown; no restoration')
    need(not pair.released or pair.drained(), 'unverified trial drain; no restoration')
    need(abort or acknowledged, 'no clean protocol acknowledgement; no restoration')


@contextmanager
def trial(policy):
    """Use once with a fresh policy. Caller must drive the foreground heartbeat.

    Failure never starts any model or restores state automatically. HiveTrial
    requires a live stock runner and administrator and never takes a lease.
    """
    from hive_trial import HiveTrial
    need(type(policy) in (Prepared, HiveTrial) and policy.used and hasattr(policy, 'authority') and
         not hasattr(policy, 'closed_clean'), 'one fresh review required')
    policy.closed_clean = False
    policy.passed = set()
    pair = owner = None
    abort = True
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    control, remote = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with a, b, control, remote:
        try:
            with Q.selector_reservation():
                policy.checkpoint()
                need(policy.release == seal.release_stamp() and time.monotonic() - policy.checked_at < 180,
                     'obsolete transition; repeat full preflight')
                resources(startup=True)
                E.launch_gate(llama.LAN[1])
                E.launch_gate(ENDPOINT[1])
                token = secrets.token_hex(24)
                owner, argv = spawn(policy, b, remote, token)
                b.close()
                remote.close()
                pair = TrialPair(owner, seal.PYTHON, argv, seal.NATIVE, hashlib.sha256(token.encode()).hexdigest(),
                                 chunk=policy.chunk)
                pair.confirm(a, policy.release_child)
            initial = ready(pair, control, policy)
            timing = 'stop_to_loopback_s' if type(policy) is Prepared else 'grant_to_loopback_s'
            initial[timing] = round(time.monotonic() - policy.cut_at, 3)
            yield initial, lambda idle: heartbeat(pair, control, policy, idle)
            heartbeat(pair, control, policy, True)
            abort = False
        finally:
            a.close()
            if pair is not None:
                try:
                    drain(pair, control, abort=abort)
                finally:
                    pair.close()
            elif owner is not None:
                control.close()
                owner.wait(timeout=15)
        with Q.selector_reservation():
            policy.checkpoint()
            empty_port(ENDPOINT[1])
            resources(startup=True)
            need(owner.returncode == 0, 'unclean trial exit; review required')
            policy.closed_clean = True


def numeric_report(data):
    """Never return text from a trial child, including any accidental completion."""
    if isinstance(data, dict):
        return all(re.fullmatch(r'[a-z0-9_]{1,40}', k) and numeric_report(v) for k, v in data.items())
    if isinstance(data, list):
        return all(map(numeric_report, data))
    return data is None or type(data) is bool or (type(data) in (float, int) and math.isfinite(data))


# Install the lost-supervisor interlock *before* importing the measurement
# client. Do not read any packets in the watcher. HUP/ERR are always reported.
CLIENT_BOOT = '''import os,select,sys,threading
fd = int(sys.argv[2])
poll = select.poll()
poll.register(os.dup(fd), 0)
def watch():
    poll.poll()
    os._exit(125)
threading.Thread(target=watch, daemon=True).start()
sys.path.insert(0,sys.argv[1])
'''


def measure(policy, guard, mode):
    """One explicit, supervised step. Do not catch a failure inside the trial context."""
    need(mode in MODES and policy.closed_clean is False and mode not in policy.passed,
         'not a fresh reviewed measurement')
    need(seal.fixed.TRIAL_ONLY and policy.passed == set(MODES[:MODES.index(mode)]),
         'out of order or not the supplemental controller')
    states = [guard(True)]
    env = files.environment(seal.PAYLOAD, TOKEN_KEY, cpu=True)
    env['NVIDIA_VISIBLE_DEVICES'] = 'void'
    env.pop('LD_LIBRARY_PATH')
    code = CLIENT_BOOT + ('from hy41_strata_quality import private_client;'
                          'private_client(fd,sys.argv[3],int(sys.argv[4]))')
    # One 64,762-token setup and two full reads beyond 65k. Never change
    # the heartbeat, grant lifetime, drain margin or earlier suite's deadline.
    duration = 1580 if mode == 'resident_edge' else 280
    deadline = min(policy.grant['expires_monotonic'] - 20, time.monotonic() + duration)
    need(deadline - time.monotonic() > 30, 'too close to expiry')
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with a, b:
        child = sp.Popen([seal.PYTHON, '-ISB', '-c', code, c.ROOT / 'tests', str(b.fileno()), mode, str(policy.chunk)],
                         cwd=c.ROOT, env=env, user=1000, group=1000, extra_groups=[], umask=0o077,
                         stdin=sp.DEVNULL, stdout=sp.DEVNULL, stderr=sp.DEVNULL, pass_fds=(b.fileno(),),
                         preexec_fn=parent_link())
        b.close()
        try:
            return receive(policy, guard, mode, child, a, deadline, states)
        finally:
            # HUP wakes the child watchdog even inside an HTTP read. Reap the
            # exact Popen on every exit. Never send an unverified signal.
            a.close()
            child.wait(timeout=3)


class ProbeFailure(E.SafetyError):
    def __init__(self, payload):
        lines, label = json.loads(payload)
        need(type(lines) is list and 0 < len(lines) <= 6 and all(type(n) is int and 0 < n < 100000 for n in lines)
             and type(label) is list and len(label) in (0, 3) and all(type(v) is bool for v in label),
             'invalid refusal details')
        super().__init__('trial probe failed')
        self.lines, self.label = lines, label


def receive(policy, guard, mode, child, a, deadline, states):
    with a:
        a.settimeout(2)
        while True:
            need(time.monotonic() < deadline, 'trial measurement timeout')
            msg = a.recv(16385) if select.select([a], [], [], 1)[0] else None
            if msg is not None and msg.startswith(b'edge '):
                raise trial_results.BoundaryMismatch.unpack(mode, msg)
            if msg is not None and msg.startswith(b'failed ') and len(msg) < 128:
                raise ProbeFailure(msg[7:])
            if msg is not None and msg.startswith(b'report '):
                need(len(msg) <= 16384 and child.wait(timeout=4) == 0, 'truncated or failed measurement')
                report = trial_results.parse(mode, msg[7:])
                need(type(report) is dict and report and numeric_report(report), 'non-numeric client evidence')
                states.append(guard(True))
                need(time.monotonic() < deadline, 'late trial report')
                policy.passed.add(mode)
                return {'result': report, 'resources': states}
            need(msg in (None, b'idle', b'busy') and child.poll() is None, 'trial client failed')
            state = guard(msg == b'idle')
            states.append(state)
            if msg is not None:
                a.sendall(json.dumps(state, allow_nan=False).encode('ascii'))
