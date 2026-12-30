"""Foreground HostLLM [28] -> [25] for the five-release tuned Hive controller.

Use the real controller's proof and the real inactive switch. No controller
patches, llama.cpp impersonation, grant changes, marker edits or direct signals.
--check exercises only the read side, without locks, GPU work or a second engine.
"""
from contextlib import contextmanager, ExitStack
import fcntl
import json
import os
from pathlib import Path
import select
import stat
import subprocess
import sys
import time

ROOT = Path('/home/user/LocalLLM')
KIT = ROOT / 'scripts/hy41-strata'
POLICY = '76e97aff27f8bfb88cbe0f8c0bc3d848130f2fc9e2596123cf63bd422001fbe7'
TUNED = '199b374985e5bd2ea91ed61ec635853c0a68548499561b0d956d37d8484c7b22'
CASE = 'quad-4-cuda74-overlap'
TARGET = 'qwen4-35b-a3b-heretic-q8'
INTENT = Path('/run/hostllm-hy41-to-qwen4.pending')


class Hold(Exception):
    pass


def require(ok, message):
    if not ok:
        raise Hold(message)


def controller():
    require(os.getuid() == os.geteuid() == 0 and sys.flags.isolated and sys.flags.no_site and
            sys.dont_write_bytecode and sys.pycache_prefix == '/dev/null' and
            sys.executable == '/usr/bin/python3.10', 'Requires the isolated Hive administrator.')
    os.environ.clear()
    os.environ.update(HOME='/home/user', USER='root', LOGNAME='root', LC_ALL='C',
                      PATH='/hive/bin:/hive/sbin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
                      QWEN38_OWNER_USER='user', HOSTLLM_STATE_ROOT='/home/user/.local/state/hostllm',
                      CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void', PYTHONDONTWRITEBYTECODE='1')
    for folder in (ROOT, ROOT / 'scripts', KIT, ROOT / 'localllm', Path(__file__).parent, Path(__file__).parent.parent):
        st = folder.lstat()
        require(folder.resolve() == folder and stat.S_ISDIR(st.st_mode) and not st.st_uid and not st.st_mode & 0o022,
                'Untrusted operator or controller directory.')
    os.chdir(ROOT)
    sys.path.insert(0, str(KIT))
    import hive_service as svc
    m = svc.m
    os.environ.update(m.Q.HIVE_ENV_PATHS)
    m.Q.require_miner_environment()
    require(svc.PIN == TUNED and m.c.ROOT == ROOT and m.H.ROOT == m.STATE and
            m.inventory(m.policy_hashes()) == POLICY and len(m.seal.RETAINED) == 4 and
            m.S.q4h.HIVE_PROFILE == TARGET, 'Wrong sealed controller. Do not use a trial or alternate checkout.')
    return svc


def target(m):
    m.Q.health_gate()  # Strictly empty Docker, including the HY4-only audio exception.
    m.package.trusted_layout()
    p = m.S.q4h
    require(m.H.service_state() == 'active' and m.S.package_current(TARGET) and
            m.S.package_current(m.llama.PROFILE) and not m.L.present(p.TRIAL_APPROVAL) and
            not m.L.present(Path('/hive/miners/custom/h-stop.sh')), 'Package, admission or authority changed.')
    grant = p.authorize_activation()
    require(grant == p.contract(CASE) and grant['phase'] == 'normal-hive', 'Normal Qwen4 .74 approval required.')
    from localllm.hive.install_retained_profiles import stable
    package = stable()
    return (m.inventory(grant), m.seal.stamp(p.APPROVAL.lstat()), package['cloud_hashes'],
            package['stable_links'], m.coordination())


def metadata(m, *, verify_release):
    # Full native --check-ready runs in the inactive selector. Its `strata`
    # binary would itself look like a competing engine to a live HY4 watchdog.
    code = """import os, sys
sys.path.insert(0, '/home/user/LocalLLM')
from localllm.qwen4 import qwen4_heretic_profile as p
if os.getuid() != 1000 or os.environ['CUDA_VISIBLE_DEVICES'] != '': raise SystemExit(1)
p.case_ready(sys.argv[1])
for trial in (False, True): p.state_check(p.case_state(sys.argv[1], trial))
if sys.argv[2] == 'verify': p.C74.checked_payload(full=True)
print('metadata ready')"""
    env = dict(m.S.q4h.cpu_environment(), NVIDIA_VISIBLE_DEVICES='void', GIT_OPTIONAL_LOCKS='0')
    result = subprocess.run(['/usr/bin/nice', '-n', '19', '/usr/bin/ionice', '-c', '3',
                             '/usr/bin/python3.10', '-ISB', '-c', code, CASE, 'verify' if verify_release else 'metadata'],
                            cwd=ROOT, env=env,
                            user=1000, group=1000, extra_groups=[], stdin=subprocess.DEVNULL,
                            capture_output=True, timeout=90)
    require(not result.returncode and result.stdout == b'metadata ready\n' and not result.stderr,
            'Qwen4 metadata or owner state not ready; nothing stopped.')


def idle(svc, api, native):
    m = svc.m
    require(not m.H.active_api_connections(8080), 'API clients connected.')
    require(svc.verify_api(api, native, idle=True) == (0, 0, 0, 0), 'HY4.1 scheduler is not idle.')
    raw = m.W.get(svc.LAN, '/metrics')
    require(m.W.counts(raw, strata_model=m.llama.PROFILE) == (0, 0), 'Cannot confirm idle Strata counts.')
    def unique(pairs):
        fields = dict(pairs)
        require(len(fields) == len(pairs), 'Ambiguous Strata telemetry.')
        return fields
    metrics = json.loads(raw, object_pairs_hook=unique)
    require(metrics['engine'].get('version') == '0.1.97' and metrics['engine'].get('max_context') == 1048576,
            'Strata metrics are from a different release.')
    live = metrics['live']
    require(live.get('state') == 'idle' and live.get('parallel') == 2 and
            all(type(live.get(k)) is int and not live[k] for k in ('waiting', 'admitting', 'outside_slots')) and
            len(live['slots']) == 2 and {s['slot'] for s in live['slots']} == {0, 1} and
            all(type(s['slot']) is int and s['state'] == 'idle' for s in live['slots']),
            'HY4.1 slots or admissions are not idle.')
    m.L.listener(api, svc.LAN)
    require(not m.H.active_api_connections(8080), 'A client connected during verification.')


def source(svc):
    m = svc.m
    dest = target(m)
    wrappers = m.S.inspect_owned_workload()
    require(len(wrappers) == 1, 'Expected one live Hive wrapper.')
    wrapper, = wrappers.values()
    pid, = svc.b.children(wrapper)
    worker = m.E.proc(pid)
    require(worker and worker['cmd'] == svc.fixed.SERVICE, 'Not the tuned stock Hive service.')
    proof = svc.snapshot(worker)  # stock ancestry, boot, selection, package, releases, grant and RUN
    require(proof['policies'] == POLICY and proof['ancestry'][1] == wrapper and
            svc.APPROVAL.read_bytes() == json.dumps(svc.contract(proof), sort_keys=True).encode('ascii'),
            'Changed HY4.1 controller or permission.')
    claim = svc.attempt_path(proof)
    st = m.files.checked_file(claim, 0, private=True)
    require(st.st_size == 0 and stat.S_IMODE(st.st_mode) == 0o600 and st.st_ctime_ns >= m.H.RUN.lstat().st_ctime_ns,
            'Current RUN is not owned by this service.')
    api, = m.S.llm_processes()
    native, = m.native_processes()
    args = api['cmd']
    require(len(args) == 6 and args[:4] == [str(m.seal.PYTHON), '-ISB', str(svc.FRONT), 'serve.server'] and
            len(set(args[4:])) == 2 and all(a.isdecimal() and int(a) >= 3 for a in args[4:]), 'Wrong frontend.')
    import handoff
    token = m.L.token_of(api, handoff.TOKEN_KEY)
    handoff.child_proof(api, worker, m.seal.PYTHON, args, token, leader=True)
    handoff.child_proof(native, api, m.seal.NATIVE, [str(m.seal.NATIVE), *svc.PLAN['native_args']], token, leader=False)
    m.processes(api, native)
    require(m.H.gpu_jobs() == [native], 'GPU ownership changed.')
    idle(svc, api, native)
    m.E.docker_empty()
    require(m.W.checkpoint(m.llama.PROFILE) == proof['mark'] and m.E.proc(pid) == worker and
            m.E.proc(api['pid']) == api and m.E.proc(native['pid']) == native, 'Hive or process identity changed.')
    return dict(dest=dest, proof=proof, claim=claim, stamp=m.seal.stamp(st), token=token,
                family=(*proof['runner'], *proof['ancestry'], worker, api, native))


@contextmanager
def locked(m, path, mode):
    # Same order as the worker: lifecycle, then selector. No inherited locks or waiting behind another switch.
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as handle:
        fd = handle.fileno()
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def validate():
            s = m.files.checked_file(path, 0)
            require(stat.S_IMODE(s.st_mode) == mode and os.path.samestat(os.fstat(fd), s), 'Lock identity changed.')
        validate()
        yield validate


def stock(m, *args):
    # One bounded stock CLI call. Stop well before the CLI's forced-quit branch.
    command = m.S.miner_command(*args, guarded=True)
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, preexec_fn=m.parent_link())
    stopping = args[0] == 'stop'
    try:
        output, _ = child.communicate(timeout=20 if stopping else 25)
    except subprocess.TimeoutExpired:
        print('[Hive] Stock command deadline. Inspect before any further action.', flush=True)
        os._exit(1)  # parent-death linked CLI, never signal/adopt a numeric PID
    require(child.returncode == 0 and not any(s in output for s in (b'Stopping screen session', b'Killing hanged',
            b'No miner screens', b'already running', b'unfinished benchmark', b'No miner is set')) and
            (output.count(b'Sending Ctrl+C to screen session') == 1 if stopping else b'Starting' in output),
            'Stock command not confirmed; inspect Hive. No retry.')


def wait_for_exit(m, fds):
    pending = set(fds)
    deadline = time.monotonic() + 8
    while pending:
        m.E.docker_empty()
        require(time.monotonic() < deadline and not m.L.present(m.H.RUN) and m.H.service_state() == 'active',
                'Previous process family not drained or Hive already restarted.')
        pending.difference_update(select.select(list(pending), [], [], .2)[0])


def inactive(svc, before, profile):
    m = svc.m
    if profile == m.llama.PROFILE:
        require(m.W.stamp(m.S.CURRENT.lstat()) == before['proof']['mark'][0], 'Source selection replaced.')
    require(target(m) == before['dest'] and svc.permission(svc.contract(before['proof'])) == before['proof']['approval'] and
            m.inventory(m.policy_hashes()) == POLICY and m.inventory(m.seal.release_stamp()) == before['proof']['release'] and
            m.seal.retained_stamp() == before['proof']['retained'] and m.seal.model_stamp() == before['proof']['model'] and
            m.seal.stamp(before['claim'].lstat()) == before['stamp'] and
            os.readlink(m.S.CURRENT) == 'profiles/' + profile and not m.S.inspect_owned_workload() and
            not any(m.L.present(p) for p in (m.H.RUN, m.H.STOP, m.S.JOURNAL, m.S.CUR_MINER)),
            'Stock Hive state changed. No extra stop or start.')
    m.stock_screen({})
    m.processes()
    m.empty_port(8080)
    m.empty_port(18080)
    m.E.docker_empty()
    require(not any(m.L.present(p) for p in (m.H.RUN, m.H.STOP, m.S.CUR_MINER)) and
            m.H.service_state() == 'active', 'New Hive state; no replay.')


def transfer(svc, before):
    m = svc.m
    with locked(m, m.STATE / 'lifecycle.lock', 0o644) as lifecycle:
        with locked(m, m.package.LOCK, 0o600) as selector, ExitStack() as pins:
            fds = []
            for identity in before['family']:
                fd = os.pidfd_open(identity['pid'])
                pins.callback(os.close, fd)
                fds.append(fd)
            # The live watchdog yields as soon as S.JOURNAL exists. Keep a separate
            # exclusive interruption record until the real inactive transaction finishes.
            require(not m.L.present(INTENT) and source(svc) == before, 'Owner or admission changed; nothing stopped.')
            lifecycle()
            selector()
            require(not select.select(fds, [], [], 0)[0] and not m.H.active_api_connections(8080), 'Owner exited or busy.')
            m.E.docker_empty()
            with INTENT.open('xb') as out:
                out.write(b'HostLLM [28] -> [25]: interrupted handoff requires operator inspection; never replay.\n')
                out.flush(); os.fsync(out.fileno())
                record = m.seal.stamp(os.fstat(out.fileno()))
            try:
                require(m.W.checkpoint(m.llama.PROFILE) == before['proof']['mark'] and
                        not m.H.active_api_connections(8080) and not select.select(fds, [], [], 0)[0],
                        'Client or stock state changed at handoff.')
            except (Exception, KeyboardInterrupt):
                if m.seal.stamp(INTENT.lstat()) == record:
                    INTENT.unlink()  # No CLI command has been issued.
                raise
            m.S.say('Stopping the verified idle HY4.1 Hive worker once. Admission stays active.')
            stock(m, 'stop', '60')
            wait_for_exit(m, fds)
            inactive(svc, before, m.llama.PROFILE)
            lifecycle()
            selector()
        # Never fake a llama.cpp receipt. Only now is the sealed inactive path
        # applicable. It performs its own preflight, journal, guards and selector lock.
        m.S.switch_profile(TARGET)
        with locked(m, m.package.LOCK, 0o600) as selector:
            inactive(svc, before, TARGET)
            lifecycle()
            selector()
            require(m.seal.stamp(INTENT.lstat()) == record, 'Changed handoff record.')
            m.stock_screen({})
            m.E.docker_empty()
            require(not any(m.L.present(p) for p in (m.H.RUN, m.H.STOP, m.S.CUR_MINER)) and
                    os.readlink(m.S.CURRENT) == 'profiles/' + TARGET, 'Hive already changed; no extra start.')
            m.S.say('Starting the selected Qwen4 through stock Hive.')
            stock(m, 'start')
            require(m.seal.stamp(INTENT.lstat()) == record, 'Changed handoff record.')
            INTENT.unlink()


def run(svc, switch):
    require(not svc.m.L.present(INTENT), 'Unresolved handoff. Inspect the worker; no automatic retry.')
    before = source(svc)
    metadata(svc.m, verify_release=switch)
    require(source(svc) == before, 'Service or approval changed during Qwen4 readiness.')
    if switch:
        require(sys.stdin.isatty() and sys.stdout.isatty() and os.tcgetpgrp(0) == os.getpgrp(),
                'A foreground operator terminal is required.')
        transfer(svc, before)
    else:
        print('[Hive] HY4.1 Strata ownership and idle checks passed; Qwen4 .74 metadata and approval verified. No switch.')


def main():
    if sys.argv[1:] not in (['--check'], ['--switch']):
        sys.exit('Expected --check or --switch.')
    os.umask(0o077)
    try:
        run(controller(), sys.argv[1] == '--switch')
    except (Exception, KeyboardInterrupt) as exc:
        reason = str(exc) if isinstance(exc, Hold) else 'Handoff check failed (' + type(exc).__name__ + ').'
        print('[Hive] ' + reason, file=sys.stderr)
        if INTENT.exists():
            print('[Hive] Handoff incomplete. Inspect worker state before any further action.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
