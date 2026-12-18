"""NemoChonk's normal Hive owner and exact-child primitives. Never manages rentals or OSN."""
import ctypes
import csv
import hashlib
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import secrets
import signal
import stat
import subprocess
import time

from localllm.core import engine_safety as E, hosting_lifecycle as H
from localllm.hive import hive_profile_switch as S
from localllm.models.nano95 import profile as P

RUN_RECORD = P.STATE / 'server.json'
TOKEN_KEY = b'HOSTLLM_NANO95_LAUNCH_ID='


def present(path):
    return path.exists() or path.is_symlink()


def token_of(identity):
    items = Path(f'/proc/{identity["pid"]}/environ').read_bytes().split(b'\0')
    values = [v[len(TOKEN_KEY):] for v in items if v.startswith(TOKEN_KEY)]
    P.need(len(values) == 1 and re.fullmatch(rb'[a-f0-9]{48}', values[0]), 'NemoChonk launch token not proved')
    return hashlib.sha256(values[0]).hexdigest()


def prove_process(state, *, normal):
    identity, parent = state['identity'], state['parent']
    mode = state['proposals']
    endpoint = P.LAN if normal else P.TRIAL
    if state.get('endpoint') != list(endpoint) or state.get('profile') != P.PROFILE:
        raise E.SafetyError('Wrong NemoChonk state or endpoint')
    actual, supervisor = E.proc(identity['pid']), E.proc(parent['pid'])
    P.need(E.same_process(identity, actual) and E.same_process(parent, supervisor) and
           actual['uid'] == 1000 and actual['ppid'] == parent['pid'] and parent['uid'] == 0 and
           actual['sid'] == actual['pgid'] == actual['pid'] and actual['exe'] == str(P.ENGINE) and
           actual['cmd'] == P.argv(mode, endpoint) and token_of(actual) == state['token_sha256'],
           'Exact NemoChonk birth/argv/UID/token/supervisor not proved')
    return actual


def listener(identity, endpoint):
    host, port = endpoint
    view = E.command_output(['ss', '-Hltpn', f'( sport = :{port} )']).splitlines()
    P.need(len(view) == 1 and len(view[0].split()) >= 6 and view[0].split()[3] == f'{host}:{port}' and
           re.findall(r'pid=(\d+)', view[0]) == [str(identity['pid'])] and
           E.same_process(identity, E.proc(identity['pid'])), 'Expected exclusive NemoChonk API listener not proved')


def http(endpoint, path, *, timeout=4):
    cx = HTTPConnection(*endpoint, timeout=timeout)
    try:
        cx.request('GET', path, headers={'Connection': 'close'})
        r = cx.getresponse()
        body = r.read(262145)
        P.need(r.status == 200 and len(body) <= 262144, f'NemoChonk {path} status is {r.status}')
        return body
    finally:
        cx.close()


def idle(endpoint):
    metrics = http(endpoint, '/metrics').decode('ascii')
    for key in ('requests_processing', 'requests_deferred'):
        nums = re.findall(r'^llamacpp:' + key + r'\s+([^\s]+)\s*$', metrics, re.M)
        P.need(len(nums) == 1 and float(nums[0]) == 0.0, f'NemoChonk request/queue {key} is not proved idle')
    P.need(not H.active_api_connections(endpoint[1]), 'NemoChonk API still has a live connection')


def ready(identity, endpoint):
    ctx = P.slot_context(endpoint)
    listener(identity, endpoint)
    [model] = json.loads(http(endpoint, '/v1/models'))['data']
    props = json.loads(http(endpoint, '/props'))
    P.need(json.loads(http(endpoint, '/health'))['status'] == 'ok' and model['id'] == P.PROFILE and
           model['meta']['n_ctx_train'] == 1048576 and model['meta']['n_ctx'] == ctx and
           props['default_generation_settings']['n_ctx'] == ctx and props['total_slots'] == P.SLOTS and
           props['modalities']['vision'] is True and props['endpoint_props'] is False and props['cors_proxy_enabled'] is False,
           'Expected loaded NemoChonk geometry/vision/slot/API contract differs')
    listener(identity, endpoint)


def resources(*, startup=False, benchmark=False):
    text = E.command_output(['nvidia-smi', '--query-gpu=memory.free,temperature.gpu', '--format=csv,noheader,nounits'])
    rows = [tuple(map(int, r)) for r in csv.reader(text.splitlines())]
    ram = next(int(x.split()[1]) // 1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    P.need(len(rows) == 4 and all(len(r) == 2 for r in rows), 'NemoChonk resource telemetry not verified')
    free, temp = map(list, zip(*rows))
    floor = 4096 if benchmark else 768
    P.need(ram >= (24576 if benchmark else 12288) and min(free) >= floor and max(temp) < (79 if benchmark else 80) and
           (not startup or min(free) >= 23700), 'NemoChonk RAM/VRAM/temperature guard refused')
    return {'ram_mib': ram, 'vram_free_mib': free, 'temp_c': temp}


def gpu_owner(identity, *, all_cards):
    from localllm.strata.strata_v0213_activation import GPUS
    text = E.command_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory', '--format=csv,noheader,nounits'])
    devices = set()
    for uuid, pid, mib in csv.reader(text.splitlines(), skipinitialspace=True):
        P.need(pid.strip() == str(identity['pid']) and uuid in GPUS, 'Unowned GPU process appeared; only our child may be stopped')
        if int(mib) > 1024:
            devices.add(uuid)
    P.need(not all_cards or devices == set(GPUS), 'All four physical cards were not proved to hold model weights')


class Owned:
    """In-memory handle to a direct UID1000 child. Never recovers or adopts a saved PID."""
    def __init__(self, proposals, endpoint):
        self.proposals, self.endpoint = proposals, endpoint
        self.normal = endpoint == P.LAN
        self.child = self.state = None

    def start(self, log):
        P.need(os.geteuid() == 0 and self.child is None, 'Expected one root coordination process')
        token = secrets.token_hex(24)
        parent = E.proc(os.getpid())
        args = P.argv(self.proposals, self.endpoint)
        libc = ctypes.CDLL(None, use_errno=True)

        def link_parent():
            # The subprocess is already UID1000 here. Link lifetime after changing credentials;
            # if the original parent already died, never let the child exec.
            if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() != parent['pid']:
                os._exit(125)

        # Called from the single-threaded supervisor only. No shell, inherited credentials or numeric-PID stop.
        self.child = subprocess.Popen(args, user=1000, group=1000, extra_groups=[], stdin=subprocess.DEVNULL,
                                      stdout=log, stderr=subprocess.STDOUT, cwd=P.ROOT, env=P.environment(token=token),
                                      start_new_session=True, preexec_fn=link_parent, umask=0o077)
        deadline = time.monotonic() + 4
        previous = None
        while self.child.poll() is None and time.monotonic() < deadline:
            p = E.proc(self.child.pid)
            if p and p['cmd'] == args and p['uid'] == 1000 and E.same_process(previous, p):
                state = {'profile': P.PROFILE, 'proposals': self.proposals, 'endpoint': list(self.endpoint),
                         'identity': p, 'parent': parent, 'token_sha256': hashlib.sha256(token.encode()).hexdigest()}
                prove_process(state, normal=self.normal)
                self.state = state
                return
            previous = p
            time.sleep(.05)
        raise E.SafetyError(f'NemoChonk did not expose stable exec ownership (exit {self.child.poll()})')

    def live(self):
        P.need(self.state is not None and self.child.poll() is None, 'Owned NemoChonk executable exited; no replacement')
        return prove_process(self.state, normal=self.normal)

    def stop(self):
        if self.child is None or self.child.poll() is not None:
            return
        E.signal_identity(self.live(), signal.SIGTERM)
        self.child.wait(timeout=40)


def hive_identity():
    grant = P.authorize_activation()
    normal = grant['phase'] == 'normal-hive'
    endpoint = P.LAN if normal else P.TRIAL
    state = P.checked_json(RUN_RECORD, private=True)
    P.need(state['proposals'] == grant['proposals'], 'NemoChonk server and exact grant modes differ')
    p = prove_process(state, normal=normal)
    wraps = S.owned_wrappers()
    P.need(len(wraps) == 1 and S.belongs_to_wrapper(p, wraps), 'NemoChonk did not belong to the exact Hive wrapper')
    listener(p, endpoint)
    return p, endpoint


def normal_gate():
    from localllm.qwen4.qwen4_release_compare import stock_screen
    from localllm.strata.strata_v0213_activation import hardware
    hardware()
    E.docker_empty()
    P.need(os.readlink(S.CURRENT) == 'profiles/' + P.PROFILE and S.package_current(P.PROFILE) and
           H.service_state() == 'active' and H.read_lease() is None and not present(S.JOURNAL) and
           not present(H.STOP) and H.RUN.is_file() and not H.RUN.is_symlink() and
           S.CUR_MINER.is_file() and not S.CUR_MINER.is_symlink() and S.CUR_MINER.read_text().strip() == 'custom',
           'Ordinary Hive selection/marker/admission/lease changed')
    wraps = S.owned_wrappers()
    stock_screen(wraps)
    P.need(len(wraps) == 1 and S.belongs_to_wrapper(E.proc(os.getpid()), wraps),
           'Supervisor is not an actual stock Hive descendant')


def coordinate():
    P.need(os.geteuid() == 0, 'NemoChonk normal Hive coordinator must be root')
    pending = False

    def cancel(_sig, _frame):
        nonlocal pending
        pending = True

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, cancel)
    grant = P.authorize_activation()
    endpoint = P.LAN if grant['phase'] == 'normal-hive' else P.TRIAL
    run = Owned(grant['proposals'], endpoint)
    record_stat = None
    try:
        # A stock miner-run can publish cur_miner just after starting h-run.sh.
        limit = time.monotonic() + 15
        while not present(S.CUR_MINER) and not present(H.STOP) and time.monotonic() < limit and not pending:
            time.sleep(.2)
        with H.launch_reservation():
            normal_gate()
            P.preflight(full=True)
            normal_gate()
            P.need(P.authorize_activation() == grant and not pending and not S.llm_processes() and E.active_engine() == 'none',
                   'NemoChonk authorization or workload changed before start')
            E.launch_gate(P.LAN[1])
            E.launch_gate(P.TRIAL[1])
            resources(startup=True)
            P.STATE.mkdir(mode=0o755, exist_ok=True)
            st = P.STATE.lstat()
            P.need(stat.S_ISDIR(st.st_mode) and st.st_uid == 0 and not st.st_mode & 0o022 and not present(RUN_RECORD),
                   'Unsafe Nano95 state or stale launch receipt, no adoption')
            # Hive logs inherit their ordinary output path. Do not persist prompts or credentials to our receipt.
            run.start(None)
            fd = os.open(RUN_RECORD, os.O_WRONLY | os.O_EXCL | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'w') as f:
                record_stat = os.fstat(f.fileno())
                json.dump(run.state, f)
            print('[llm-hosting] exact UID1000 NemoChonk child verified', flush=True)
        limit = time.monotonic() + 220
        loaded = False
        while not pending and not present(H.STOP) and run.child.poll() is None:
            normal_gate()
            P.need(P.authorize_activation() == grant, 'NemoChonk grant changed during its run')
            p = run.live()
            resources()
            gpu_owner(p, all_cards=loaded)
            if not loaded:
                P.need(time.monotonic() < limit, 'Exact NemoChonk load deadline; no retry')
                # Loading llama.cpp can legitimately have no listener or report HTTP 503.
                try:
                    reply = json.loads(http(endpoint, '/health', timeout=2))
                except (ConnectionError, TimeoutError):
                    reply = None
                except E.SafetyError as exc:
                    if str(exc) != 'NemoChonk /health status is 503':
                        raise
                    reply = None
                if reply is not None:
                    P.need(reply['status'] == 'ok', 'NemoChonk health contract differs')
                    ready(p, endpoint)
                    gpu_owner(p, all_cards=True)
                    print(f'[llm-hosting] exact NemoChonk {grant["phase"]} listener, '
                          f'{P.SLOTS} x {P.slot_context(endpoint)} slots, four GPUs and Pixtral verified', flush=True)
                    loaded = True
            time.sleep(2)
        return 0 if pending or present(H.STOP) else 1
    finally:
        run.stop()
        if record_stat is not None and present(RUN_RECORD):
            current = RUN_RECORD.lstat()
            if (record_stat.st_dev, record_stat.st_ino) == (current.st_dev, current.st_ino):
                RUN_RECORD.unlink()


if __name__ == '__main__':
    try:
        raise SystemExit(coordinate())
    except (E.SafetyError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print('[llm-hosting] BLOCKED:', exc, flush=True)
        raise SystemExit(1)
