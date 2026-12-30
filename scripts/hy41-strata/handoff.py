"""In-memory commissioning checks for the isolated Strata candidate.

Not a launcher. No worker connection, grant writer, selector, signal or start.
There is intentionally no constructor from a saved receipt. The controller must
own a fresh Popen, the selection reservation and the live permission lifecycle.
"""
from contextlib import ExitStack
import csv
from enum import IntEnum
import hashlib
import json
import os
from pathlib import Path
import re
import select
import socket
import sys
import time

import candidate

sys.path.insert(0, str(candidate.ROOT))
from localllm.core import engine_safety as E, hosting_lifecycle as H
from localllm.hive import llama_supervisor as L
from localllm.hive.llama_files import need
from localllm.models.hy41 import profile as llama, supervisor as fixed

ENDPOINT = ('127.0.0.1', 18080)
TOKEN_KEY = 'HOSTLLM_GSQ_STRATA_LAUNCH_ID'
TRIAL_SECONDS = 1800
QUALITY_MODES = ('controls', 'reasoning', 'vision', 'mixed', 'retrieval', 'competing', 'cancel')
HIGH_MODES = ('high_solo', 'high_pair')
BENCH_MODES = (*HIGH_MODES, 'solo', 'pair', 'sampled_solo', 'sampled_pair', 'prefill', 'joining')
MODES = QUALITY_MODES + BENCH_MODES


class Digits(IntEnum):
    EXACT = 0
    MISSING = 1
    PEER = 2  # equals the other label; does not establish cross-talk
    OTHER_FIVE = 3
    OTHER_LENGTH = 4
    SPLIT = 5
    EXTRA = 6
    MULTIPLE = 7


def labels_match(verdicts):
    """Two ordered [slot, color present, shape present, digit class] records, never text."""
    need(type(verdicts) is list and len(verdicts) == 2 and
         all(type(row) is list and len(row) == 4 and type(row[0]) is int and row[0] in (0, 1) and
             type(row[1]) is type(row[2]) is bool and type(row[3]) is int and row[3] in set(Digits)
             for row in verdicts) and verdicts[0][0] != verdicts[1][0], 'invalid paired label verdict')
    return all(color and shape and digits == Digits.EXACT for _, color, shape, digits in verdicts)


def bounds(ram_mib, free_mib, temp_c, available_bytes, *, startup=False):
    """A benchmark floor, including on the first trial. Never use the smaller smoke-test guard."""
    need(len(free_mib) == len(temp_c) == 4 and
         all(type(v) is int for v in (*free_mib, *temp_c, ram_mib, available_bytes)) and
         min(temp_c) > 0 and max(temp_c) < 79 and max(free_mib) <= 24576 and
         min(free_mib) >= (23700 if startup else 4096) and
         ram_mib >= (112 * 1024 if startup else 24576) and available_bytes >= 128 << 30,
         'GSQ candidate outside resource bounds')


def check_trial(grant, expected, boot, now):
    """Compare externally sealed data. Never infer permission from a model alias or a selector."""
    need(boot and type(now) in (int, float) and now >= 0 and type(grant) is dict and grant == expected and
         grant.get('phase') == 'hive-commissioning' and grant.get('engine') == 'strata-hy4-gsq-dual' and
         grant.get('context') == [1048576, 1048576] and grant.get('endpoint') == list(ENDPOINT) and
         grant.get('revision') == candidate.REV and grant.get('profile') == candidate.MODEL and
         grant.get('boot_sha256') == hashlib.sha256(boot).hexdigest() and
         type(grant.get('expires_monotonic')) is int and 0 < grant['expires_monotonic'] - now <= TRIAL_SECONDS and
         type(grant.get('chunk')) is int and grant['chunk'] in (32, 64, 128) and
         all(re.fullmatch(r'[0-9a-f]{64}', grant.get(k, '')) for k in
             ('inventory_sha256', 'runtime_sha256', 'supervisor_sha256', 'frontend_sha256',
              'deps_sha256', 'plan_sha256', 'lease_sha256')) and
         not any(L.present(f) for f in (*fixed.OTHER_RECORDS, fixed.STRATA_APPROVAL, fixed.TRIAL_RECORD,
                                         llama.APPROVAL, llama.TRIAL_APPROVAL,
                                         llama.STATE / 'server.json')),
         'Unreviewed, conflicting or expired GSQ trial')


class SchedulerError(E.SafetyError):
    """Only fixed telemetry fields, never a raw response or exception message."""
    def __init__(self, counts, idle):
        super().__init__('Bad scheduler counts or extra trial client')
        # -1 = negative, 3 = three or more, null = not an integer.
        self.counters = [max(-1, min(3, x)) if type(x) is int else None for x in counts]
        self.idle = idle


def check_api(health, status, slots, *, idle, chunk=32):
    """The native primer, both public slot views and the scheduler must agree."""
    need(type(health) is dict and type(status) is dict and type(slots) is list and type(idle) is bool and
         type(health.get('gsq')) is dict, 'Malformed trial status')
    gsq = health['gsq']
    need(all(type(v) is int for v in gsq.values()) and
         set(gsq) == {'slots', 'primed', 'experts', 'busy', 'waiting', 'admitting', 'chunk'} and
         all(type(s) is dict and type(s.get('id')) is int for s in slots), 'Malformed trial counters')
    need(health['service'] == status['service'] == 'strata' and health['family'] == 'hy4-flash' and
         health['status'] == 'ok' and health['model'] == status['model'] == candidate.MODEL and
         status['engine'] == '0.1.97' and status['dialects'] == ['/v1/chat/completions'] and
         type(chunk) is int and chunk in (32, 64, 128) and gsq['chunk'] == chunk and
         health['loaded'] is status['loaded'] is True and status['auto_load'] is False and
         health['images'] is status['vision']['enabled'] is status['vision']['available'] is True and
         health['image_generation'] is False and health['api_key'] is False and
         set(health['reasoning_efforts']) == {'no_think', 'high'} and
         health['max_context'] == status['context']['native'] == status['context']['max_positions'] == 1048576 and
         status['concurrency'] == {'serving': 2, 'requested': 2} and gsq['slots'] == 2 and
         gsq['primed'] == 1 and gsq['experts'] == 20992 and
         len(slots) == 2 and {s['id'] for s in slots} == {0, 1} and
         all(s['n_ctx'] == 1048576 and type(s['is_processing']) is bool for s in slots),
         'GSQ candidate health, frontend and native contract differ')
    counts = (gsq['busy'], gsq['waiting'], gsq['admitting'], status['activity']['in_flight'])
    # Separate HTTP responses can straddle admission/completion. Do not infer a
    # coherent instantaneous peak from them. A third client or queue is never OK.
    if not (all(type(x) is int and 0 <= x <= 2 for x in counts) and not counts[1] and counts[2] <= 1):
        raise SchedulerError(counts, idle)
    if idle:
        need(not any(counts) and not any(s['is_processing'] for s in slots), 'GSQ service not drained')
    return counts


def residency(native):
    """The common >1 GiB proof alone is not enough for this four-way distribution.

    Used bytes are only a lower bound check. The native full-pool and per-layer
    assertions are independently required; memory telemetry cannot identify tensors.
    """
    from localllm.strata.strata_v0213_activation import GPUS
    L.gpu_owner(native, all_cards=True)
    view = E.command_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
                             '--format=csv,noheader,nounits'])
    order = [GPUS[i] for i in (0, 1, 3, 2)]
    payload = (3987, 18252, 18171, 18171)
    rows = list(csv.reader(view.splitlines(), skipinitialspace=True))
    need(len(rows) == len(order) and {r[0] for r in rows} == set(order) and
         all(pid == str(native['pid']) and int(size) >= payload[order.index(uuid)] for uuid, pid, size in rows),
         'Reported memory cannot cover all routed stacks on the expected owner')


def child_proof(identity, parent, exe, argv, launch_sha256, *, leader):
    """Recheck real process and token. The native child stays in the frontend's new session."""
    live = E.proc(identity['pid'])
    need(E.same_process(identity, live) and live['ppid'] == identity['ppid'] == parent['pid'] and
         live['uid'] == 1000 and live['exe'] == str(exe) and live['cmd'] == list(argv) and
         live['sid'] == live['pgid'] == (live['pid'] if leader else parent['pid']) and
         live['start_ticks'] >= parent['start_ticks'] and L.token_of(live, TOKEN_KEY) == launch_sha256,
         'Lost exact GSQ child birth, command, session or launch ID')
    need(E.proc(live['pid']) == live and E.proc(parent['pid']) == parent, 'Changed GSQ ancestry')
    return live


def _gone(fd):
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    return bool(poll.poll(0))


class TrialPair:
    """Borrow the live supervisor's fresh frontend handle and pin its direct engine.

    check_start is the *external* last-moment proof of stock state, reservation,
    exclusive grant, ownership, hardware, rentals, resources and empty endpoints.
    The native engine is still blocked on stdin at this point. No instance can
    bind a replacement or be reused for a later run.
    """
    def __init__(self, frontend, python_exe, frontend_argv, native_exe, launch_sha256, *, chunk=32):
        self.parent = E.proc(os.getpid())
        need(os.getuid() == os.geteuid() == self.parent['uid'] == 0 and
             re.fullmatch('[0-9a-f]{64}', launch_sha256) and frontend.poll() is None and
             list(frontend.args) == list(frontend_argv) and Path(python_exe).is_absolute() and
             Path(native_exe).is_absolute() and Path(native_exe).name == 'strata-hy4', 'Not the GSQ coordinator')
        self.chunk = chunk
        self.exe, self.cmd = native_exe, [str(native_exe), *candidate.recipe(chunk)['native_args']]
        self.python, self.argv = python_exe, list(frontend_argv)
        self.digest = launch_sha256
        self.owner = frontend
        self.spent = self.released = self.closed = False
        self.handles = ExitStack()
        try:
            self.api_fd = self._pin(frontend.pid)
            self.api = E.proc(frontend.pid)
            self._frontend()
        except BaseException:
            self.close()
            raise

    def _pin(self, pid):
        fd = os.pidfd_open(pid)
        self.handles.callback(os.close, fd)
        need(not _gone(fd), 'GSQ child already exited')
        return fd

    def _frontend(self):
        need(not self.closed and self.parent['pid'] == os.getpid() and not _gone(self.api_fd) and
             self.owner.poll() is None, 'GSQ frontend unavailable')
        return child_proof(self.api, self.parent, self.python, self.argv, self.digest, leader=True)

    def _pair(self):
        api = self._frontend()
        need(not _gone(self.native_fd), 'GSQ engine exited')
        child = child_proof(self.native, api, self.exe, self.cmd, self.digest, leader=False)
        self._frontend()
        return api, child

    def confirm(self, channel, check_start):
        need(not self.spent and not self.closed, 'No GSQ child adoption or second start')
        self.spent = True
        need(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_SEQPACKET,
             'Not a private GSQ release pipe')
        deadline = time.monotonic() + 10
        with channel:
            channel.settimeout(7)
            body = channel.recv(32)
            need(re.fullmatch(rb'child [1-9][0-9]{0,7}', body), 'Invalid GSQ child announcement')
            pid = int(body.split()[1])
            self.native_fd = self._pin(pid)
            self.native = E.proc(pid)
            first = self._pair()
            need(check_start(*first) is True, 'External GSQ start denied')
            need(self._pair() == first and time.monotonic() < deadline, 'Late or changed GSQ start')
            channel.sendall(b'confirmed')
            self.released = True

    def live(self):
        need(self.released and not self.closed, 'No active GSQ trial')
        return self._pair()

    def observe(self, policy, expected_grant, *, idle):
        """Re-prove the commissioning policy on both sides of the HTTP checks.

        A standalone cut requires a held STOP and no stock wrapper. A Hive
        trial instead requires its original RUN, wrapper and operator peers.
        Neither policy accepts an active llama.cpp profile or LAN listener.
        """
        def prove():
            api, engine = self.live()
            check_trial(policy.checkpoint(api, engine), expected_grant,
                        Path('/proc/sys/kernel/random/boot_id').read_bytes(), time.monotonic())
            L.listener(api, ENDPOINT)
            residency(engine)
            need(not H.active_api_connections(llama.LAN[1]) and
                 (not idle or not H.active_api_connections(ENDPOINT[1])), 'Concurrent API client')
            need(self.live() == (api, engine), 'Different trial during observation')

        prove()
        state = L.resources(benchmark=True)
        disk = os.statvfs('/home/user')
        state['disk_bytes'] = disk.f_bavail * disk.f_frsize
        bounds(state['ram_mib'], state['vram_free_mib'], state['temp_c'], state['disk_bytes'])
        check_api(*(json.loads(L.http(ENDPOINT, path)) for path in ('/health', '/v1/status', '/slots')),
                  idle=idle, chunk=self.chunk)
        prove()
        return state

    def drained(self):
        return (self.released and not self.closed and self.owner.poll() is not None and
                _gone(self.api_fd) and _gone(self.native_fd))

    def close(self):
        self.closed = True
        self.handles.close()


def confirm_child(channel, process):
    """Frontend side of one private, inherited AF_UNIX socketpair. No public control endpoint."""
    with channel:
        need(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_SEQPACKET and
             process.poll() is None, 'No active GSQ ownership channel')
        channel.settimeout(11)
        channel.sendall(f'child {process.pid}'.encode('ascii'))
        return channel.recv(32) == b'confirmed' and process.poll() is None
