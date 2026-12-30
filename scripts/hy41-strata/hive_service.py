"""Normal Hive service for the qualified GSQ build. Never operates the miner or admission.

Only a separately issued, exact normal approval can select this route. Each real
Hive RUN gets at most one launch. A failed startup never loops over the model.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import select
import signal
import socket
import stat
import time
import traceback

import backoff as b
import commission as m
from commission import E, H, L, Q, S, need, seal
from handoff import TrialPair, check_api, residency
from hive_trial import host
from localllm.models.hy41 import audio, supervisor as fixed
from publish import PIN

LAN = ('192.168.1.69', 8080)
APPROVAL = fixed.STRATA_APPROVAL
FRONT = m.c.HERE / 'lan_http.py'
PLAN = m.c.recipe(32)


def contract(proof):
    """Data only. No trial receipt, process identity or caller-selected launch flags."""
    need(not fixed.TRIAL_ONLY and PIN == seal.host_review.PIN and LAN == m.llama.LAN and
         APPROVAL == seal.HOME / 'normal-hive.json' and seal.HOME.name.endswith('-' + PIN[:8]) and
         type(proof.get('retained')) is str and re.fullmatch('[0-9a-f]{64}', proof['retained']),
         'wrong normal service location or incomplete review')
    return dict(schema=2, phase='normal-hive', engine='strata-hy4-gsq-dual', profile=m.c.MODEL,
                revision=m.c.REV, endpoint=list(LAN), chunk=32, context=[1048576, 1048576],
                boot_sha256=proof['boot'], inventory_sha256=PIN, model_sha256=m.inventory(proof['model']),
                supervisor_sha256=proof['policies'], runtime_sha256=proof['release'],
                retained_sha256=proof['retained'], deps_sha256=m.DEP_PIN, plan_sha256=m.inventory(PLAN))


def permission(expected):
    record = m.files.checked_file(APPROVAL, 0)
    need(stat.S_IMODE(record.st_mode) == 0o644 and record.st_size < 4096 and
         m.inventory(m.files.checked_json(APPROVAL)) == m.inventory(expected) and
         seal.stamp(record) == seal.stamp(APPROVAL.lstat()), 'missing or changed normal Strata grant')
    return seal.stamp(record)


def snapshot(worker):
    proof = b.running(normal=True)
    need(fixed.ADDRESS[1:] not in Path('/proc/net/unix').read_bytes(), 'commissioning peer exists')
    proof['ancestry'] = b.chain(proof['runner'], worker, normal=True)
    proof['release'] = m.inventory(seal.release_stamp())
    proof['approval'] = permission(contract(proof))
    return proof


def attempt_path(proof):
    root = Path('/run')
    seal.root_dir(root)
    name = m.inventory([proof['boot'], proof['mark'][1]])
    return root / ('localllm-gsq-attempt-' + name)


def check_unclaimed(proof):
    """Read-only pregrant check, not authority. Require the same proof around the full audit.

    The final check must be under both locks within the separately supervised
    permission transaction. Only claim() in the genuine Hive child can consume a RUN.
    """
    contract(proof)
    b.empty(pregrant=True)
    need(not L.present(attempt_path(proof)) and fixed.ADDRESS[1:] not in Path('/proc/net/unix').read_bytes(),
         'used RUN or commissioning peer')
    b.phase(proof, pregrant=True)
    need(not L.present(attempt_path(proof)) and fixed.ADDRESS[1:] not in Path('/proc/net/unix').read_bytes(),
         'pregrant boundary changed')


def claim(proof):
    # Negative interlock only, under the lifecycle + selection locks. No reusable authority.
    # A later OctaSpace start has its own genuine RUN inode/ctime and must pass every check again.
    path = attempt_path(proof)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    os.close(fd)
    return path, seal.stamp(m.files.checked_file(path, 0, private=True))


def verify_api(api, native, *, idle=False):
    L.listener(api, LAN)
    residency(native)
    counts = check_api(*(json.loads(L.http(LAN, p)) for p in ('/health', '/v1/status', '/slots')), idle=idle)
    L.listener(api, LAN)
    return counts


def launch_gate(port):
    """Normal HY4 equivalent of E.launch_gate; never change shared sealed policy."""
    audio.docker_clear()
    need(not H.gpu_jobs(), 'GPU work present before normal launch')
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('0.0.0.0', port))
    audio.docker_clear()


def coordinate(worker):
    need(not fixed.TRIAL_ONLY and worker['cmd'] == fixed.SERVICE and worker['uid'] == 0,
         'not an approved normal service')
    L.wait_for_hive_bootstrap(S.owned_wrappers(), lambda: L.present(H.STOP))
    with Q.selector_reservation():
        proof = snapshot(worker)
        m.processes()
        m.empty_port(LAN[1])
        m.resources(startup=True)
        path, stamp = claim(proof)
    cancelled = False

    def checkpoint(api=None, native=None):
        need(not cancelled and snapshot(worker) == proof and seal.stamp(path.lstat()) == stamp,
             'normal stock run or permission lost')
        m.processes(api, native)
        audio.docker_clear()
        need(not cancelled, 'cancelled by Hive')

    def release(api, native):
        checkpoint(api, native)
        m.empty_port(LAN[1])
        m.resources(startup=True)
        need(not H.gpu_jobs(), 'unowned GPU work before release')
        audio.docker_clear()
        b.exclusive(normal=True)
        need(not cancelled and m.W.checkpoint(m.llama.PROFILE, hy41_normal=True) == proof['mark'] and
             b.chain(proof['runner'], worker, normal=True) == proof['ancestry'], 'lost RUN before CUDA release')
        return True

    def cancel(*_):
        nonlocal cancelled
        cancelled = True

    # No launch lock or GPU use while verifying the full input set. On death of this
    # process the private audit child is linked by PDEATHSIG. It also checks rentals.
    print('[llm-hosting] Strata GSQ: verifying sealed runtime and model bytes', flush=True)
    m.audit(PIN, normal=True)
    verified = time.monotonic()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, cancel)
    start, child_start = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    control, child_control = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    pair = owner = None
    with start, child_start, control, child_control:
        try:
            with Q.selector_reservation():
                checkpoint()
                m.resources(startup=True)
                launch_gate(m.ENDPOINT[1])
                launch_gate(LAN[1])
                need(time.monotonic() - verified < 90 and not cancelled, 'stale preflight')
                argv = [str(seal.PYTHON), '-ISB', str(FRONT), 'serve.server', str(child_start.fileno()),
                        str(child_control.fileno())]
                token = secrets.token_hex(24)
                owner, argv = m.spawn_owned(argv, PLAN, child_start, child_control, token)
                child_start.close()
                child_control.close()
                pair = TrialPair(owner, seal.PYTHON, argv, seal.NATIVE, hashlib.sha256(token.encode()).hexdigest())
                pair.confirm(start, release)
            print('[llm-hosting] Strata GSQ: loading on four GPUs', flush=True)
            control.settimeout(6)
            while True:
                api, native = pair.live()
                checkpoint(api, native)
                m.resources()
                L.gpu_owner(native, all_cards=False)
                need(time.monotonic() - verified < 300, 'load timeout')
                if select.select([control], [], [], 1)[0]:
                    need(control.recv(32) == b'primed', 'missing native primer')
                    break
            residency(native)
            m.empty_port(LAN[1])
            checkpoint(*pair.live())
            control.sendall(b'normal-lan')
            need(control.recv(32) == b'listening', 'missing normal listener')
            first = True
            while not cancelled:
                api, native = pair.live()
                checkpoint(api, native)
                m.resources()
                verify_api(api, native)
                need(pair.live() == (api, native), 'changed normal pair')
                control.sendall(b'live')
                need(control.recv(32) == b'live', 'lost frontend')
                if first:
                    print('[llm-hosting] Strata GSQ ready: LAN 8080, four GPUs, 2 x 1048576, vision', flush=True)
                    first = False
                if select.select([control], [], [], 1)[0]:
                    raise E.SafetyError('unexpected control activity')
        finally:
            start.close()
            child_start.close()
            child_control.close()
            if pair is not None:
                try:
                    m.drain(pair, control, abort=True)
                finally:
                    pair.close()
            elif owner is not None:
                control.close()
                owner.wait(timeout=15)


def entry():
    try:
        coordinate(host())
    except Exception as exc:
        # Never print client input, service output, authority material or identities to miner logs.
        lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__)[-6:]]
        print('[llm-hosting] Strata GSQ stopped:', type(exc).__name__, lines, flush=True)
        raise SystemExit(1) from None
