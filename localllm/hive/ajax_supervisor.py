"""Hive owns the entire Ajax stack. Never adopt a saved process or start a replacement."""
from contextlib import ExitStack
import csv
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import stat
import time

from localllm.core import engine_safety as E, hosting_lifecycle as H
from localllm.hive import ajax_assets as A, ajax_profile as P, hive_profile_switch as S
from localllm.hive import llama_supervisor as L, switch_status as W
from localllm.hive.llama_files import need
from localllm.qwen4.qwen4_release_compare import stock_screen
from localllm.strata.strata_v0213_activation import hardware, GPUS
from scripts import model_storage_guard as guard

RECORD = A.STATE / 'server.json'
OLD_PENDING = Path('/run/hostllm-hy41-to-qwen4.pending')


def capacity(startup=False, *, loading=False, returning=False):
    # Only pre-spawn requires empty cards; retain startup disk, RAM and temperature limits
    # until every child has been checked, including while Jeff is loading.
    readings = L.resources(startup=startup)
    preparing = startup or loading
    minimum = 112 * 1024 if returning else 24576
    need(min(readings['temp_c']) > 0 and max(readings['temp_c']) < (79 if preparing else 80) and
         (not preparing or readings['ram_mib'] >= minimum) and
         shutil.disk_usage(A.ROOT).free > (130 if preparing else 128) << 30,
         'Ajax resource inventory refused')
    return readings


def router_capacity(readings):
    # Before starting a second CUDA context: ~1.67 GiB of Jeff files, driver/workspace
    # allowance and the existing 768 MiB service floor. Not proof of fit under load.
    need(readings['vram_free_mib'][0] >= 3072, 'Insufficient GPU 0 headroom for Jeff; no CPU fallback')


def gpu(children, *, loading=None):
    """Only the current direct child may still be waiting for its CUDA context."""
    minima = {'model': 8192, 'router': 1536}
    expected = {str(children[r]['pid']): r for r in minima if r in children}
    need(len(expected) == len(children.keys() & minima.keys()) and
         ('router' not in children or 'model' in children) and
         (loading is None or loading in children), 'Invalid Ajax GPU child identities')
    text = E.command_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_gpu_memory', '--format=csv,noheader,nounits'])
    for row in csv.reader(text.splitlines(), skipinitialspace=True):
        need(len(row) == 3 and row[0] == GPUS[0] and row[1] in expected and row[2].isascii() and row[2].isdigit(),
             'Unexpected GPU process, device or memory reading')
        role = expected.pop(row[1])
        need(role == loading or int(row[2]) >= minima[role], 'Ajax GPU allocation missing: ' + role)
    need(not set(expected.values()) - {loading}, 'Ajax CUDA owner absent; no CPU fallback')


def owner():
    hardware()
    proof = W.checkpoint(A.PROFILE)
    run = H.RUN.lstat()
    need(proof and S.CURRENT.lstat().st_uid == 0 and run.st_uid == 0 and stat.S_ISREG(run.st_mode) and
         run.st_nlink == 1 and not run.st_mode & 0o022 and W.stamp(run) == proof[1] and
         guard.absent(H.ROOT / 'pause.json') and not L.present(OLD_PENDING) and not S.CUR_MINER.is_symlink() and
         S.CUR_MINER.read_text().strip() == 'custom', 'Hive marker or transfer changed')
    P.package()
    wraps = S.owned_wrappers()
    screen = stock_screen(wraps)
    need(screen and len(wraps) == 1, 'Expected one stock Ajax miner')
    return proof, screen, wraps


def local(sock, path):
    client = http.client.HTTPConnection('localhost', timeout=3)
    client.sock = socket.socket(socket.AF_UNIX)
    client.sock.settimeout(3)
    try:
        client.sock.connect(str(sock))
        client.request('GET', path, headers={'Host': A.LAN[0] + ':7011', 'Connection': 'close'})
        response = client.getresponse()
        need(response.status == 200, 'Agent status unavailable')
        return json.loads(response.read(4097), object_pairs_hook=W._unique_fields)
    finally:
        client.close()


def activity(run):
    stats = local(run / 'broker/status', '/')
    keys = {'active', 'agent_requests', 'ajax-router', 'ajax-think-router', 'last_work_ns'}
    need(type(stats) is dict and stats.keys() == keys and all(type(n) is int and n >= 0 for n in stats.values()),
         'Agent activity unavailable')
    return stats


def checks(run, children):
    L.listener(children['model'], A.BACKEND)
    L.listener(children['router'], A.ROUTER)
    for endpoint in (A.LAN, A.UI):
        L.listener(children['gateway'], endpoint)
    need(W.ready(W.target(A.PROFILE)), 'Ajax API or authenticated agent not ready')
    gpu(children)
    return activity(run)


def receipt_dir(receipt, mark):
    need(receipt['proof'] == [list(s) for s in mark] and receipt['roles'].keys() == set(P.ROLES),
         'Different Ajax run or partial stack')
    name = receipt['name']
    run = A.STATE / name
    need(run.parent == A.STATE and run.name == name and name.startswith('run-'), 'Run directory invalid')
    P.safe_dir(run)
    return run


def authority(mark):
    return tuple(W.stamp(p.lstat()) for p in (A.APPROVAL, claim_path(mark), RECORD))


def idle_owner():
    before = owner()
    P.safe_dir(A.STATE)
    claim = claim_path(before[0])
    evidence = authority(before[0])
    _, claimed, recorded = evidence
    grant = P.authorize_activation()
    need(P.control_json(claim, private=True) == {'case': P.CASE} and recorded[2] >= claimed[2] >= before[0][1][2],
         'Missing claimed Hive RUN')
    receipt = P.control_json(RECORD, private=True)
    need(time.time_ns() - recorded[2] >= 120_000_000_000, 'Allow two minutes after Ajax startup')
    run = receipt_dir(receipt, before[0])
    states = receipt['roles']
    children = {r: L.prove_process(P.Service(r, run), states[r], normal=True) for r in P.ROLES}
    parent = states['model']['parent']
    need(all(states[r]['parent'] == parent and S.belongs_to_wrapper(p, before[2]) for r, p in children.items()) and
         S.inspect_owned_workload() == before[2] and S.llm_processes() == [children['model']], 'Non-Hive or extra jobs')
    counts = checks(run, children)
    last = counts['last_work_ns']
    worked = any(counts[k] for k in ('agent_requests', 'ajax-router', 'ajax-think-router'))
    need(not counts['active'] and (last or not worked) and (not last or time.monotonic_ns() - last >= 120_000_000_000) and
         W.drained(W.target(A.PROFILE)) and not any(H.active_api_connections(p) for p in P.PORTS) and
         activity(run) == counts, 'Close Agent and API clients; wait two minutes')
    need(owner() == before and P.control_json(RECORD, private=True) == receipt and
         P.authorize_activation() == grant and authority(before[0]) == evidence, 'Ajax owner changed at idle check')
    return before, parent, children, counts, evidence


def create(path, data):
    with path.open('xb') as out:
        os.fchmod(out.fileno(), 0o600)
        out.write(json.dumps(data, sort_keys=True).encode('ascii'))
        out.flush()
        os.fsync(out.fileno())
        return W.stamp(os.fstat(out.fileno()))


def claim_path(mark):
    # The claimed item is a genuine Hive RUN, not a supervisor PID. No retries within one RUN.
    raw = json.dumps([Path('/proc/sys/kernel/random/boot_id').read_text(), mark[1]]).encode()
    return A.STATE / ('claim-' + hashlib.sha256(raw).hexdigest())


def boot_claim(mark):
    return create(claim_path(mark), {'case': P.CASE})


def installation_receipt(mark, permit, commission, claimed):
    return {'permit': permit, 'commission': list(commission), 'claim': claim_path(mark).name,
            'claimed': list(claimed), 'proof': [list(s) for s in mark]}


def launch_permission(mark, claimed, published):
    """A late approval cannot rescue an expired or replaced installation window."""
    claim = claim_path(mark)
    commission = normal = None

    def check_claim():
        need(W.stamp(claim.lstat()) == claimed and claimed[2] >= mark[1][2] and
             P.control_json(claim, private=True) == {'case': P.CASE}, 'Hive RUN claim changed')

    check_claim()
    if L.present(A.COMMISSION):
        commission = W.stamp(A.COMMISSION.lstat())
        permit = P.commissioning()
        need(mark[1][2] >= max(commission[2], mark[0][2]), 'Commissioning needs a fresh Hive RUN')
        receipt = installation_receipt(mark, permit, commission, claimed)
        stamp = create(A.SPENT, receipt)
    else:
        normal = W.stamp(A.APPROVAL.lstat())

    def permission():
        nonlocal normal
        check_claim()
        ready = published()
        if ready is not None:
            need(W.stamp(RECORD.lstat()) == ready, 'Ajax server receipt changed')
        else:
            need(not L.present(RECORD), 'Unexpected Ajax server receipt')
        if commission is None:
            need(not L.present(A.COMMISSION), 'Unexpected installation window')
            grant = P.authorize_activation()
            need(W.stamp(A.APPROVAL.lstat()) == normal, 'Normal Ajax approval changed')
            return grant
        need(W.stamp(A.SPENT.lstat()) == stamp and P.control_json(A.SPENT, private=True) == receipt,
             'Installation claim changed')
        promoting = L.present(A.APPROVAL)
        if normal is not None or promoting:
            approval = W.stamp(A.APPROVAL.lstat())
            need(ready is not None and approval[2] >= ready[2], 'Cannot promote a partial Hive run')
            need(P.authorize_activation() == permit['contract'] and W.stamp(A.APPROVAL.lstat()) == approval,
                 'Cannot promote a different runtime')
            if normal is not None:
                need(normal == approval and (not L.present(A.COMMISSION) or W.stamp(A.COMMISSION.lstat()) == commission),
                     'Promoted Ajax authority changed')
                return permit['contract']
            record = P.control_json(RECORD, private=True)
            need(record['proof'] == receipt['proof'] and record['roles'].keys() == set(P.ROLES),
                 'Cannot promote a partial or different Hive run')
        need(P.commissioning(promoting=promoting) == permit and W.stamp(A.COMMISSION.lstat()) == commission,
             'Ajax installation grant changed')
        if promoting:
            normal = approval
        return permit['contract']
    return permission


def wait_for(role, run, job):
    try:
        if role == 'agent':
            auth = local(run / 'agent/ui', '/api/auth/status')
            need(auth.get('configured') is True and auth.get('authenticated') is False and
                 auth.get('signup_enabled') is False, 'Odysseus auth refused')
            return local(run / 'agent/ui', '/api/health')['status'] == 'healthy'
        if role == 'gateway':
            return W.ready(W.target(A.PROFILE))
        endpoint = job.endpoint
        reply = W.get(endpoint, '/health')
        if reply is None:
            return False
        L.listener(job.live(), endpoint)
        if role == 'router':
            need(W.ajax_router_ready(reply), 'Jeff did not load both adapters on the shared base')
        else:
            need(W.ready(W.Target('private', A.PROFILE, 1, A.CTX, endpoint=A.BACKEND)), 'Private Ajax not ready')
            props = W.get(endpoint, '/props')
            meta = W.get(endpoint, '/v1/models')['data'][0]['meta']
            need(W.ajax_geometry(props, meta) and props['endpoint_props'] is False and
                 props['cors_proxy_enabled'] is False, 'Unexpected vision or mutable model properties')
        return True
    except (FileNotFoundError, ConnectionError, TimeoutError, http.client.HTTPException):
        return False


def start_role(role, run, jobs, gate, cleanup):
    gate()
    service = P.Service(role, run)
    job = L.Owned(service, P.CASE, service.LAN)
    # Register ownership before start: on any failure unwind only direct children, in reverse.
    with (run / (role + '.log')).open('xb') as log:
        cleanup.callback(job.stop)
        job.start(log)
    jobs[role] = job
    until = time.monotonic() + 180
    while not wait_for(role, run, job):
        gate(loading=role)
        need(time.monotonic() < until, 'Ajax component load deadline')
        time.sleep(1)
    gate()  # Health alone cannot establish CUDA residency. Check before exposing the next role.
    need(time.monotonic() < until, 'Ajax component load deadline')
    print('[Ajax] ' + role + ' ready', flush=True)


def supervise(controller):
    pending = False

    def cancel(*_):
        nonlocal pending
        pending = True

    def cancelled():
        return pending or L.present(H.STOP) or not H.RUN.is_file()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, cancel)
    limit = time.monotonic() + 12
    while not S.CUR_MINER.is_file() and time.monotonic() < limit and not pending:
        time.sleep(.2)
    jobs = {}
    receipt = None
    with ExitStack() as cleanup:
        L.wait_for_hive_bootstrap(S.owned_wrappers(), cancelled)
        proof = owner()
        lock_paths = (H.ROOT / 'lifecycle.lock', guard.package.LOCK)
        initial = [(p, W.stamp(p.lstat())) for p in lock_paths]

        def same_owner():
            return not cancelled() and owner() == proof and S.belongs_to_wrapper(E.proc(os.getpid()), proof[2])

        # Use only the existing nonblocking lifecycle -> selector locks. A competing
        # operation is a refusal, not a queued launch after the owner goes away.
        with guard.reservation() as locks, ExitStack() as starting:
            def reserved():
                need(locks == initial and all(W.stamp(p.lstat()) == stamp for p, stamp in locks),
                     'Ajax launch lock changed')

            reserved()
            need(same_owner(), 'Not the same live Hive child')
            if not L.present(A.STATE):
                A.STATE.mkdir()
                A.STATE.chmod(0o711)
            P.safe_dir(A.STATE)
            need(not L.present(A.PENDING) and not L.present(RECORD), 'Unresolved Ajax state, no adoption')
            if L.present(A.COMMISSION):
                need(not L.present(A.SPENT) and not list(A.STATE.glob('claim-*')), 'Installation already attempted')
            permission = launch_permission(proof[0], boot_claim(proof[0]), lambda: receipt)
            guard.unused({A.ROOT, A.STATE, A.DATA})

            def verifying():
                reserved()
                need(same_owner() and not L.present(A.PENDING),
                     'Hive or rental state changed during Ajax verification')
                permission()
                capacity(startup=True)
                gpu({})
                need(not cancelled(), 'Ajax verification cancelled')

            assets = P.preflight(permission=permission, check=verifying, parent_link=controller.parent_link)
            guard.unused({A.ROOT, A.STATE, A.DATA})
            verifying()
            for port in P.PORTS:
                E.launch_gate(port)
            need(not S.llm_processes() and E.active_engine() == 'none', 'Other engine present')
            run = A.STATE / ('run-' + secrets.token_hex(10))
            run.mkdir()
            run.chmod(0o711)
            for name in ('agent', 'broker'):
                folder = run / name
                folder.mkdir(mode=0o700)
                os.chown(folder, 1000, 1000)

            def gate(*, loading=None):
                need(same_owner() and (permission(), P.stamps()) == assets,
                     'Hive run or inputs changed')
                if receipt is None:
                    reserved()
                    need(not L.present(A.PENDING), 'Conflicting operation during Ajax startup')
                readings = capacity(startup=not jobs, loading=receipt is None)
                gpu({r: j.live() for r, j in jobs.items()}, loading=loading)
                if loading is None and jobs.keys() == {'model'}:
                    router_capacity(readings)
                need(not cancelled(), 'Ajax cancelled during inspection')

            for role in P.ROLES:
                start_role(role, run, jobs, gate, starting)
            checks(run, {r: j.live() for r, j in jobs.items()})
            gate()
            reserved()
            need(not cancelled() and not L.present(A.PENDING), 'Conflicting operation before publication')
            receipt = create(RECORD, {'proof': proof[0], 'name': run.name, 'roles': {r: j.state for r, j in jobs.items()}})
            cleanup.enter_context(starting.pop_all())
        announced = False
        try:
            while not cancelled():
                gate()
                if not announced:
                    print('[Ajax] Odysseus ready / authenticated / model + Jeff on GPU 0 / 262144 positions', flush=True)
                    announced = True
                for _ in range(10):
                    if cancelled():
                        break
                    time.sleep(.2)
        finally:
            cleanup.close()
            if receipt and W.stamp(RECORD.lstat()) == receipt and all(j.child.poll() is not None for j in jobs.values()):
                RECORD.unlink()
