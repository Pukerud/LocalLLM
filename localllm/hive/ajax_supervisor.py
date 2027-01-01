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
from localllm.hive import llama_files as F, llama_supervisor as L, switch_status as W
from localllm.hive.llama_files import need
from localllm.qwen4.qwen4_release_compare import stock_screen
from localllm.strata.strata_v0213_activation import hardware, GPUS

RECORD = A.STATE / 'server.json'
OLD_PENDING = Path('/run/hostllm-hy41-to-qwen4.pending')


def capacity(startup=False, *, returning=False):
    readings = L.resources(startup=startup)
    minimum = 112 * 1024 if returning else 24576
    need(min(readings['temp_c']) > 0 and max(readings['temp_c']) < (79 if startup else 80) and
         (not startup or readings['ram_mib'] >= minimum) and
         shutil.disk_usage(A.ROOT).free > (130 if startup else 128) << 30,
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
         not L.present(OLD_PENDING) and not S.CUR_MINER.is_symlink() and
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


def checks(run, children):
    L.listener(children['model'], A.BACKEND)
    L.listener(children['router'], A.ROUTER)
    for endpoint in (A.LAN, A.UI):
        L.listener(children['gateway'], endpoint)
    need(W.ready(W.target(A.PROFILE)), 'Ajax API or authenticated agent not ready')
    gpu(children)
    stats = local(run / 'broker/status', '/')
    need(all(type(stats.get(k)) is int and stats[k] >= 0 for k in
             ('active', 'agent_requests', 'ajax-router', 'ajax-think-router', 'last_work_ns')), 'Agent activity unavailable')
    return stats


def idle_owner():
    before = owner()
    grant = P.authorize_activation()
    claim = claim_path(before[0])
    need(F.checked_json(claim, private=True) == {'case': P.CASE} and claim.lstat().st_ctime_ns >= before[0][1][2],
         'Missing claimed Hive RUN')
    receipt = F.checked_json(RECORD, private=True)
    need(receipt['proof'] == json.loads(json.dumps(before[0])) and receipt['roles'].keys() == set(P.ROLES),
         'Different Ajax run or partial stack')
    run = A.STATE / receipt['name']
    need(run.parent == A.STATE and run.name.startswith('run-'), 'Run directory invalid')
    P.safe_dir(run)
    states = receipt['roles']
    children = {r: L.prove_process(P.Service(r, run), states[r], normal=True) for r in P.ROLES}
    parent = states['model']['parent']
    need(all(states[r]['parent'] == parent and S.belongs_to_wrapper(p, before[2]) for r, p in children.items()) and
         S.inspect_owned_workload() == before[2] and S.llm_processes() == [children['model']], 'Non-Hive or extra jobs')
    counts = checks(run, children)
    last = counts['last_work_ns']
    need(not counts['active'] and (not last or time.monotonic_ns() - last >= 120_000_000_000) and
         W.drained(W.target(A.PROFILE)) and not any(H.active_api_connections(p) for p in P.PORTS) and
         local(run / 'broker/status', '/') == counts, 'Close Agent and API clients; wait two minutes')
    need(owner() == before and F.checked_json(RECORD, private=True) == receipt and P.authorize_activation() == grant,
         'Ajax owner changed at idle check')
    return before, parent, children, counts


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
    create(claim_path(mark), {'case': P.CASE})


def launch_permission(mark):
    """Only the original claimed RUN may finish an in-place, independently approved installation."""
    if not L.present(A.COMMISSION):
        return P.authorize_activation
    permit = P.commissioning()
    receipt = {'permit': permit, 'claim': claim_path(mark).name}
    stamp = create(A.SPENT, receipt)
    promoted = False

    def permission():
        nonlocal promoted
        need(W.stamp(A.SPENT.lstat()) == stamp and F.checked_json(A.SPENT, private=True) == receipt,
             'Installation claim changed')
        if promoted or L.present(A.APPROVAL):
            grant = P.authorize_activation()
            need(grant == permit['contract'], 'Cannot promote a different runtime')
            promoted = True
            return grant
        need(P.commissioning() == permit, 'Ajax installation grant changed')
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
            need(meta['n_ctx_train'] == meta['n_ctx'] == A.CTX and
                 props['modalities']['vision'] is True and props['endpoint_props'] is False and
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
    print('[Ajax] ' + role + ' ready', flush=True)


def supervise():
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
        with H.launch_reservation():
            L.wait_for_hive_bootstrap(S.owned_wrappers(), cancelled)
            proof = owner()
            need(not cancelled() and S.belongs_to_wrapper(E.proc(os.getpid()), proof[2]), 'Not a live Hive child')
            if not L.present(A.STATE):
                A.STATE.mkdir()
                A.STATE.chmod(0o711)
            P.safe_dir(A.STATE)
            need(not L.present(A.PENDING) and not L.present(RECORD), 'Unresolved Ajax state, no adoption')
            boot_claim(proof[0])
            permission = launch_permission(proof[0])
            assets = P.preflight(permission=permission)
            capacity(startup=True)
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
                need(not cancelled() and proof == owner() and (permission(), P.stamps()) == assets,
                     'Hive run or inputs changed')
                readings = capacity()
                gpu({r: j.live() for r, j in jobs.items()}, loading=loading)
                if loading is None and jobs.keys() == {'model'}:
                    router_capacity(readings)

            for role in P.ROLES:
                start_role(role, run, jobs, gate, cleanup)
            gate()
            checks(run, {r: j.live() for r, j in jobs.items()})
            receipt = create(RECORD, {'proof': proof[0], 'name': run.name, 'roles': {r: j.state for r, j in jobs.items()}})
        print('[Ajax] Odysseus ready / authenticated / model + Jeff on GPU 0 / 262144 positions', flush=True)
        try:
            while not cancelled():
                gate()
                for _ in range(10):
                    if cancelled():
                        break
                    time.sleep(.2)
        finally:
            cleanup.close()
            if receipt and W.stamp(RECORD.lstat()) == receipt and all(j.child.poll() is not None for j in jobs.values()):
                RECORD.unlink()
