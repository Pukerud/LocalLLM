#!/usr/bin/env python3
"""Foreground [25] <-> [29] only. No adoption, fallback miner, recovery loop or marker writes."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import select
import socket
import sys
import time

if __name__ == '__main__':
    if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and
            sys.pycache_prefix == '/dev/null' and Path(__file__).resolve() == Path('/opt/hostllm-ajax2/scripts/ajax.py')):
        sys.exit('Use the installed isolated Ajax entrypoint.')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import hy41_to_qwen4 as stock

if __name__ == '__main__' and os.geteuid() == 0:
    # Never resolve worker state using a caller-provided owner, lease path or loader.
    os.environ.clear()
    os.environ.update(HOME='/home/user', USER='root', LOGNAME='root', PATH='/usr/sbin:/usr/bin:/sbin:/bin',
                      HOSTLLM_STATE_ROOT='/home/user/.local/state/hostllm', QWEN38_OWNER_USER='user',
                      CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void')
    stock.sources(stock.ROOT, stock.KIT)

from scripts import model_storage_guard as guard
from localllm.core import engine_safety as E, hosting_lifecycle as H
from localllm.hive import ajax_assets as A, ajax_profile as P, ajax_supervisor as V
from localllm.hive import hive_profile_switch as S, llama_supervisor as L, switch_status as W
from localllm.hive.llama_files import need
from localllm.qwen4 import qwen4_release_compare as Q

QWEN = stock.TARGET


def route(mode, source, target):
    need((mode == 'stop' and source == A.PROFILE and target is None) or
         (mode in ('select', 'switch') and (source, target) in ((QWEN, A.PROFILE), (A.PROFILE, QWEN))),
         'Only Qwen4 .74 and Ajax have a reviewed transfer')


def identity(m, source):
    need(not any(L.present(path) for path in (stock.INTENT, S.JOURNAL, H.ROOT / 'pause.json')) and
         os.readlink(S.CURRENT) == 'profiles/' + source and not S.CURRENT.lstat().st_uid,
         'Pending transfer or changed Hive pointer')
    # Include both directory entries across the long preflights, not just the
    # descriptors opened later under stock.locked(). Neither may be replaced.
    locks = tuple(W.stamp(p.lstat()) for p in (m.STATE / 'lifecycle.lock', m.package.LOCK))
    return stock.target(m), W.stamp(S.CURRENT.lstat()), m.Q.P.boot(), locks


def cold(m, source):
    snapshot = identity(m, source)
    need(not S.inspect_owned_workload() and not S.llm_processes() and not m.native_processes() and
         not any(L.present(path) for path in (H.RUN, H.STOP, S.CUR_MINER, S.JOURNAL, V.RECORD)) and
         not H.gpu_jobs() and H.read_lease() is None, 'Not an inactive, drained host')
    Q.stock_screen({})
    # The stock process list does not recognize a partial Python router or sandbox.
    guard.unused({A.ROOT, A.STATE, A.DATA})
    for port in P.PORTS:
        E.launch_gate(port)
        need(not H.active_api_connections(port), 'A model or agent connection is still active')
    need(identity(m, source) == snapshot and not any(L.present(p) for p in (H.RUN, H.STOP, S.CUR_MINER)) and
         E.active_engine() == 'none' and not H.gpu_jobs(), 'Machine changed during drain')
    return snapshot


def qwen_idle(now, metrics):
    # Do not mistake the gap between two agent steps for an inactive user.
    live = metrics['live']
    engine = metrics['engine']
    need(type(engine) is dict and type(live) is dict and
         engine.get('model') == QWEN and engine.get('version') == '0.1.74' and
         type(engine.get('max_context')) is int and engine['max_context'] == 1048576 and
         live.get('state') == 'idle' and 'phase' in live and live['phase'] is None and
         type(live.get('parallel')) is int and live['parallel'] == 4 and type(live.get('slots')) is list and
         len(live['slots']) == 4 and all(type(s) is dict and type(s.get('slot')) is int and
                                         s.get('state') == 'idle' for s in live['slots']) and
         {s['slot'] for s in live['slots']} == set(range(4)) and all(type(live.get(k)) is int and not live[k]
         for k in ('running', 'queued', 'waiting', 'admitting', 'outside_slots')), 'Qwen4 still in use or wrong service')
    last = metrics['requests']
    count = metrics['totals']['requests']
    need(type(metrics.get('time')) in (int, float) and abs(now - metrics['time']) < 10 and
         type(count) is int and type(last) is list and len(last) <= count and (not count or last) and
         all(type(row) is dict and type(row.get('time')) in (int, float) and 0 < row['time'] <= now - 120
             for row in last),
         'Qwen4 used recently or accounting incomplete; leave it running')
    return count


def qwen_count():
    raw = W.get(W.LOCAL, '/metrics')
    need(raw and time.time() - H.RUN.lstat().st_ctime >= 120, 'Missing metrics or newly started Qwen4')
    return qwen_idle(time.time(), json.loads(raw, object_pairs_hook=W._unique_fields))


def live(m, source):
    snapshot = identity(m, source)
    if source == QWEN:
        mark, screen, wrappers, leader, family, token = guard.online_owner()
        count = qwen_count()
        need(not any(H.active_api_connections(p) for p in P.PORTS), 'Client or private service still active')
        for port in P.PORTS[1:]:
            m.empty_port(port)
        extra = mark, token, count
        processes = [screen, *wrappers.values(), leader, *family]
    else:
        (mark, screen, wrappers), parent, children, counts, evidence = V.idle_owner()
        extra = mark, counts, evidence
        processes = [screen, *wrappers.values(), parent, *children.values()]
    # Include intermediate stock miner-run, launcher and supervision processes for pidfd drainage.
    family = {p['pid']: p for p in processes}
    for child in processes:
        for _ in range(16):
            need(child and E.proc(child['pid']) == child, 'Process changed during Hive inspection')
            if child == screen:
                break
            child = E.proc(child['ppid'])
            need(child is not None, 'Lost stock parent')
            family[child['pid']] = child
        else:
            raise E.SafetyError('Incomplete stock ancestry')
    return snapshot, extra, family


def foreground():
    need(os.isatty(0) and os.isatty(1) and os.tcgetpgrp(0) == os.getpgrp(), 'Keep the operator terminal in front')


def last_activity(source, extra):
    # A short request can start and finish during the final lock and client checks.
    if source == QWEN:
        need(qwen_count() == extra[2], 'New Qwen4 activity; no stop')
    else:
        mark, counts, evidence = extra
        run = V.receipt_dir(P.control_json(V.RECORD, private=True), mark)
        need(V.activity(run) == counts and V.authority(mark) == evidence,
             'New Ajax activity or authority; no stop')
    need(not any(H.active_api_connections(p) for p in P.PORTS), 'New connection; no stop')


def quiet_stop(m, source, before, locks):
    with ExitStack() as stack:
        fds = []
        for pid in before[2]:
            fd = os.pidfd_open(pid)
            stack.callback(os.close, fd)
            fds.append(fd)
        need(live(m, source) == before, 'Ownership, client or workload changed; no stop')
        for lock in locks:
            lock()
        need(not select.select(fds, [], [], 0)[0] and not any(H.active_api_connections(p) for p in P.PORTS),
             'Client arrived or owner exited')
        mark = before[1][0][0] if source == QWEN else before[1][0]
        need(W.checkpoint(source) == mark and not L.present(stock.INTENT) and
             not any(H.active_api_connections(p) for p in P.PORTS) and not select.select(fds, [], [], 0)[0],
             'External Hive or client activity')
        E.docker_empty()
        last_activity(source, before[1])
        foreground()
        need(not select.select(fds, [], [], 0)[0] and W.checkpoint(source) == mark, 'Lost owner before stop')
        stock.stock(m, 'stop', '60')
        stock.wait_for_exit(m, fds)
    need(cold(m, source) == before[0], 'Hive state changed; no follow-on action')


def choose(m, source, dest, expected, *, commissioning=False):
    need(cold(m, source) == expected, 'Changed inactive worker')
    if dest == A.PROFILE:
        P.package()
        if commissioning:
            need(not L.present(A.SPENT), 'Initial commissioning has already been attempted')
            P.commissioning()
        else:
            P.authorize_activation()
    else:
        need(dest == QWEN and S.q4h.authorize_activation() == S.q4h.contract(stock.CASE), 'No stock Qwen4 approval')
    tmp = S.CURRENT.with_name('.ajax-next-' + os.urandom(12).hex())
    tmp.symlink_to('profiles/' + dest)
    need(identity(m, source) == expected and not any(L.present(p) for p in (H.RUN, H.STOP, S.CUR_MINER)),
         'New Hive state while selecting')
    E.docker_empty()
    os.replace(tmp, S.CURRENT)
    fd = os.open(S.CURRENT.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    after = cold(m, dest)
    need(after[0] == expected[0] and after[2:] == expected[2:], 'Coordination changed after selection')
    return after


def expired_snapshot(m):
    """Post-failure evidence only. Never infer inactivity from a missing API."""
    need(all(guard.absent(p) for p in (A.PENDING, A.APPROVAL, V.RECORD)), 'Pending transfer, normal grant or receipt')
    P.safe_dir(A.STATE)
    P.package()
    commission = W.stamp(A.COMMISSION.lstat())
    permit = P.installation_record()
    need(time.monotonic_ns() >= permit['start'] + P.WINDOW_NS, 'Installation window still open')
    spent = W.stamp(A.SPENT.lstat())
    receipt = P.control_json(A.SPENT, private=True)
    current, run = receipt['proof']
    need(all(type(row) is list and len(row) == 3 and all(type(v) is int and v >= 0 for v in row)
             for row in (current, run)), 'Invalid installation proof')
    claim = V.claim_path((current, run))
    claimed = W.stamp(claim.lstat())
    need(spent[2] >= claimed[2] >= run[2] >= max(commission[2], current[2]) and
         P.control_json(claim, private=True) == {'case': P.CASE} and list(A.STATE.glob('claim-*')) == [claim] and
         receipt == V.installation_receipt((current, run), permit, commission, claimed),
         'Incomplete or different installation claim')
    snapshot = cold(m, A.PROFILE)
    need(list(snapshot[1]) == current, 'Selection changed after commissioning')
    V.capacity(startup=True, returning=True)
    need(all(guard.absent(p) for p in (A.PENDING, A.APPROVAL, V.RECORD, H.RUN, H.STOP, S.CUR_MINER)) and
         H.service_state() == 'active', 'New control state during inspection')
    E.docker_empty()
    need(all(W.stamp(p.lstat()) == stamp for p, stamp in
             ((A.COMMISSION, commission), (A.SPENT, spent), (claim, claimed))), 'Installation evidence changed')
    return snapshot, receipt, spent


def review_expired(m):
    # Do not stop an unhealthy service, touch a grant, consume evidence, select or start.
    before = expired_snapshot(m)
    with guard.reservation() as locks:
        need(expired_snapshot(m) == before and all(W.stamp(p.lstat()) == stamp for p, stamp in locks),
             'Worker or lock changed during inspection')
    print('[Ajax] Expired installation and inactive worker observed. No recovery authorized or performed.')


def transaction(m, mode, source, dest):
    route(mode, source, dest)
    need(not L.present(A.PENDING), 'Prior Ajax interruption: manual inspection required')
    need(not L.present(A.COMMISSION), 'Ajax commissioning in progress')
    before = cold(m, source) if mode == 'select' else live(m, source)
    if dest == A.PROFILE:
        approval = W.stamp(A.APPROVAL.lstat())
        guard.unused({A.ROOT, A.STATE, A.DATA})

        def unchanged():
            # cold() also scans open files; the verifier itself holds an input descriptor.
            # Repeat that full scan after its exit, never exclude a PID from the scan.
            if mode == 'select':
                guard.idle()
                current = identity(m, source)
                need(guard.absent(H.STOP) and guard.absent(S.CUR_MINER), 'New Hive control activity')
                for port in P.PORTS[1:]:
                    m.empty_port(port)
            else:
                foreground()
                current = live(m, source)
            V.capacity(startup=mode == 'select', loading=True)
            need(current == before and guard.absent(A.PENDING) and guard.absent(A.COMMISSION) and
                 W.stamp(A.APPROVAL.lstat()) == approval, 'Hive, usage or authority changed during Ajax verification')
        grant = P.preflight(check=unchanged, parent_link=m.parent_link)
        guard.unused({A.ROOT, A.STATE, A.DATA})
        if mode == 'select':
            need(cold(m, source) == before, 'Inactive worker changed during Ajax verification')
    if dest:
        S.q4h.preflight(case=stock.CASE, full=True)
        stock.sources(stock.ROOT, stock.KIT)
    with stock.locked(m, m.STATE / 'lifecycle.lock', 0o644) as lifecycle, stock.locked(m, m.package.LOCK, 0o600) as selector:
        if dest == A.PROFILE:
            # A reader or resource change during the rollback audit must block the
            # operation before the interruption record or any stock stop request.
            guard.unused({A.ROOT, A.STATE, A.DATA})
            P.package()
            if mode == 'switch':
                V.capacity(loading=True)
            need((P.authorize_activation(), P.stamps()) == grant and W.stamp(A.APPROVAL.lstat()) == approval,
                 'Ajax inputs changed before switch')
        if mode != 'select':
            need(live(m, source) == before, 'Miner or usage changed during validation')
            foreground()
        else:
            need(cold(m, source) == before, 'Inactive state changed')
            V.capacity(startup=True, returning=dest == QWEN)
        lifecycle()
        selector()
        need(guard.absent(A.COMMISSION), 'New Ajax commissioning window')
        pending = V.create(A.PENDING, {'from': source, 'to': dest, 'mode': mode})

        def pinned():
            if mode != 'select':
                foreground()
            lifecycle()
            selector()
            need(W.stamp(A.PENDING.lstat()) == pending and guard.absent(A.COMMISSION), 'Transfer authority changed')
            if dest == A.PROFILE:
                need((P.authorize_activation(), P.stamps()) == grant and W.stamp(A.APPROVAL.lstat()) == approval,
                     'Ajax approval or inputs changed')

        if mode != 'select':
            quiet_stop(m, source, before, (pinned,))
        if dest:
            pinned()
            if mode == 'switch':
                V.capacity(startup=True, returning=dest == QWEN)
            changed = choose(m, source, dest, before if mode == 'select' else before[0])
            if mode == 'switch':
                need(cold(m, dest) == changed, 'External launch; no start')
                V.capacity(startup=True, returning=dest == QWEN)
                pinned()
                E.docker_empty()
                need(H.service_state() == 'active' and not any(L.present(p) for p in (H.RUN, H.STOP, S.CUR_MINER)),
                     'External Hive activity before start')
                stock.stock(m, 'start')
        pinned()
        A.PENDING.unlink()
    print('[Ajax] Stock operation completed. Verify readiness independently.')


def main(args):
    os.umask(0o077)
    if len(args) == 2 and args[0] == 'verify' and os.getuid() == os.geteuid() == 1000:
        with socket.socket(fileno=int(args[1])) as channel:
            P.verify_bytes(channel)
        return
    need(os.getuid() == os.geteuid() == 0 and os.uname().nodename == 'OctaSpace-WorkerFifteen', 'Wrong worker')
    if args == ['check']:
        P.package()
        P.authorize_activation()
        return
    if args[:1] in (['stop'], ['switch']):
        foreground()
    service = stock.controller()
    if args == ['supervise']:
        V.supervise(service.m)
    elif args == ['review-expired']:
        review_expired(service.m)
    elif args == ['stop']:
        transaction(service.m, 'stop', A.PROFILE, None)
    elif len(args) == 3 and args[0] in ('switch', 'select'):
        transaction(service.m, *args)
    else:
        raise E.SafetyError('Unknown Ajax action')


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (Exception, KeyboardInterrupt) as exc:
        reason = str(exc) if isinstance(exc, (stock.Hold, E.SafetyError)) else type(exc).__name__
        sys.exit('[Ajax] HOLD: ' + reason + '. Inspect before any new action.')
