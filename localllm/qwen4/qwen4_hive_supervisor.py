#!/usr/bin/env python3
"""Normal Hive-only wrapper for Qwen4. No power, service, renter or arbitrary PID action."""
import hashlib
import os
import secrets
import signal
import subprocess
import time

from localllm.core import engine_safety as E
from localllm.core import hosting_lifecycle as H
from localllm.hive import hive_profile_switch as S
from localllm.qwen4 import qwen4_heretic_profile as P
from localllm.strata import strata_launcher as L
from localllm.strata import strata_v0213_activation as A


def coordinate():
    if os.geteuid()!=0 or os.readlink(S.CURRENT)!='profiles/'+P.HIVE_PROFILE:
        raise E.SafetyError('Qwen4 wrapper requires normal root-owned Hive selection')
    grant=P.authorize_activation()
    commissioning=grant['phase']=='hive-commissioning'
    case=grant['case']
    port=P.BENCH_PORT if commissioning else 8080
    root=P.case_state(case,commissioning)
    version, source, _=P.case_runtime(case)
    P.preflight(case=case)
    A.hardware();E.launch_gate(port)
    if P.authorize_activation()!=grant:raise E.SafetyError('Hive commissioning grant changed before the wrapper start')
    if H.read_lease() is not None or E.active_engine()!='none' or not H.RUN.is_file() or H.RUN.is_symlink() or H.STOP.exists() or H.STOP.is_symlink():
        raise E.SafetyError('Hive marker/lease/ownership gate refused; nothing was stopped')
    os.umask(0o022)
    pending=False
    case_error=None
    token=secrets.token_hex(24)
    signed=hashlib.sha256(token.encode()).hexdigest()
    # Do not use a secret from an inherited environment. The per-run token only exists for this owned family.
    env=P.cpu_environment();env.pop('CUDA_VISIBLE_DEVICES')
    env.update(STRATA_STATE_ROOT=str(root),HIVE_STRATA_LAUNCH_ID=token)
    base=['/usr/sbin/runuser','-u','user','--','/usr/bin/python3','-B',str(P.REPO/'qwen4_heretic_strata_launcher.py')]
    def signal_request(_sig,_frame):
        nonlocal pending
        pending=True
    for s in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(s,signal_request)
    if not pending and not H.STOP.exists():
        if case in P.Pair.CASES:
            from localllm.qwen4.qwen4_release_compare import stock_screen
            until=time.monotonic()+15
            while not os.path.lexists(S.CUR_MINER) and time.monotonic()<until and not pending:
                time.sleep(.15)
            wrappers=S.inspect_owned_workload()
            if (pending or not commissioning or P.authorize_activation()!=grant or not stock_screen(wrappers)
                    or not S.belongs_to_wrapper(E.proc(os.getpid()),wrappers)):
                raise E.SafetyError('Missing exact Qwen4 source-pair commissioning owner')
            E.launch_gate(8080)
            P.Pair.attempt(grant,signed,create=True)
            if pending or os.path.lexists(H.STOP):
                raise E.SafetyError('Source-pair launch cancelled; no second attempt')
        job=subprocess.Popen(base+['--start'],env=env)
    else:
        return 0
    locked_identity=None
    poll_at=0.
    stopping=False
    while job.poll() is None:
        if pending or H.STOP.exists():
            stopping=True
        elif time.monotonic()>=poll_at:
            try:
                A.hardware()
                E.docker_empty()
            except (E.SafetyError,OSError,subprocess.SubprocessError) as exc:
                print('[llm-hosting] yielding only Qwen4:',str(exc),flush=True)
                case_error=exc
                stopping=True
            poll_at=time.monotonic()+5
        path=root/'server.json'
        try:
            state=P.checked_json(path,1000,private=True)
        except FileNotFoundError:
            state=None
        if state is not None:
            ident=state.get('identity',{})
            live=E.proc(ident.get('pid',0))
            if live is not None and (state.get('profile'),state.get('runtime_version'),state.get('source_commit'),state.get('recipe'),state.get('port'),state.get('hive_launch_id_sha256'),ident.get('uid'))==(P.PROFILE,version,source,case,port,signed,1000):
                L._verified_hive_process_parent(ident,token,state.get('hive_launcher_identity'))
                if locked_identity and not E.same_process(locked_identity,ident):
                    raise E.SafetyError('Qwen4 frontend birth/executable/argv changed; no replacement stop')
                if locked_identity is None:
                    locked_identity=ident
                    print('[llm-hosting] normal Hive-owned Qwen4 frontend and parent verified.',flush=True)
                if stopping:
                    # The UID1000 stop CLI rechecks the token/identity and pidfd family under its lock.
                    res=subprocess.run(base+['--stop'],env=env,timeout=95)
                    if res.returncode:
                        raise E.SafetyError('Exact Qwen4 owned stop not confirmed')
                    job.wait(timeout=35)
                    break
        if stopping and not H.STOP.exists():
            # Checkpoint for the launcher waiting on the launch reservation or hashing before spawn.
            # E/H marker validation before Popen remains authoritative. Never signal an unknown job.
            fd=os.open(H.STOP,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o644)
            with os.fdopen(fd,'w') as f:f.write('1\n')
        time.sleep(.5)
    rc=job.poll()
    if case_error or (rc and not pending and not stopping):
        if not H.STOP.exists() and not H.STOP.is_symlink():
            fd=os.open(H.STOP,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o644)
            with os.fdopen(fd,'w') as f:f.write('1\n')
        print('[llm-hosting] owned Qwen4 run ended; no automatic retry.',flush=True)
        return 1
    return 0


if __name__=='__main__':
    try:raise SystemExit(coordinate())
    except (OSError,ValueError,KeyError,subprocess.SubprocessError,E.SafetyError) as exc:
        print('[llm-hosting] BLOCKED:',exc,flush=True);raise SystemExit(1)
