#!/usr/bin/env python3
"""One fresh operator-authorized, qualified Qwen4 Hive LAN check, with [24] restored.

The old run's data attest to the recipe only. A fresh exact root permit and all
live hardware, renter, listener and ownership checks are required to switch.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import time

import commission_qwen4_hive as C
import engine_safety as E
import hive_profile_switch as S
import hosting_lifecycle as H
import qualify_qwen4_heretic as Q
import qwen4_heretic_profile as P
import qwen4_heretic_strata_launcher as L

CASE = 'recover-2gpu'
PORT = 8080


def contract_digest(contract):
    return hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def qualification(run):
    if not re.fullmatch(r'hive-loopback-[0-9a-f]{12}',run):
        raise E.SafetyError('A specific verified current-boot loopback run is required')
    observed=P.checked_json(Q.PRIVATE/(run+'-recipe-observation.private.json'),0,private=True)
    contract=P.contract(CASE)
    if (observed.get('run'),observed.get('boot'),observed.get('case'),observed.get('normal_contract_sha256'))!=(
            run,P.boot(),CASE,contract_digest(contract)):
        raise E.SafetyError('Current boot or exact approved recipe differs; no start')
    closed=P.checked_json(Q.PRIVATE/(run+'-closed.json'),0,private=True)
    if (closed.get('case'),closed.get('loopback_only'),closed.get('error'),closed.get('selection_restored'),
            closed.get('completed_modes'))!=(CASE,True,None,True,[mode for mode,_ in C.RECOVERY_MODES[CASE]]):
        raise E.SafetyError('Commissioning did not finish and restore [24]; no grant')
    work=Q.CAL/run
    long=P.checked_json(work/'recovery-near1m.json',1000,private=True)
    soak=P.checked_json(work/'soak.json',1000,private=True)
    row=long.get('1021000',{});follow=row.get('followup',{})
    ok=long.get('completed') is True and 1_020_000<=row.get('p',0)<P.CONTEXT and row.get('finish')=='stop'
    ok=ok and row.get('timings',{}).get('cache_n')==0 and follow.get('finish')=='stop' and follow.get('timings',{}).get('cache_n',0)>=.99*row['p']
    if (not ok or soak.get('completed') is not True or soak.get('duration_s',0)<1800 or len(soak.get('cycles',[]))<60 or
            any(c.get('finish')!='stop' or c.get('content','').strip()!='63' for c in soak['cycles'])):
        raise E.SafetyError('Both cold/cached near-1M and 30-minute ordinary-load soak must pass')
    return contract


def state():
    s=Q.state(P.STATE_HOME)
    if s is not None and (s.get('recipe'),s.get('profile'),s.get('port'),s.get('runtime_version'),s.get('hive_commissioning'))!=(
            CASE,P.PROFILE,PORT,P.VERSION,False):
        raise E.SafetyError('A different normal Qwen4 session appeared; no adoption')
    return s


def rollback(identity):
    until=time.monotonic()+100
    while True:
        with H.launch_reservation():
            C.gate(C.TARGET)
            wrappers=S.inspect_owned_workload();st=state()
            if st:
                if identity is None or not E.same_process(identity,st['identity']):
                    raise E.SafetyError('Not the same proved LAN frontend; no replacement stop')
                Q.token_proof(st,wrappers,PORT)
                ready=C.idle_metrics(L.local_get('metrics',PORT)['live'],1) and not H.active_api_connections(PORT)
            else:
                ready=not (wrappers or S.llm_processes() or H.gpu_jobs())
            if ready:
                S.switch_profile(Q.OLD)
                if os.readlink(S.CURRENT)!=C.ORIGINAL:raise E.SafetyError('Expected [24] selection not restored')
                return
        if time.monotonic()>=until:raise E.SafetyError('Normal LAN clients or work still present; none was interrupted')
        time.sleep(1)


def run(runid):
    Q.require_miner_environment();C.gate(C.ORIGINAL)
    contract=qualification(runid)
    P.preflight(offline=True,full=True)
    grant=None;ident=None;passed=False;restored=False
    work=Q.CAL/('lan-'+str(time.time_ns()))
    subprocess.run(Q.owner(['/bin/mkdir','-m','700',work]),check=True,timeout=10)
    try:
        with H.launch_reservation():
            C.gate(C.ORIGINAL)
            if (state() or Q.state(P.TRIAL_HOME) or P.TRIAL_APPROVAL.exists() or H.STOP.exists() or H.STOP.is_symlink() or
                    not H.RUN.is_file() or H.RUN.is_symlink() or not S.package_current(Q.OLD) or not S.package_current(P.PROFILE)):
                raise E.SafetyError('Current ordinary Hive baseline differs; nothing stopped')
            prior=Q.token_proof(Q.baseline_state(),S.inspect_owned_workload());Q.naturally_idle()
            if not E.same_process(prior,Q.token_proof(Q.baseline_state(),S.owned_wrappers())):
                raise E.SafetyError('Prior frontend changed; no stop')
            if contract!=qualification(runid):raise E.SafetyError('Qualified recipe changed before grant')
            grant=Q.start_grant(P.APPROVAL,contract)
            S.switch_profile(P.HIVE_PROFILE)
        print('Qualified one-slot Qwen4 selected for the bounded key-free LAN check.',flush=True)
        until=time.monotonic()+720;observed=None
        while time.monotonic()<until:
            C.gate(C.TARGET)
            if H.STOP.exists():raise E.SafetyError('Hive stopped the candidate; no retry')
            st=state()
            if st:
                if observed and not E.same_process(observed,st['identity']):
                    raise E.SafetyError('Normal LAN frontend changed during startup')
                observed=st['identity']
                try:L.normalized_health(PORT,1)
                except OSError:pass
                else:
                    ident=Q.token_proof(st,S.inspect_owned_workload(),PORT)
                    C.verify_recovery_placement(st,CASE)
                    break
            time.sleep(2)
        else:raise E.SafetyError('Normal LAN startup deadline; no retry')
        path=work/'lan.json'
        subprocess.run(Q.owner([P.PYTHON,'-B',Q.CLIENT,'--case',CASE,'--mode','lan','--out',path]),
                       check=True,timeout=150)
        C.gate(C.TARGET)
        if (P.checked_json(path,1000,private=True).get('completed') is not True or
                not E.same_process(ident,Q.token_proof(state(),S.inspect_owned_workload(),PORT))):
            raise E.SafetyError('LAN features or exact owner changed')
        passed=True
        print('Normal Hive UID1000 key-free LAN text/SSE, swapped BF16 vision, UI and API guards verified.',flush=True)
    finally:
        try:
            if grant is not None and os.readlink(S.CURRENT)==C.TARGET:
                rollback(ident)
            restored=os.readlink(S.CURRENT)==C.ORIGINAL and not S.JOURNAL.exists()
        finally:
            if grant is not None and not passed:Q.remove_grant(P.APPROVAL,grant)
            Q.save(Q.PRIVATE/(work.name+'-closed.json'),{'recipe':CASE,'qualification':runid,'lan_features_passed':passed,
                   'baseline_selection_restored':restored,'selectable_grant_retained':passed,'no_automatic_retry':True})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--operator-authorized-normal-lan-window',action='store_true',required=True)
    ap.add_argument('--qualified-run',required=True)
    args=ap.parse_args()
    if os.geteuid()!=0:ap.error('local root Hive supervisor required')
    os.umask(0o022)
    try:run(args.qualified_run)
    except E.SafetyError as e:ap.exit(1,'BLOCKED: '+str(e)+'\n')
    except (OSError,ValueError,TypeError,KeyError,subprocess.SubprocessError) as e:
        ap.exit(1,'BLOCKED: '+type(e).__name__+'; inspect private run evidence\n')
