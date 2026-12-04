#!/usr/bin/env python3
"""Commission one Qwen4 recipe using normal Hive ownership, on loopback only.

Some live Hive supervisors legitimately recreate RUN while an isolated pause is
held. Do not fight those marker changes. Use the existing serialized Hive
switch, exact 1000/token lifecycle, and a boot-bound expiring QA grant instead.
"""
import argparse
import os
from pathlib import Path
import secrets
import signal
import subprocess
import time

from localllm.core import engine_safety as E
from localllm.core import hosting_lifecycle as H
from localllm.hive import hive_profile_switch as S
from localllm.qwen4 import qwen4_heretic_profile as P
from localllm.qwen4 import qwen4_heretic_strata_launcher as Launch
from localllm.qwen4 import qualify_qwen4_heretic as Q

TARGET='profiles/'+P.HIVE_PROFILE
ORIGINAL='profiles/'+Q.OLD
RECOVERY_MODES={
    'recover-2gpu':(('features',180),('perf',300),('recovery-near1m',1800),('soak',1940)),
    'recover-2gpu-mtp':(('features',180),('perf',300),('recovery-prefix',600)),
    P.RECOVERY_PAIR_RUN:(('features',180),('perf',300),('concurrency',300),('recovery-prefix',600),('recovery-near1m',1800),('soak',1940)),
}


def gate(target):
    Q.health_gate()
    if (os.readlink(S.CURRENT)!=target or H.read_lease() is not None or
            S.JOURNAL.exists() or S.JOURNAL.is_symlink() or H.service_state()!='active'):
        raise E.SafetyError('Commissioning coordination changed; do not take over')


def current_state(case):
    st=Q.state(P.TRIAL_HOME)
    if st is not None and (st.get('profile'),st.get('port'),st.get('runtime_version'),
            st.get('recipe'),st.get('hive_commissioning'))!=(P.PROFILE,P.BENCH_PORT,P.VERSION,case,True):
        raise E.SafetyError('A different Qwen4 session appeared; no adoption')
    return st


def idle_metrics(live,slots):
    # The pinned frontend omits `running` on its single-slot path, but emits
    # state and queued on both paths. A missing batch counter is never idle.
    return (live.get('state')=='idle' and live.get('phase') is None and type(live.get('queued')) is int
            and live['queued']==0 and ((slots==1 and 'running' not in live and 'parallel' not in live)
                                       or (type(live.get('running')) is int and live['running']==0)))


def wait_owned_quiet(identity,case):
    until=time.monotonic()+35
    while True:
        gate(TARGET)
        st=current_state(case)
        if not st or not E.same_process(identity,st['identity']):
            raise E.SafetyError('Measured frontend changed while waiting for idle; no replacement stop')
        Q.token_proof(st,S.inspect_owned_workload(),P.BENCH_PORT)
        live=Launch.local_get('metrics',P.BENCH_PORT)['live']
        if idle_metrics(live,P.CASES[case][0]) and not H.active_api_connections(P.BENCH_PORT):return
        if time.monotonic()>=until:raise E.SafetyError('Live requests/connections present; no switch')
        time.sleep(.5)


def safe_switch_back(identity,case):
    with H.launch_reservation():
        gate(TARGET)
        wraps=S.inspect_owned_workload()
        st=current_state(case)
        if st is not None:
            if identity is None or not E.same_process(identity,st['identity']):
                raise E.SafetyError('Commissioning frontend is not the exact measured session; no replacement stop')
            Q.token_proof(st,wraps,P.BENCH_PORT)
            wait_owned_quiet(identity,case)
        elif wraps or S.llm_processes() or H.gpu_jobs():
            raise E.SafetyError('Owned startup has not fully drained; no rollback to another runtime')
        # Use the ordinary action, not a direct link change or saved service snapshot.
        S.switch_profile(Q.OLD)
        if os.readlink(S.CURRENT)!=ORIGINAL:
            raise E.SafetyError('Prior selection has not been restored')


def verify_recovery_placement(st,case):
    if case not in RECOVERY_MODES:raise E.SafetyError('Use only a reviewed post-reboot recipe')
    cfg=P.configuration(case,trial=True)
    native=[p for p in Q.L.family(st) if p['exe']==str(P.ENGINE)]
    if len(native)!=1:raise E.SafetyError('Cannot prove one exact native engine for the recovery recipe')
    p=native[0]; args=p['cmd']
    for flag,val in (('--prefill','1024'),('--layer-split','20'),('--max-context',str(P.CONTEXT)),
                     ('--vram-reserve-mib',str(P.PAIR_RESERVE_MIB if case==P.RECOVERY_PAIR_RUN else 1536))):
        if flag not in args or args[args.index(flag)+1:args.index(flag)+2]!=[val]:
            raise E.SafetyError('Live Qwen4 recovery arguments differ')
    if case=='recover-2gpu-mtp':
        if '--mtp' not in args or args[args.index('--mtp')+1:args.index('--mtp')+2]!=[str(P.MTP)]:
            raise E.SafetyError('MTP would be measured on the wrong native drafter or fallback')
    device_env=(Path('/proc')/str(p['pid'])/'environ').read_bytes().split(b'\0')
    required={'CUDA_VISIBLE_DEVICES':','.join(map(str,cfg['gpu'])), 'CUDA_DEVICE_ORDER':'PCI_BUS_ID',
              'STRATA_HANDOFF_PIPE':'0','STRATA_P2P_HANDOFF':'0','STRATA_PREFILL_PIPE':'0'}
    if any(f'{k}={v}'.encode() not in device_env for k,v in required.items()) or not E.same_process(p,E.proc(p['pid'])):
        raise E.SafetyError('Native device order or transfer policy was not proved')


def progressive_headroom(sample):
    return (len(sample['gpu_free_mib'])==len(sample['temp_c'])==4 and sample['ram_available_mib']>=24*1024 and
            all(sample['gpu_free_mib'][i]>=1536 and sample['temp_c'][i]<78 for i in P.RECOVERY_GPUS))


def run(case):
    Q.require_miner_environment()
    if case not in RECOVERY_MODES:raise E.SafetyError('Old fault-path recipe not authorized by this command')
    if P.checked_json(Q.PRIVATE/'faulted-boot-closed.private.json',0,private=True).get('boot_sha256')==P.boot():
        raise E.SafetyError('A fresh healthy boot is required; not retrying on the faulted boot')
    gate(ORIGINAL)
    P.preflight(offline=True,full=True)
    ident=None;grant=None;sample=[];modes_done=[];error=None;restored=False
    runid='hive-loopback-'+secrets.token_hex(6)
    work=Q.CAL/runid
    subprocess.run(Q.owner(['/bin/mkdir','-m','700',work]),check=True,timeout=10)
    try:
        with H.launch_reservation():
            gate(ORIGINAL)
            if (Q.state(P.TRIAL_HOME) or Q.state(P.STATE_HOME) or P.TRIAL_APPROVAL.exists() or
                    not S.package_current(Q.OLD) or not S.package_current(P.PROFILE) or
                    not H.RUN.is_file() or H.RUN.is_symlink() or H.STOP.exists() or H.STOP.is_symlink()):
                raise E.SafetyError('Current ordinary Hive baseline differs; nothing stopped')
            st=Q.baseline_state()
            if not st or st.get('profile')!=Q.OLD:raise E.SafetyError('No exact running [24] baseline')
            prior=Q.token_proof(st,S.inspect_owned_workload());Q.naturally_idle()
            fresh=Q.baseline_state()
            if not fresh or not E.same_process(prior,Q.token_proof(fresh,S.owned_wrappers())):
                raise E.SafetyError('Baseline identity changed; no stop')
            budget=720+sum(seconds for _,seconds in RECOVERY_MODES[case])+180
            grant=Q.start_grant(P.APPROVAL,P.commissioning_contract(case,int(time.monotonic())+budget,boot_id=P.boot()))
            S.switch_profile(P.HIVE_PROFILE)
        print(f'{runid}: ordinary Hive selected; waiting for verified loopback {P.BENCH_PORT}.',flush=True)
        until=time.monotonic()+720
        candidate_birth=None
        while time.monotonic()<until:
            gate(TARGET)
            if H.STOP.exists() or H.STOP.is_symlink():raise E.SafetyError('Hive stopped the candidate; no retry')
            st=current_state(case)
            if st is not None:
                if candidate_birth and not E.same_process(candidate_birth,st['identity']):
                    raise E.SafetyError('Commissioning frontend changed before readiness')
                candidate_birth=st['identity']
                try:Launch.normalized_health(P.BENCH_PORT,P.CASES[case][0])
                except OSError:pass
                else:
                    ident=Q.token_proof(st,S.inspect_owned_workload(),P.BENCH_PORT)
                    verify_recovery_placement(st,case)
                    if H.active_api_connections(8080):raise E.SafetyError('Production port unexpectedly occupied')
                    break
            sample.append(Q.resource_snapshot());time.sleep(2)
        else:raise E.SafetyError('Commissioning load deadline; no retry')
        for mode,budget in RECOVERY_MODES[case]:
            gate(TARGET)
            if not E.same_process(ident,Q.token_proof(current_state(case),S.inspect_owned_workload(),P.BENCH_PORT)):
                raise E.SafetyError('Measured frontend changed before a benchmark')
            if mode in ('recovery-near1m','soak') and not progressive_headroom(Q.resource_snapshot()):
                raise E.SafetyError('Long or sustained stage lacks measured recovery headroom; no request sent')
            print(f'{runid}: {mode}',flush=True)
            with Q.private_output(Q.PRIVATE/(runid+'-'+mode+'.log')) as out:
                job=subprocess.Popen(Q.owner([P.PYTHON,'-B',Q.CLIENT,'--case',case,'--mode',mode,
                                             '--out',work/(mode+'.json')]),stdout=out,stderr=subprocess.STDOUT)
                end=time.monotonic()+budget
                try:
                    while job.poll() is None:
                        gate(TARGET)
                        st=current_state(case)
                        if not st or not E.same_process(ident,st['identity']):
                            raise E.SafetyError('Commissioning frontend changed during measurement; no adoption')
                        if time.monotonic()>end:raise E.SafetyError('Benchmark exceeded its bounded deadline')
                        sample.append(Q.resource_snapshot());time.sleep(2)
                finally:
                    # This is our own bounded synthetic client only; never signal a miner or a renter.
                    if job.poll() is None:
                        stopper=E.proc(job.pid)
                        if stopper and stopper['uid']==0 and stopper['exe']=='/usr/sbin/runuser':
                            E.signal_identity(stopper,signal.SIGTERM)
                        job.wait(timeout=20)
                if job.returncode:raise E.SafetyError(f'{mode} was not verified; see its private result')
            if P.checked_json(work/(mode+'.json'),1000,private=True).get('completed') is not True:
                raise E.SafetyError(f'{mode} output incomplete')
            modes_done.append(mode)
    except BaseException as exc:
        error=type(exc).__name__+': '+(str(exc) if isinstance(exc,E.SafetyError) else 'see private stage log')
        raise
    finally:
        try:
            if grant is not None:
                if os.readlink(S.CURRENT)==TARGET:
                    safe_switch_back(ident,case)
                restored=os.readlink(S.CURRENT)==ORIGINAL and not S.JOURNAL.exists()
        finally:
            if grant is not None:Q.remove_grant(P.APPROVAL,grant)
            Q.save(Q.PRIVATE/(runid+'-closed.json'),{'case':case,'loopback_only':True,'completed_modes':modes_done,
                   'error':error,'selection_restored':restored,'samples':sample,'test_grant_persistent':False})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--explicit-hive-loopback-qualification',action='store_true',required=True)
    ap.add_argument('--case',choices=RECOVERY_MODES,required=True)
    opts=ap.parse_args()
    if os.geteuid()!=0 or not Q.PRIVATE.is_dir() or Q.PRIVATE.is_symlink():ap.error('root private Hive supervisor required')
    os.umask(0o022)
    for s in (signal.SIGINT,signal.SIGTERM):signal.signal(s,Q.mark_stop)
    try:run(opts.case)
    except E.SafetyError as exc:ap.exit(1,'BLOCKED: '+str(exc)+'\n')
    except (OSError,ValueError,TypeError,KeyError,subprocess.SubprocessError) as exc:
        ap.exit(1,'BLOCKED: '+type(exc).__name__+'; inspect private run evidence\n')
