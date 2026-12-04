#!/usr/bin/env python3
"""One explicit, bounded qualification window. No automatic hardware retry or archived-identity replay."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import stat
import statistics
import subprocess
import time

from localllm.core import engine_safety as E
from localllm.core import hosting_lifecycle as H
from localllm.hive import hive_profile_switch as S
from localllm.strata import strata_v0213_activation as A
from localllm.strata import strata_launcher as L
from localllm.qwen4 import qwen4_heretic_profile as P
from localllm.qwen4 import qwen4_heretic_strata_launcher as Q

PRIVATE=Path('/var/lib/localllm-strata/qwen4-heretic-20261204')
CAL=P.F.DATA/'calibration/qwen4-heretic-20261204'
CLIENT=P.REPO/'tests/qwen4_heretic_client.py'
LAUNCH=P.REPO/'qwen4_heretic_strata_launcher.py'
OLD=S.v3166.HIVE_PROFILE
STOP_REQUESTED=False
HIVE_ENV_PATHS={'RIG_CONF':'/hive-config/rig.conf','WALLET_CONF':'/hive-config/wallet.conf',
                'BUSID_FILE':'/hive-config/busid.conf','RUNNING_FLAG':'/run/hive/MINER_RUN',
                'NVIDIA_OC_CONF':'/hive-config/nvidia-oc.conf','GPU_DETECT_JSON':'/run/hive/gpu-detect.json'}
HIVE_HELPERS={'colors':'/hive/bin/colors','miner-run':'/hive/bin/miner-run','nvidia-oc':'/hive/sbin/nvidia-oc'}


def mark_stop(_signum,_frame):
    global STOP_REQUESTED
    STOP_REQUESTED=True


def private_output(path):
    return os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),'w')


def save(path,data):
    with private_output(path) as f:
        json.dump(data,f,indent=2,sort_keys=True);f.write('\n');f.flush();os.fsync(f.fileno())


def owner(cmd,*,extra=None,hide=True):
    env=P.cpu_environment()
    if not hide:env.pop('CUDA_VISIBLE_DEVICES')
    env.update(extra or {})
    return ['/usr/sbin/runuser','-u','user','--','/usr/bin/env','-i',
            *[k+'='+str(v) for k,v in env.items()],*[str(x) for x in cmd]]


def state(path):
    try:return P.checked_json(path/'server.json',1000,private=True)
    except FileNotFoundError:return None


def baseline_state():
    path=S.v3166.state_root()
    S.v3166.require_state(path)
    # .66 writes its coordinator state in the 0700 namespace using the normal Hive mask.
    # This is not the Qwen4 state or a bypass of the exact live-token/parent check below.
    try:return P.checked_json(path/'server.json',1000)
    except FileNotFoundError:return None


def owner_listener(st,port):
    # The common socket/procfs check deliberately requires the socket's UID, not root.
    check=('import json,sys; sys.path.insert(0,sys.argv[1]); import strata_launcher as L; '
           'L.require_frontend_listener(json.load(sys.stdin),int(sys.argv[2]))')
    res=subprocess.run(owner(['/usr/bin/python3','-B','-c',check,P.REPO,port]),
                       input=json.dumps({'identity':st['identity']}),text=True,capture_output=True,timeout=8)
    if res.returncode or not E.same_process(st['identity'],E.proc(st['identity']['pid'])):
        raise E.SafetyError('Actual UID1000 could not prove ownership of the expected API listener')


def token_proof(st,wrappers,port=8080):
    ident=st['identity'];pid=ident['pid']
    if ident.get('uid')!=1000 or not E.same_process(ident,E.proc(pid)) or not S.belongs_to_wrapper(ident,wrappers):
        raise E.SafetyError('Live service is not the exact owned Hive frontend')
    vals=[v.split(b'=',1)[1].decode() for v in (Path('/proc')/str(pid)/'environ').read_bytes().split(b'\0') if v.startswith(b'HIVE_STRATA_LAUNCH_ID=')]
    if len(vals)!=1 or hashlib.sha256(vals[0].encode()).hexdigest()!=st.get('hive_launch_id_sha256'):
        raise E.SafetyError('Hive launch token was not proven from its actual process')
    L._verified_hive_process_parent(ident,vals[0],st['hive_launcher_identity'])
    owner_listener(st,port)
    return ident


def naturally_idle(port=8080):
    running=Q.local_get('metrics',port)['live']
    if any(type(running.get(k)) is not int or running[k]!=0 for k in ('running','queued')) or H.active_api_connections(port):
        raise E.SafetyError('Live requests/connections present; they were not interrupted')


def health_gate():
    A.hardware();E.docker_empty()
    if STOP_REQUESTED:raise E.SafetyError('Explicit qualification cancellation')


def start_grant(path,value):
    A.approval_directory(path.parent)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o644)
    with os.fdopen(fd,'w') as out:
        os.fchmod(out.fileno(),0o644);json.dump(value,out,sort_keys=True);out.flush();os.fsync(out.fileno())
    return path.lstat()


def remove_grant(path,record):
    x=path.lstat()
    if (x.st_dev,x.st_ino,x.st_uid)!=(record.st_dev,record.st_ino,0):
        raise E.SafetyError('Only our exact grant may be revoked')
    path.unlink()


def exact_lease(lease):
    c=H.read_lease()
    if (c!=lease or not H.STOP.is_file() or H.STOP.is_symlink() or H.RUN.exists() or H.RUN.is_symlink() or
            S.JOURNAL.exists() or S.JOURNAL.is_symlink() or os.readlink(S.CURRENT)!='profiles/'+OLD or H.service_state()!='active'):
        raise E.SafetyError('Lease, operator marker, selection, or admission state changed; do not take over')


@contextmanager
def selector_reservation():
    # Same lock order as the inactive publisher. Never keep the selector lock while a test runs.
    with H.launch_reservation():
        fd=os.open('/run/llm-hosting-profile-menu.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'r+') as lock:
            s=os.fstat(lock.fileno())
            if not stat.S_ISREG(s.st_mode) or s.st_uid or stat.S_IMODE(s.st_mode)!=0o600 or s.st_nlink!=1:
                raise E.SafetyError('Unsafe Hive selector lock')
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield


def require_miner_environment():
    # The stock miner script uses these exported paths to remove/publish its real markers.
    # Never invoke it in a stripped environment that could stop a screen yet leave MINER_RUN.
    if (any(os.environ.get(k)!=v for k,v in HIVE_ENV_PATHS.items()) or
            any(shutil.which(k)!=v for k,v in HIVE_HELPERS.items()) or
            any(not x.startswith('/') for x in os.environ.get('PATH','').split(':'))):
        raise E.SafetyError('Normal Hive miner command environment not verified; nothing stopped')


def begin(runid):
    require_miner_environment()
    # Verify full bytes as UID1000 with GPUs hidden before stopping the normal miner.
    health_gate();P.preflight(offline=True,full=True)
    with selector_reservation():
        health_gate()
        if (not S.package_current(OLD) or os.readlink(S.CURRENT)!='profiles/'+OLD or
                not S.package_current(P.HIVE_PROFILE) or H.service_state()!='active' or H.STOP.exists() or H.STOP.is_symlink() or
                not H.RUN.is_file() or H.RUN.is_symlink() or H.read_lease() is not None or S.JOURNAL.exists() or S.JOURNAL.is_symlink()):
            raise E.SafetyError('Original [24] active baseline/selector/authority differs; nothing stopped')
        wrappers=S.inspect_owned_workload();st=baseline_state()
        if not st or (st.get('profile'),st.get('runtime_version'),st.get('port'))!=(OLD,S.v3166.VERSION,8080) or not wrappers:
            raise E.SafetyError('Expected exact running [24]; no stop')
        ident=token_proof(st,wrappers);naturally_idle();health_gate()
        fresh=baseline_state()
        if not fresh or not E.same_process(ident,token_proof(fresh,S.owned_wrappers())):
            raise E.SafetyError('Original frontend changed; no stop')
        save(PRIVATE/(runid+'-before.json'),{'boot':P.boot(),'selection':OLD,'prior_osn':'active','owned_idle':True})
        S.stop_owned_v31(OLD)  # exact normal wrapper -> UID1000 token/pidfd stop, no OSN action
        if S.inspect_owned_workload() or S.llm_processes() or H.gpu_jobs() or H.RUN.exists():
            raise E.SafetyError('New workload after owned baseline drain; not touched')
        A.hardware()
        lease={'version':1,'phase':'held','osn_was_active':True,'miner_was_running':True,'stop_was_present':False,
               'stop_value':None,'port':P.BENCH_PORT,'lease_id':secrets.token_hex(32),'admission_kept_running':True,
               'purpose':'qwen4-heretic-20261204/'+runid}
        H.write_lease(lease)
        return lease


def resource_snapshot():
    raw=E.command_output(['nvidia-smi','--query-gpu=memory.free,temperature.gpu','--format=csv,noheader,nounits'])
    rows=[tuple(map(int,x.split(','))) for x in raw.splitlines()]
    ram=next(int(s.split()[1])//1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
    return {'seconds':time.monotonic(),'gpu_free_mib':[x[0] for x in rows],'temp_c':[x[1] for x in rows],'ram_available_mib':ram}


def trial_identity(st,lease,case,job):
    ident=st['identity']
    if (st.get('hosting_lease_id'),st.get('recipe'),st.get('profile'),st.get('port'),ident.get('uid'))!= (
            lease['lease_id'],case,P.PROFILE,P.BENCH_PORT,1000):
        raise E.SafetyError('Trial state does not belong to the current recipe and lease')
    parent=E.proc(job.pid) if job.poll() is None else None
    if (not parent or parent.get('uid')!=0 or parent.get('exe')!='/usr/sbin/runuser' or
            not S.belongs_to_wrapper(ident,{parent['pid']:parent})):
        raise E.SafetyError('Trial frontend ancestry does not lead to this runuser child')
    return ident


def trial_case(lease,work,case,modes):
    tag=work.name+'-'+case+'-'+secrets.token_hex(3)
    digest=P.boot();env={'STRATA_STATE_ROOT':P.TRIAL_HOME,'HOSTLLM_LAUNCH_LEASE_ID':lease['lease_id']}
    with H.launch_reservation() as lock:
        health_gate();exact_lease(lease);E.launch_gate(P.BENCH_PORT)
        if S.llm_processes() or H.gpu_jobs() or state(P.TRIAL_HOME):raise E.SafetyError('Other work/state before trial spawn')
        fd=lock.fileno()
        with private_output(PRIVATE/(tag+'-launcher.log')) as f:
            job=subprocess.Popen(owner(['/usr/bin/python3','-B',LAUNCH,'--trial',case],hide=False,
                                        extra={**env,'HOSTLLM_LAUNCH_LOCK_FD':fd}),pass_fds=(fd,),stdout=f,stderr=subprocess.STDOUT)
    current=None;sample=[];results={};client=None
    try:
        until=time.monotonic()+720
        while True:
            health_gate();exact_lease(lease)
            if job.poll() is not None:raise E.SafetyError('Candidate launcher exited before ready; inspect private log (no retry)')
            st=state(P.TRIAL_HOME)
            if st:
                ident=trial_identity(st,lease,case,job)
                if current and not E.same_process(current['identity'],ident):raise E.SafetyError('Replacement trial frontend was not adopted')
                current=st
                try:
                    Q.normalized_health(P.BENCH_PORT,P.CASES[case][0]);owner_listener(st,P.BENCH_PORT)
                except OSError:pass
                else:break
            sample.append(resource_snapshot())
            if time.monotonic()>=until:raise E.SafetyError('Candidate ready deadline; no retry')
            time.sleep(2)
        for mode in modes:
            print(f'Qwen4 {case} {mode} on the isolated loopback endpoint.',flush=True)
            out=work/(tag+'-'+mode+'.json')
            with private_output(PRIVATE/(tag+'-'+mode+'.log')) as f:
                client=subprocess.Popen(owner([P.PYTHON,'-B',CLIENT,'--case',case,'--mode',mode,'--out',out]),stdout=f,stderr=subprocess.STDOUT)
            until=time.monotonic()+{'features':180,'perf':300,'capacity':1100,'concurrency':300,'soak':1910}[mode]
            while client.poll() is None:
                if job.poll() is not None:raise E.SafetyError('Candidate ended during '+mode)
                health_gate();exact_lease(lease)
                st=state(P.TRIAL_HOME)
                if not st or not E.same_process(current['identity'],st['identity']):raise E.SafetyError('Candidate changed during measurement')
                sample.append(resource_snapshot())
                if time.monotonic()>=until:raise E.SafetyError('Bounded test deadline during '+mode)
                time.sleep(2)
            if client.returncode:raise E.SafetyError('Candidate client check failed: '+mode+'; inspect bounded private fixture output')
            data=json.loads(out.read_text())
            if data.get('completed') is not True:raise E.SafetyError('Incomplete result: '+mode)
            results[mode]=data
        results['resources']=sample
        return results
    finally:
        try:
            st=state(P.TRIAL_HOME)
            if st is not None:
                i=trial_identity(st,lease,case,job)
                if (current and not E.same_process(current['identity'],i)) or P.boot()!=digest or not E.same_process(i,E.proc(i['pid'])):
                    raise E.SafetyError('Cannot prove exact trial frontend for owned cleanup; no replacement stopped')
                r=subprocess.run(owner(['/usr/bin/python3','-B',LAUNCH,'--stop','--stop-trial'],extra=env),timeout=80)
                if r.returncode:raise E.SafetyError('Candidate-owned teardown not confirmed')
            if job.poll() is None:
                # At a pre-state failure, waiting is safer than signalling a PID we did not capture.
                job.wait(timeout=105)
            if client is not None and client.poll() is None:client.wait(timeout=80)
            if state(P.TRIAL_HOME) is not None:raise E.SafetyError('Owned state remains after teardown')
        finally:
            save(PRIVATE/(tag+'-resources.json'),sample)


def score(result):
    p=result['perf']['samples']
    points=[statistics.median(r['seconds'] for r in p if r['fixture_lines']==n) for n in (180,1500)]
    return (points[0]*points[1])**.5


def aggregate_pair(result):
    return statistics.median(result['concurrency'][f'pair-{i}']['aggregate_output_tok_s'] for i in (0,1))


def choose_pair(results):
    # Compare actual two-stream throughput within a bounded solo-latency tradeoff; ties favor the base pair.
    fastest=min(score(r) for k,r in results.items() if P.CASES[k][0]==2)
    eligible={k:r for k,r in results.items() if P.CASES[k][0]==2 and score(r)<=1.05*fastest}
    winner=max(eligible,key=lambda k:aggregate_pair(eligible[k]))
    if 'pair' in eligible and aggregate_pair(eligible['pair'])>=.97*aggregate_pair(eligible[winner]):
        return 'pair'
    return winner


def four_slot_headroom(samples):
    return bool(samples and all(len(x['gpu_free_mib'])==4 and x['ram_available_mib']>=45*1024 and
                               min(x['gpu_free_mib'])>=4096 for x in samples))


def hold_on_hardware_gate(lease):
    try:
        A.hardware()
    except (E.SafetyError,OSError,subprocess.SubprocessError):
        # Mark only the still-exact lease, and never let generic restoration start a miner on a failed gate.
        exact_lease(lease)
        H.write_lease({**lease,'hardware_recovery_required':True})
        raise


def qualify(runid):
    work=CAL/runid
    subprocess.run(owner(['/bin/mkdir','-m','700',work]),check=True,timeout=10)
    lease=begin(runid);grant=None;out={};error=None;restored=False
    try:
        grant=start_grant(P.TRIAL_APPROVAL,P.contract('base',trial=True,lease=lease['lease_id'],boot_id=P.boot()))
        for name,modes in [('base',['features','perf','capacity']),('prefill4096',['perf']),('mtp2',['features','perf']),
                           ('mtp4',['features','perf']),('pair',['features','perf','concurrency']),('pair64k',['perf','concurrency']),
                           ('pair-balanced',['perf','concurrency'])]:
            out[name]=trial_case(lease,work,name,modes)
        solo=min((x for x in out if P.CASES[x][0]==1),key=lambda x:score(out[x]))
        winner=choose_pair(out)
        # Four slots, with the same per-chat limit, only after the preceding two-slot measurements.
        samples=out[winner]['resources']
        if four_slot_headroom(samples):
            out['four']=trial_case(lease,work,'four',['perf','concurrency'])
        final=trial_case(lease,work,winner,['features','capacity','concurrency','soak'])
        save(PRIVATE/(runid+'-qualified.json'),{'winner':winner,'solo':solo,'scores':{x:score(y) for x,y in out.items()},
             'pair_output_tok_s':{k:aggregate_pair(r) for k,r in out.items() if 'concurrency' in r},
             'full_candidate_cpu_and_live':True,'soak_s':final['soak']['duration_s'],'api_only':True,'normal_hive_still_required':True})
    except BaseException as e:
        error=e
        raise
    finally:
        if grant is not None:remove_grant(P.TRIAL_APPROVAL,grant)
        try:
            with selector_reservation():
                exact_lease(lease);hold_on_hardware_gate(lease);E.docker_empty()
                if S.llm_processes() or H.gpu_jobs() or state(P.TRIAL_HOME):raise E.SafetyError('New work remains; nothing was stopped')
                H.release(lease['lease_id'])
                restored=H.read_lease() is None
        except BaseException as e:
            print('Automatic restoration not safe:',str(e),flush=True)
            # Exact lease remains for an explicit fresh recovery, never a saved PID or copied flight sheet.
        save(PRIVATE/(runid+'-closed.json'),{'tested_cases':list(out),'error':str(error) if error else None,
             'lease_released_prior_miner_restart_requested':restored,'no_automatic_gpu_retry':True})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--explicit-isolated-qwen4-window',action='store_true',required=True);ap.parse_args()
    if os.geteuid()!=0 or not PRIVATE.is_dir() or PRIVATE.is_symlink():ap.error('local root lifecycle supervisor only')
    # Standard Hive public coordination files must remain readable by UID1000.
    os.umask(0o022)
    for s in (signal.SIGINT,signal.SIGTERM):signal.signal(s,mark_stop)
    try:qualify('qualification-'+secrets.token_hex(6))
    except subprocess.TimeoutExpired as exc:
        ap.exit(1,f'BLOCKED: owned operation exceeded its {exc.timeout}s deadline; see private stage evidence\n')
    except (E.SafetyError,OSError,ValueError,subprocess.SubprocessError) as exc:
        ap.exit(1,f'BLOCKED: {exc}\n')
