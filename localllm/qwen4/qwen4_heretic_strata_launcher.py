#!/usr/bin/env python3
"""Qwen4-only launcher using the common exact identity and pidfd lifecycle helpers."""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import signal
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request

from localllm.core import engine_safety as E
from localllm.core import hosting_lifecycle as H
from localllm.strata import strata_launcher as L
from localllm.qwen4 import qwen4_heretic_profile as P


READY = 'Qwen4 native 1M Q8/BF16 CPU readiness passed; no start permission implied.'


def local_get(path,port,headers=None):
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req=urllib.request.Request(f'http://127.0.0.1:{port}/{path}',headers=headers or {})
    with op.open(req,timeout=3) as res:
        return json.load(res)


def normalized_health(port, slots, headers=None, *, version=P.VERSION):
    status=local_get('v1/status',port,headers)
    if (status.get('loaded') is not True or status.get('model')!=P.PROFILE or status.get('engine')!=version or
            status.get('context',{}).get('max_positions')!=P.CONTEXT or status.get('concurrency',{}).get('serving')!=slots):
        raise E.SafetyError('Loaded Qwen4 engine, native 1M or slots differ from the exact profile')
    return status


def capacity(pre_spawn, *, qualification=False):
    nvidia=E.command_output(['nvidia-smi','--query-gpu=memory.free,temperature.gpu','--format=csv,noheader,nounits'])
    rows=[tuple(int(s.strip()) for s in l.split(',')) for l in nvidia.splitlines()]
    with open('/proc/meminfo') as f:
        available=next(int(l.split()[1])//1024 for l in f if l.startswith('MemAvailable:'))
    if qualification:
        if not pre_spawn:
            from localllm.qwen4 import cuda99_telemetry
            cuda99_telemetry.runtime(available, [mem for mem, _ in rows], [temp for _, temp in rows],
                                     report=lambda message: print(message, flush=True))
            return
        if any(not 0 < temp < 79 for _, temp in rows) or available < 112*1024:
            raise E.SafetyError('Qwen4 .99 trial temperature or startup RAM guard refused')
    if len(rows)!=4 or any(mem < (23700 if pre_spawn else 768) or temp>=80 for mem,temp in rows) or available < (96*1024 if pre_spawn else 12*1024):
        raise E.SafetyError('Qwen4 memory/temperature headroom guard refused; no hardware settings changed')


def require_trial_coordination(port,lease_id):
    L.require_q4ks_candidate_lease(port,lease_id)
    if (not H.STOP.is_file() or H.STOP.is_symlink() or H.RUN.exists() or H.RUN.is_symlink() or
            os.readlink('/hive/miners/custom/llm-hosting/current')!='profiles/unsloth-v31-iq4xs-q8-cvec-2slot-v0166' or
            H.service_state()!='active'):
        raise E.SafetyError('Isolated Qwen4 trial lost ordinary Hive coordination before startup')


def variant(state, trial, commissioning=False):
    if state is None:
        return
    isolated=bool(trial or commissioning)
    case=state.get('recipe')
    version,source,engine=P.case_runtime(case)
    expected_port=P.BENCH_PORT if isolated else 8080
    if ((state.get('profile'),state.get('runtime_version'),state.get('port'),state.get('source_commit')) != (
            P.PROFILE,version,expected_port,source) or state.get('identity',{}).get('uid')!=1000 or
            (case in P.RELEASE_CASES and (trial or P.case_state(case,isolated)!=E.strata_state() or
             state.get('allowed_executables')!=[str(P.PYTHON.resolve()),str(engine),str(P.VISION)]))):
        raise E.SafetyError('Wrong Qwen4 profile/runtime/owner/port, no process stopped')
    if trial:
        L.require_q4ks_candidate_lease(expected_port,state.get('hosting_lease_id'))
    elif bool(state.get('hive_commissioning'))!=commissioning or not state.get('hive_launch_id_sha256') or not os.environ.get('HIVE_STRATA_LAUNCH_ID'):
        raise E.SafetyError('Qwen4 owned stop requires its actual inherited Hive token')


def await_stock_hive_authorization(port, *, cancelled, timeout=15):
    # miner-run can start h-run before the parent publishes cur_miner. Wait for
    # the missing file only; the actual UID1000 still applies the complete gate.
    until=time.monotonic()+timeout
    while True:
        if cancelled() or H.STOP.exists() or H.STOP.is_symlink() or not H.RUN.is_file() or H.RUN.is_symlink():
            raise E.SafetyError('Owned Hive launch cancelled while awaiting its stock selection metadata')
        if L.HIVE_CUR_MINER.is_symlink() or L.HIVE_CUR_MINER.exists() or time.monotonic()>=until:
            return L.require_q4ks_candidate_authorization(port)
        time.sleep(.15)


def parent_death_check(parent):
    """Bind just our direct frontend in the kernel before exec (Linux Hive)."""
    if not sys.platform.startswith('linux') or parent<=1:
        raise E.SafetyError('Exact Linux frontend parent required')
    prctl=ctypes.CDLL(None,use_errno=True).prctl
    prctl.argtypes=(ctypes.c_int,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong)
    prctl.restype=ctypes.c_int
    def setup():
        if prctl(1,signal.SIGTERM,0,0,0)!=0 or os.getppid()!=parent:  # PR_SET_PDEATHSIG
            raise OSError('Could not bind the exact frontend to its launcher')
    return setup


def _live_session_member(session):
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields=(entry/'stat').read_text().rsplit(')',1)[1].split()
            if fields[0] in ('Z','X','x') or int(fields[3])!=session:
                continue
        except FileNotFoundError:
            continue
        except (IndexError,ValueError,OSError) as exc:
            raise E.SafetyError('Cannot inspect the previous Qwen4 process session') from exc
        process=E.proc(int(entry.name))
        if process is not None and process.get('sid')==session:
            return process
    return None


def _read_private_state(path):
    flags=os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)
    try:
        fd=os.open(path,flags)
    except FileNotFoundError:
        return None,None
    with os.fdopen(fd,'rb') as stream:
        before=os.fstat(stream.fileno())
        if (not stat.S_ISREG(before.st_mode) or before.st_uid!=1000 or before.st_nlink!=1 or
                before.st_mode&0o077 or before.st_size>2_000_000):
            raise E.SafetyError('Existing Qwen4 state is not a private unique regular file')
        raw=stream.read(2_000_001)
        after=os.fstat(stream.fileno())
    current=path.lstat()
    identity=lambda x:(x.st_dev,x.st_ino,x.st_mtime_ns,x.st_size)
    if len(raw)>2_000_000 or identity(before)!=identity(after) or identity(before)!=identity(current):
        raise E.SafetyError('Existing Qwen4 state changed while being inspected')
    try:
        state=json.loads(raw)
    except (UnicodeDecodeError,ValueError) as exc:
        raise E.SafetyError('Existing Qwen4 state is unreadable; no recovery was attempted') from exc
    return state,identity(before)


def quarantine_stale_hive_state(state_root,case,port,version,source,engine,grant,token,*,cancelled=lambda:False):
    """Archive only exact normal-Hive Qwen4 metadata after proving its whole frontend session is gone."""
    path=Path(state_root)/'server.json'
    try:
        directory=Path(state_root).lstat()
    except OSError as exc:
        raise E.SafetyError('Qwen4 state directory cannot be verified') from exc
    if (not stat.S_ISDIR(directory.st_mode) or directory.st_uid!=1000 or directory.st_mode&0o077 or
            Path(state_root).is_symlink()):
        raise E.SafetyError('Qwen4 state directory is not canonical/private')
    state,file_identity=_read_private_state(path)
    if state is None:
        return None
    if case not in P.RELEASE_CASES or Path(state_root)!=P.case_state(case,False) or not isinstance(grant,dict) or grant.get('phase')!='normal-hive':
        raise E.SafetyError('Existing Qwen4 state needs exact inspection; automatic recovery is limited to the approved normal .74 or .89 profile')
    expected=[str(P.PYTHON.resolve()),str(engine),str(P.VISION)]
    if ((state.get('profile'),state.get('runtime_version'),state.get('source_commit'),state.get('recipe'),
         state.get('port'),state.get('hive_commissioning'),state.get('allowed_executables')) !=
            (P.PROFILE,version,source,case,port,False,expected) or
            state.get('parallel')!=P.configuration(case)['parallel'] or
            state.get('batch_groups')!=P.case_recipe(case)[1] or
            not isinstance(state.get('hive_launch_id_sha256'),str) or
            re.fullmatch(r'[a-f0-9]{64}',state['hive_launch_id_sha256']) is None):
        raise E.SafetyError('Existing Qwen4 state does not match the exact approved profile; no adoption')
    identity=state.get('identity');parent=state.get('hive_launcher_identity');children=state.get('children',[])
    def valid_identity(item,exe,*,session=None):
        if not isinstance(item,dict):
            return False
        if any(type(item.get(k)) is not int for k in ('pid','start_ticks','ppid','pgid','sid','uid')):
            return False
        return (item['pid']>1 and item['start_ticks']>0 and item['uid']==1000 and item.get('exe')==exe and
                isinstance(item.get('cmd'),list) and all(isinstance(arg,str) for arg in item['cmd']) and
                (session is None or item['sid']==session))
    if (not valid_identity(identity,expected[0]) or identity['sid']!=identity['pid'] or identity['pgid']!=identity['pid'] or
            not valid_identity(parent,expected[0]) or identity['ppid']!=parent['pid'] or
            str(P.PYTHON) not in identity['cmd'] or 'serve.server' not in identity['cmd'] or
            '--engine' not in identity['cmd'] or identity['cmd'][identity['cmd'].index('--engine')+1]!='strata' or
            '--port' not in identity['cmd'] or identity['cmd'][identity['cmd'].index('--port')+1]!=str(port) or
            str(P.REPO/'qwen4_heretic_strata_launcher.py') not in parent['cmd'] or parent['cmd'][-1:]!=['--start'] or
            not isinstance(children,list)):
        raise E.SafetyError('Existing Qwen4 process provenance is incomplete or differs; no recovery')
    seen={identity['pid'],parent['pid']}
    for child in children:
        if (not isinstance(child,dict) or child.get('exe') not in expected or
                not valid_identity(child,child.get('exe'),session=identity['sid']) or child['pid'] in seen):
            raise E.SafetyError('Existing Qwen4 child provenance differs; no recovery')
        seen.add(child['pid'])
    for saved in (identity,parent,*children):
        live=E.proc(saved['pid'])
        if live is not None and E.same_process(saved,live):
            raise E.SafetyError('A recorded Qwen4 process is still alive; no recovery or adoption')
    if _live_session_member(identity['sid']) is not None:
        raise E.SafetyError('A process remains in the recorded Qwen4 frontend session; no recovery')
    if cancelled() or H.STOP.is_symlink() or H.STOP.exists() or not H.RUN.is_file() or H.RUN.is_symlink():
        raise E.SafetyError('Hive stopped/changed during stale-state inspection; no recovery')
    if (H.read_lease() is not None or P.authorize_activation()!=grant or
            L.require_q4ks_candidate_authorization(port).get('launch_id')!=token or
            H.active_api_connections(port) or E.active_engine()!='none'):
        raise E.SafetyError('Qwen4 ownership, client, or authorization gate changed; no recovery')
    E.launch_gate(port)
    if cancelled() or H.STOP.is_symlink() or H.STOP.exists() or _live_session_member(identity['sid']) is not None:
        raise E.SafetyError('Hive stop or a Qwen4 process appeared before archive; no recovery')
    current=path.lstat()
    stamp=(current.st_dev,current.st_ino,current.st_mtime_ns,current.st_size)
    if stamp!=file_identity:
        raise E.SafetyError('Existing Qwen4 state changed during inspection; no recovery')
    while True:
        target=path.with_name(f"server.json.stale-{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(8)}")
        try:
            os.link(path,target,follow_symlinks=False)
            break
        except FileExistsError:
            continue
    archived=target.lstat()
    if (archived.st_dev,archived.st_ino)!=(current.st_dev,current.st_ino):
        target.unlink(missing_ok=True)
        raise E.SafetyError('Qwen4 state changed during atomic archive; no process was signalled')
    before_unlink=path.lstat()
    if (before_unlink.st_dev,before_unlink.st_ino,before_unlink.st_mtime_ns,before_unlink.st_size)!=stamp:
        target.unlink(missing_ok=True)
        raise E.SafetyError('Qwen4 state changed before archive completion; no process was signalled')
    path.unlink()
    dirfd=os.open(state_root,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
    try: os.fsync(dirfd)
    finally: os.close(dirfd)
    return target


def start(args, state_root, lock):
    commissioning=False
    grant=None
    if args.trial:
        case=args.trial
        inherited=H.inherited_launch_reservation_fd()
        lease_id=os.environ.get('HOSTLLM_LAUNCH_LEASE_ID')
        if inherited is None or not lease_id:
            raise E.SafetyError('Qwen4 trial requires its own inherited serialized reservation')
        P.authorize_activation(trial=True,lease=lease_id)
        require_trial_coordination(P.BENCH_PORT,lease_id)
        token=None
    else:
        grant=P.authorize_activation()
        case=grant['case']
        commissioning=(grant['phase']=='hive-commissioning')
        lease_id=None
        claim=await_stock_hive_authorization(P.BENCH_PORT if commissioning else 8080,cancelled=lambda:args.interrupted)
        token=claim['launch_id']
        if case == P.C99.CASE:
            P.C99.attempt(grant, hashlib.sha256(token.encode()).hexdigest())
        if os.readlink('/hive/miners/custom/llm-hosting/current')!='profiles/'+P.HIVE_PROFILE:
            raise E.SafetyError('Current Hive pointer is not Qwen4')
    isolated=bool(args.trial or commissioning)
    if state_root!=P.case_state(case,isolated):
        raise E.SafetyError('Grant and isolated Qwen4 state namespace disagree')
    cfg=P.configuration(case,trial=isolated);port=cfg['port'];slots=cfg['parallel']
    groups=P.case_recipe(case)[1]
    version,source,engine=P.case_runtime(case)
    api_key=L.consume_api_key()
    if isolated and api_key:
        raise E.SafetyError('No API keys are used in the private loopback tests')
    headers={'Authorization':'Bearer '+api_key} if api_key else {}
    save=None;proc_state=None;child=None;identity=None
    log=state_root/f'frontend-{time.time_ns()}.log'
    with H.launch_reservation() as reservation:
        if args.trial or commissioning:
            if L.read_state() is not None:
                raise E.SafetyError('Isolated Qwen4 state from an earlier run needs exact inspection; no adoption')
        else:
            archived=quarantine_stale_hive_state(state_root,case,port,version,source,engine,grant,token,
                                                  cancelled=lambda:args.interrupted)
            if archived:
                print('[llm-hosting] archived verified-dead Qwen4 state '+archived.name+'; no process was adopted.',flush=True)
        if L.read_state() is not None:
            raise E.SafetyError('Qwen4 state remains after the exact stale-state recovery check; no adoption')
        if E.active_engine()!='none':
            raise E.SafetyError('Another LLM exists; Qwen4 will not start')
        E.launch_gate(port)
        print('Checking exact model/runtime/vision bytes before spawn.',flush=True)
        P.case_ready(case,full=True)
        if args.trial:
            P.authorize_activation(trial=True,lease=lease_id)
            require_trial_coordination(port,lease_id)
        else:
            if P.authorize_activation()!=grant:
                raise E.SafetyError('Ordinary Hive launch grant changed before spawn')
            if L.require_q4ks_candidate_authorization(port)['launch_id']!=token:
                raise E.SafetyError('Normal Hive launch authorization changed')
        if E.active_engine()!='none':
            raise E.SafetyError('An LLM appeared during preparation; no spawn')
        if case == P.C99.CASE:
            P.C99.attempt(grant, hashlib.sha256(token.encode()).hexdigest())
            E.launch_gate(8080)
        capacity(True, qualification=case == P.C99.CASE);E.launch_gate(port)
        if args.interrupted:
            raise E.SafetyError('Cancelled before Qwen4 frontend spawn')
        cfg['log']=str(log.with_name(log.stem+'-engine.log'))
        private=state_root/'run-config.json'
        L.write_private_run_config(private,cfg)
        config_path=str(private)
        try:
            if api_key:
                config_path,directory,record=L.create_ephemeral_auth_config({**cfg,'api_key':api_key})
                save={'runtime_config_dir':directory,'runtime_config_dir_identity':record}
            cmd=[str(P.PYTHON),'-B','-m','serve.server','--engine','strata','--config',config_path,
                 '--host',cfg['host'],'--port',str(port),'--offline']
            if not api_key:
                cmd+=['--no-api-key']
            linked={'preexec_fn':parent_death_check(os.getpid())} if case in P.RELEASE_CASES else {}
            with log.open('x') as out:
                child=subprocess.Popen(cmd,cwd=cfg['cwd'],env=P.serving_environment(state_root,token),
                                       stdout=out,stderr=subprocess.STDOUT,start_new_session=True,**linked)
            identity=L.capture_spawn_identity(child,P.PYTHON,cmd,timeout=4)
            proc_state={'identity':identity,'profile':P.PROFILE,'runtime_version':version,
                        'source_commit':source,'port':port,'log':str(log),'config':str(private),
                        'parallel':slots,'batch_groups':groups,'recipe':case,'hive_commissioning':commissioning,
                        'allowed_executables':[str(P.PYTHON.resolve()),str(engine),str(P.VISION)]}
            if token:
                proc_state['hive_launcher_identity']=L._verified_hive_process_parent(identity,token)
                proc_state['hive_launch_id_sha256']=hashlib.sha256(token.encode()).hexdigest()
            if lease_id:proc_state['hosting_lease_id']=lease_id
            if save:proc_state.update(save)
            L.write_state(proc_state)
        except BaseException:
            # No numeric PID fallback or guessed identity, even for a failed startup.
            if identity and child and child.poll() is None:
                E.signal_identity(identity,signal.SIGTERM)
                child.wait(timeout=25)
            if save:L.remove_ephemeral_auth_config(save)
            raise
        if args.trial:
            H.release_inherited_launch_reservation()
        fcntl.flock(reservation.fileno(),fcntl.LOCK_UN)
        fcntl.flock(lock,fcntl.LOCK_UN)
    print('Loading Qwen4 Heretic Q8 with native 1,048,576 context.',flush=True)
    next_guard=0.;ready=False
    deadline=time.monotonic()+540
    try:
        while not args.interrupted:
            if child.poll() is not None:
                raise E.SafetyError(f'Qwen4 frontend exited ({child.returncode}); inspect private log')
            if not L.remember_children(proc_state):
                break
            if time.monotonic()>=next_guard:
                with (state_root/'lifecycle.lock').open('a') as run_lock:
                    fcntl.flock(run_lock,fcntl.LOCK_EX)
                    current=L.read_state()
                    if current is None or not E.same_process(current['identity'],identity) or current.get('stop_requested'):
                        break
                    variant(current,bool(args.trial),commissioning)
                    if token:
                        L.require_hive_launch_identity(current)
                        L.require_q4ks_candidate_authorization(port)
                        if case == P.C99.CASE:
                            P.C99.attempt(grant, current['hive_launch_id_sha256'])
                            from localllm.hive import switch_status as status
                            if (H.service_state() != 'active' or os.path.lexists(status.JOURNAL) or
                                    os.readlink(status.CURRENT) != 'profiles/' + P.PROFILE):
                                raise E.SafetyError('Qwen4 .99 lost active admission or coordination')
                        if commissioning and P.authorize_activation()!=grant:
                            raise E.SafetyError('Ordinary Hive commissioning grant changed or expired')
                    else:
                        P.authorize_activation(trial=True,lease=lease_id)
                        require_trial_coordination(port,lease_id)
                    L.runtime_gate(current)
                    capacity(False, qualification=case == P.C99.CASE)
                next_guard=time.monotonic()+3
            if not ready:
                try:
                    normalized_health(port,slots,headers,version=version)
                    L.require_frontend_listener(proc_state,port)
                    L.verify_batch_groups(proc_state,version,slots,groups)
                except (urllib.error.URLError,TimeoutError,ConnectionError):
                    if time.monotonic()>=deadline:
                        raise E.SafetyError('Qwen4 did not expose the expected loaded API before the deadline')
                else:
                    print(f'Qwen4 API ready: {slots} slot(s), {P.CONTEXT} native per chat, BF16 CPU vision; case={case}.',flush=True)
                    ready=True
            time.sleep(0.5)
    except Exception as exc:
        # Preserve the first refusal locally even if strict teardown refuses a
        # transient member too. Evidence is not stop or start authority.
        with log.with_suffix('.launcher-error.txt').open('x') as out:
            out.write(f'{type(exc).__name__}: {exc}\n')
        raise
    finally:
        fcntl.flock(lock,fcntl.LOCK_EX)
        L.stop(expected=proc_state)
        child.wait(timeout=25)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    for opt in ('check-ready','start','stop'):
        g.add_argument('--'+opt,action='store_true')
    g.add_argument('--trial',choices=P.CASES)
    ap.add_argument('--stop-trial',action='store_true')
    ap.add_argument('--full-readiness',action='store_true')
    ap.add_argument('--case-ready',choices=(*P.CASES,*P.RELEASE_CASES))
    a=ap.parse_args()
    if a.stop_trial and not a.stop:ap.error('--stop-trial requires --stop')
    if (a.full_readiness or a.case_ready) and not a.check_ready:ap.error('Readiness options require --check-ready')
    if os.geteuid()!=1000 or Path.home()!=P.HOME:raise E.SafetyError('Qwen4 launcher requires actual UID1000')
    os.umask(0o077)
    if a.check_ready:
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise E.SafetyError('Readiness requires GPUs hidden')
        P.case_ready(a.case_ready,full=a.full_readiness)
        if a.case_ready != P.C99.CASE:
            P.state_check(P.case_state(a.case_ready,False))
        P.state_check(P.case_state(a.case_ready,True))
        if a.case_ready == P.C99.CASE:
            P.C99.cpu_probe(P.cpu_environment())
        elif a.case_ready in P.C89.CASES:
            P.C89.cpu_probe(P.cpu_environment(),case=a.case_ready)
        elif a.case_ready in P.C74.CASES:
            P.C74.cpu_probe({**P.cpu_environment(),'LD_LIBRARY_PATH':str(P.TOOLKIT/'lib64')})
        print(READY);return
    state=E.strata_state()
    if (a.trial or a.stop_trial) and state!=P.TRIAL_HOME:
        raise E.SafetyError('Qwen4 isolated state required')
    P.state_check(state)
    a.interrupted=False
    def interrupt(_signum,_frame):
        a.interrupted=True
    for s in (signal.SIGTERM,signal.SIGINT):signal.signal(s,interrupt)
    # Abort before Popen if the root supervisor cancelled while hashing.
    if H.STOP.is_symlink():raise E.SafetyError('Unsafe Hive stop marker')
    with (state/'lifecycle.lock').open('a') as lock:
        current=L.acquire_action_lock(lock,stopping=a.stop)
        if a.stop:
            variant(current,a.stop_trial,state in (P.TRIAL_HOME,P.CUDA74_TRIAL_HOME,P.CUDA89_TRIAL_HOME,P.ENGINE89_TRIAL_HOME,P.CUDA99_TRIAL_HOME) and not a.stop_trial)
            L.stop(expected=current)
        else:
            start(a,state,lock)


if __name__=='__main__':
    try:main()
    except (E.SafetyError,OSError,ValueError,TypeError,KeyError,subprocess.SubprocessError) as exc:
        print('BLOCKED: '+str(exc),file=sys.stderr);raise SystemExit(1)
