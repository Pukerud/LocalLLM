#!/usr/bin/env python3
"""Bounded, renter-first Qwen4 four-card comparison; leave the measured winner serving.

Only a fresh explicit invocation may start the sweep. Existing [25] must be
idle and Hive-owned. Loopback trials use the same exact expiry/stop policy as
commissioning. All GPU faults, changes of owner, and failed engine runs abort
rather than retry. Audit receipts are data, never stop/start authority.
"""
import argparse
import csv
import os
from pathlib import Path
import re
import secrets
import signal
import statistics
import subprocess
import time
import urllib.error

import commission_qwen4_hive as C
import engine_safety as E
import hive_profile_switch as S
import hosting_lifecycle as H
import qualify_qwen4_heretic as Q
import qwen4_heretic_profile as P
import qwen4_heretic_strata_launcher as L

BASE='recover-2gpu'
LAN=8080
CLIENT=P.REPO/'tests/qwen4_quick_client.py'
ROUNDS=tuple(P.QUICK_LAYOUTS)
POLICY='qwen4_heretic_profile.py'


def refreshed_baseline(old):
    fresh=P.contract(BASE)
    if old!={**fresh,'policy':{**fresh['policy'],POLICY:old.get('policy',{}).get(POLICY)}}:
        raise E.SafetyError('Baseline changed beyond the reviewed additive Qwen4 recipe policy')
    return fresh


def replace_grant(before, after):
    # Caller owns both locks. Only replace the exact ordinary grant/permit we
    # observed or published, without an unreadable or partially written file.
    def check():
        actual=P.checked_json(P.APPROVAL,0)
        if actual!=before:raise E.SafetyError('Qwen4 grant changed; do not overwrite')
        return P.APPROVAL.lstat()
    st=check()
    tmp=P.APPROVAL.with_name('.quick-qwen4-'+secrets.token_hex(8))
    receipt=Q.start_grant(tmp,after)
    try:
        got=check()
        if (st.st_dev,st.st_ino)!=(got.st_dev,got.st_ino):raise E.SafetyError('Qwen4 grant inode changed')
        os.replace(tmp,P.APPROVAL)
    finally:
        if tmp.exists():Q.remove_grant(tmp,receipt)


def state(case,port):
    st=Q.state(P.STATE_HOME if port==LAN else P.TRIAL_HOME)
    if st is not None and (st.get('recipe'),st.get('profile'),st.get('port'),st.get('runtime_version'),
             st.get('hive_commissioning'),st.get('parallel'),st.get('batch_groups'))!=(
             case,P.PROFILE,port,P.VERSION,port!=LAN,*P.CASES[case][:2]):
        raise E.SafetyError('Different Qwen4 frontend state appeared; no adoption')
    return st


def native_placement(st,case):
    cfg=P.configuration(case,trial=st['port']!=LAN);slots,groups=P.CASES[case][:2]
    native=[p for p in Q.L.family(st) if p['exe']==str(P.ENGINE)]
    if len(native)!=1:raise E.SafetyError('Exact native engine not proved')
    p=native[0];args=p['cmd'];fixed=cfg['args']
    wants={'--layer-split':cfg['layer_split']}
    for k in ('--max-context','--native','--ple-gguf','--prefill','--kv','--kv-resident','--vram-reserve-mib'):
        wants[k]=fixed[fixed.index(k)+1]
    if slots>1:wants.update({'--batch':str(slots),'--batch-groups':str(groups)})
    if (any(args.count(k)!=1 or args[args.index(k)+1:args.index(k)+2]!=[v] for k,v in wants.items()) or
            any(k in args for k in ('--mtp','--rope-scaling','--rope-scale')) or '--no-prefill-borrow' not in args):
        raise E.SafetyError('Native quant/context/batch or split arguments differ')
    env=(Path('/proc')/str(p['pid'])/'environ').read_bytes().split(b'\0')
    required={'CUDA_VISIBLE_DEVICES':','.join(map(str,cfg['gpu'])),'CUDA_DEVICE_ORDER':'PCI_BUS_ID',
              **{k:cfg['env'][k] for k in ('STRATA_HANDOFF_PIPE','STRATA_P2P_HANDOFF','STRATA_PREFILL_PIPE','STRATA_PIPED_CONCURRENT')}}
    if any(f'{k}={v}'.encode() not in env for k,v in required.items()):
        raise E.SafetyError('Native device order/transfer configuration differs')
    rows=E.command_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'])
    used={u.strip() for u,pid,mem in csv.reader(rows.splitlines(),skipinitialspace=True)
          if pid==str(p['pid']) and mem.isdecimal() and int(mem)>1000}
    if used!={Q.A.GPUS[i] for i in cfg['gpu']} or not E.same_process(p,E.proc(p['pid'])):
        raise E.SafetyError('Expected physical GPUs are not all used by the exact engine')
    return {'physical_gpu_order':cfg['gpu'],'cuts':cfg['layer_split'],'slots':slots,'groups':groups}


def idle(case,port):
    return C.idle_metrics(L.local_get('metrics',port)['live'],P.CASES[case][0]) and not H.active_api_connections(port)


def choose(rows):
    # Compare end-to-end four-request makespan and the mixed-load tail, not
    # the sum of per-slot timings. Avoid noise-driven wins within 3 percent.
    def score(r):
        return .70*statistics.median(x['wall_s'] for x in r['four'])+.30*r['mixed']['wall_s']
    best=min(map(score,rows.values()))
    eligible=[key for key,r in rows.items() if score(r)<=1.03*best]
    return min(eligible,key=lambda key:(-P.CASES[key][0],rows[key]['mixed']['last_ttft_s'],score(rows[key])))


class Sweep:
    def __init__(self,private):
        self.private=private
        self.data=Q.CAL/private.name
        self.boot=P.boot()
        self.expected=None
        self.normal=None
        self.active=None
        self.final=False
        self.results={}
        self.resources={}
        self.placement={}
        self.request_caps={}
        self.skipped={}
        self.winner=None

    def gate(self):
        C.gate(C.TARGET)
        if (P.boot()!=self.boot or P.TRIAL_APPROVAL.exists() or P.TRIAL_APPROVAL.is_symlink() or Q.baseline_state() or
                not S.package_current(P.PROFILE) or not S.package_current(Q.OLD)):
            raise E.SafetyError('Boot, exact bundle or coordination changed; no takeover')

    def inspect(self,case,port,identity=None):
        self.gate()
        st=state(case,port)
        if not st or (identity is not None and not E.same_process(identity,st['identity'])):
            raise E.SafetyError('Exact current frontend changed; no replacement accepted')
        if H.STOP.exists() or H.STOP.is_symlink() or not H.RUN.is_file() or H.RUN.is_symlink():
            raise E.SafetyError('Hive no longer authorizes the foreground case; no retry')
        ident=Q.token_proof(st,S.inspect_owned_workload(),port)
        status=L.normalized_health(port,P.CASES[case][0])
        if status['context'].get('native')!=P.CONTEXT:
            raise E.SafetyError('Native 1M not reported')
        return st,ident

    def begin(self):
        self.gate(); Q.require_miner_environment()
        old=P.checked_json(self.private/'original-grant.private.json',0,private=True)
        self.normal=refreshed_baseline(old)
        with Q.selector_reservation():
            st,ident=self.inspect(BASE,LAN)
            self.placement[BASE]=native_placement(st,BASE)
            replace_grant(old,self.normal);self.expected=self.normal
            if P.authorize_activation()!=self.normal:raise E.SafetyError('Baseline policy refresh failed')
            if not idle(BASE,LAN) or Q.state(P.TRIAL_HOME):
                raise E.SafetyError('Live users or existing trial; nothing stopped')
            self.active=(BASE,LAN,ident)
        subprocess.run(Q.owner(['/bin/mkdir','-m','700',self.data]),check=True,timeout=10)

    def change(self,case,port,*,short_deadline=800):
        prev,old_port,birth=self.active
        with Q.selector_reservation():
            st,_=self.inspect(prev,old_port,birth)
            elsewhere=P.BENCH_PORT if old_port==LAN else LAN
            if (not idle(prev,old_port) or H.active_api_connections(elsewhere) or
                    Q.state(P.TRIAL_HOME if elsewhere==P.BENCH_PORT else P.STATE_HOME)):
                raise E.SafetyError('A live session or namespace appeared; nothing stopped')
            if P.authorize_activation()!=self.expected:raise E.SafetyError('Expected exact grant changed; no stop')
            self.inspect(prev,old_port,birth)
            if not idle(prev,old_port):raise E.SafetyError('A new client arrived; nothing stopped')
            S.stop_owned_v31(P.PROFILE)
            self.active=None
            self.gate()
            if (S.inspect_owned_workload() or S.llm_processes() or H.gpu_jobs() or not H.STOP.is_file() or
                    H.STOP.is_symlink() or H.RUN.exists() or H.RUN.is_symlink() or Q.state(P.STATE_HOME) or Q.state(P.TRIAL_HOME)):
                raise E.SafetyError('Stock Hive or another workload changed during drain; no start')
            L.capacity(True);E.launch_gate(port)
            permit=P.contract(case) if port==LAN else P.commissioning_contract(case,int(time.monotonic())+short_deadline,boot_id=self.boot)
            replace_grant(self.expected,permit);self.expected=permit
            if P.authorize_activation()!=permit:raise E.SafetyError('New grant verification failed')
            self.gate()
            if S.inspect_owned_workload() or H.RUN.exists() or not H.STOP.is_file() or H.STOP.is_symlink():
                raise E.SafetyError('Another activity appeared before normal Hive start; no duplicate')
            E.launch_gate(port)
            S.run([H.MINER,'start'],timeout=70)
        print(f'{case}: normal Hive start, waiting for {port}',flush=True)
        until=time.monotonic()+330;observed=None
        while time.monotonic()<until:
            self.gate()
            if H.STOP.exists() or H.STOP.is_symlink():raise E.SafetyError(f'Hive stopped {case}; no retry')
            st=state(case,port)
            if st:
                if observed and not E.same_process(observed,st['identity']):raise E.SafetyError('Frontend replaced during load')
                observed=st['identity']
                try:L.normalized_health(port,P.CASES[case][0])
                except (OSError,urllib.error.URLError):pass
                else:
                    st,ident=self.inspect(case,port,observed)
                    self.placement[case]=native_placement(st,case)
                    self.active=(case,port,ident)
                    print(f'{case}: {self.placement[case]} live',flush=True)
                    return
            time.sleep(2)
        raise E.SafetyError(f'{case} did not become ready by the bounded deadline; no retry')

    def sample(self,case,mode):
        case0,port,ident=self.active
        if case!=case0:raise E.SafetyError('Client would target the wrong experiment')
        self.inspect(case,port,ident)
        if not idle(case,port):raise E.SafetyError('Existing user traffic; no synthetic request sent')
        print(f'{case}: {mode}',flush=True)
        deadline=time.monotonic()+105
        path=self.data/(case+'-'+mode+'.json')
        resource=self.resources.setdefault(case,[])
        with Q.private_output(self.private/(case+'-'+mode+'.log')) as out:
            job=subprocess.Popen(Q.owner([P.PYTHON,'-B',CLIENT,'--case',case,'--mode',mode,'--out',path]),
                                 stdout=out,stderr=subprocess.STDOUT)
            try:
                while job.poll() is None:
                    self.inspect(case,port,ident)
                    resource.append(Q.resource_snapshot())
                    if time.monotonic()>=deadline:raise E.SafetyError('Short benchmark deadline; no retry')
                    time.sleep(1.5)
            finally:
                if job.poll() is None:
                    p=E.proc(job.pid)
                    if p and p['exe']=='/usr/sbin/runuser' and p['uid']==0 and p['ppid']==os.getpid():
                        E.signal_identity(p,signal.SIGTERM)
                    job.wait(timeout=15)
            if job.returncode:raise E.SafetyError(f'{case}/{mode} did not verify; see its private log')
        self.inspect(case,port,ident)
        resource.append(Q.resource_snapshot())
        raw=P.checked_json(path,1000,private=True)
        if raw.get('complete') is not True or (raw.get('case'),raw.get('mode'))!=(case,mode):
            raise E.SafetyError('Incomplete or mismatched short fixture evidence')
        return raw['result']

    def run(self):
        self.begin();self.results[BASE]=self.sample(BASE,'bench')
        P.preflight(offline=False,full=True)  # Before the first drain; normal launcher still checks every spawn.
        for case in ROUNDS:
            if P.CASES[case][0]==4 and not Q.four_slot_headroom(self.resources.get(ROUNDS[0],[])):
                self.skipped[case]='Current four-card two-slot measurements lacked the existing four-slot headroom margin'
                continue
            self.change(case,P.BENCH_PORT)
            self.results[case]=self.sample(case,'bench')
            print(f'{case}: four-client {statistics.median(r["aggregate_tok_s"] for r in self.results[case]["four"]):.1f} tok/s',flush=True)
        candidates={case:r for case,r in self.results.items() if case!=BASE}
        if not candidates:raise E.SafetyError('No verified multi-slot candidate')
        self.winner=choose(candidates)
        print(f'Best measured multi-agent recipe: {self.winner}',flush=True)
        self.change(self.winner,LAN)
        proof=self.sample(self.winner,'lan')
        if proof.get('occupied')!=P.CASES[self.winner][0] or proof.get('retrieval',{}).get('ordered_codes')!=4:
            raise E.SafetyError('LAN occupancy or abbreviated retrieval did not verify')
        self.request_caps=proof['retrieval']
        self.final=True
        print('Winner serving on the ordinary key-free LAN with vision and native 1M configured; no rollback queued.',flush=True)

    def close(self,error):
        # Revoking this task's exact temporary grant also makes an extant
        # loopback owner yield itself. No new workload is ever started by cleanup.
        try:
            if self.expected is not None and self.expected!=self.normal and not self.final and P.boot()==self.boot:
                with Q.selector_reservation():replace_grant(self.expected,self.normal)
        finally:
            Q.save(self.private/'closed.private.json',{'boot':self.boot,'winner':self.winner,'normal_lan_verified':self.final,
                   'error':error,'placement':self.placement,'resources':self.resources,'samples':self.results,
                   'short_retrieval':self.request_caps,'skipped':self.skipped,'automatic_retry':False})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--explicit-operator-short-sweep',action='store_true',required=True)
    ap.add_argument('--private-case',required=True)
    args=ap.parse_args()
    if os.geteuid()!=0 or not re.fullmatch(r'quick-quad-[0-9]{19}',args.private_case):ap.error('exact root-private sweep required')
    path=Q.PRIVATE/args.private_case
    if any(p.is_symlink() for p in (path,Q.PRIVATE)) or path.stat().st_uid or path.stat().st_mode&0o077:
        ap.error('unsafe private sweep directory')
    if (path/'closed.private.json').exists():ap.error('do not replay a dated sweep')
    os.umask(0o022)
    for s in (signal.SIGINT,signal.SIGTERM):signal.signal(s,Q.mark_stop)
    sweep=Sweep(path);error=None
    try:sweep.run()
    except BaseException as exc:
        error=str(exc) if isinstance(exc,E.SafetyError) else f'{type(exc).__name__}: {exc}'
        raise
    finally:sweep.close(error)


if __name__=='__main__':main()
