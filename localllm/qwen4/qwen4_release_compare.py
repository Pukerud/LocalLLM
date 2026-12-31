#!/usr/bin/env python3
"""Explicit, bounded .73 vs .74 Qwen4 window; no preparation or action on import.

Run only from the installed checkout after fresh operator confirmation. Test
on loopback. Keep the current weights, frontend, devices, slots and context.
Ordinary Hive owns every server. A hardware, rental or identity change stops
the experiment, not the other workload. Receipts are never authority.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import signal
import statistics
import subprocess
import time
import urllib.error

from localllm.core import engine_safety as E, hosting_lifecycle as H
from localllm.hive import hive_profile_switch as S
from localllm.qwen4 import commission_qwen4_hive as C, qualify_qwen4_heretic as Q
from localllm.qwen4 import qwen4_heretic_profile as P, qwen4_heretic_strata_launcher as Launch

V = P.C74
PRIVATE = Path('/var/lib/localllm-strata/qwen4-v0174-20261204')
CAL = P.F.DATA / 'calibration/qwen4-v0174-20261204'
CLIENT = P.REPO / 'tests/qwen4_release_client.py'
LAN = 8080
EXPECTED_CHECKOUT = Path('/home/user/LocalLLM')
REFERENCE_SHA256 = 'f9ad87d800eca61bdb80b1d1b307f9356e5fe9a5fea256a135406c32b84b0e4b'  # comparison data only
PLAIN_REFERENCE = PRIVATE/'live-74f12f0512e884bad4cc/closed.private.json'
PLAIN_REFERENCE_SHA256 = '5409b0b19a14caa4aa13df98c9b39bb9fc3e5a1b411b1984e5e16ba9bd95db4a'


def need(ok, message):
    if not ok:
        raise E.SafetyError(message)


def presence(path):
    return path.exists() or path.is_symlink()


def replace_grant(prior, new):
    """Caller owns the normal selector and lifecycle locks. Replace only our exact value/inode."""
    path = P.APPROVAL
    st = path.lstat()
    need(P.checked_json(path,0)==prior,'Current Qwen4 grant changed; not overwritten')
    tmp = path.with_name('.cuda74-'+secrets.token_hex(12))
    r = Q.start_grant(tmp,new)
    try:
        x = path.lstat()
        need((st.st_dev,st.st_ino)==(x.st_dev,x.st_ino) and P.checked_json(path,0)==prior,
             'Qwen4 grant inode or content changed; not overwritten')
        os.replace(tmp,path)
    finally:
        if tmp.exists():Q.remove_grant(tmp,r)


def stock_screen(wrappers):
    # The stock CLI addresses miner screens, not numeric Linux PIDs. Prove
    # exactly one ordinary screen and its one direct custom miner-run first.
    z=subprocess.run(['/usr/bin/screen','-ls','miner'],text=True,capture_output=True,timeout=4)
    rows=re.findall(r'^\s*(\d+)\.miner\s+[^\n]*\((?:Attached|Detached)\)\s*$',z.stdout,re.M)
    need(not re.search(r'\d+\.miner[^\s]',z.stdout),'Another miner screen query/session is present; no stock command')
    if not wrappers:
        need(not rows and z.returncode==1 and re.search(r'No Sockets found',z.stdout,re.I),
             'Stock miner screen did not drain; no duplicate start')
        return None
    need(len(wrappers)==len(rows)==1 and z.returncode==0,'Expected one ordinary stock miner screen; no stop')
    sid=int(rows[0]); p=E.proc(sid)
    need(p and p['uid']==0 and p['exe']=='/usr/bin/screen' and '/hive/etc/screenrc.miner' in p['cmd'],
         'Screen process does not match the normal Hive launcher')
    current=next(iter(wrappers.values())); child=None
    for _ in range(10):
        live=E.proc(current['pid'])
        if not E.same_process(current,live) or live['ppid']!=current['ppid']:break
        if live['ppid']==sid:
            child=live;break
        if live['ppid']<=1:break
        current=E.proc(live['ppid'])
        if not current:break
    need(child and child['uid']==0 and child['exe'] in ('/usr/bin/bash','/bin/bash') and
         child['cmd'][1:]==['/hive/bin/miner-run','custom','1'] and E.same_process(p,E.proc(sid)),
         'Wrappers do not descend from one exact ordinary custom miner-run')
    direct=set()
    for procdir in Path('/proc').iterdir():
        if not procdir.name.isdecimal():continue
        # An exiting task can give ENOENT on open or ESRCH on read. The exact
        # miner-run must still be seen and both identities re-proved below.
        try:fields=(procdir/'stat').read_text().rsplit(')',1)[1].split()
        except (FileNotFoundError, ProcessLookupError):continue
        if fields[0] not in ('Z','X','x') and int(fields[1])==sid:direct.add(int(procdir.name))
    end=E.proc(child['pid'])
    need(direct=={child['pid']} and E.same_process(child,end) and end['ppid']==sid and E.same_process(p,E.proc(sid)),
         'Unexpected stock miner screen window or changed parent; no stock command')
    return p


def placement(st, case):
    cfg = P.configuration(case,trial=st['port']!=LAN)
    _,_,engine=P.case_runtime(case)
    exact=[x for x in Q.L.family(st) if x['exe']==str(engine)]
    need(len(exact)==1,'One exact Qwen4 native engine was not proved')
    p,=exact
    argv=p['cmd']
    flags=('--max-context','--native','--native-dense-gguf','--pack','--ple-gguf','--ple-io','--prefill','--kv',
           '--kv-resident','--vram-reserve-mib','--spec')
    want={k:cfg['args'][cfg['args'].index(k)+1] for k in flags}
    groups=P.case_recipe(case)[1]
    proposals=V.DRAFTS.get(case,0)
    mapped=case in V.MAPPED or case==P.C89.OVERLAP
    want.update({'--batch':'4','--batch-groups':str(groups),'--layer-split':cfg['layer_split']})
    if proposals:want.update({'--mtp':str(P.MTP),'--spec-min-p':'0.5'})
    need(all(argv.count(k)==1 and argv[argv.index(k)+1:argv.index(k)+2]==[v] for k,v in want.items()) and
         not any(k in argv for k in ('--rope-scaling','--rope-scale','--control-vector','--loop-adapter')) and
         '--no-prefill-borrow' in argv and ('--mmap-experts' in argv)==mapped and
         all((k in argv)==bool(proposals) for k in ('--mtp','--batch-mtp')),
         'Exact live Qwen4 weights/context/scheduling flags differ')
    env=(Path('/proc')/str(p['pid'])/'environ').read_bytes().split(b'\0')
    checks={**cfg['env'],'CUDA_VISIBLE_DEVICES':','.join(map(str,cfg['gpu']))}
    need(all(f'{k}={v}'.encode() in env for k,v in checks.items()),'Exact Qwen4 placement/experiment environment differs')
    rows=E.command_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'])
    used={u.strip() for u,pid,mem in csv.reader(rows.splitlines(),skipinitialspace=True)
          if pid==str(p['pid']) and mem.strip().isdecimal() and int(mem)>1000}
    need(used==set(Q.A.GPUS) and E.same_process(p,E.proc(p['pid'])),'All four physical GPUs not verified on the exact candidate')
    if case in P.Pair.CASES:
        grant=P.authorize_activation()
        need(st['port']==P.BENCH_PORT and grant['case']==case and st['hive_commissioning'] is True,
             'Wrong .74 source-build arm')
        P.Pair.attempt(grant,st['hive_launch_id_sha256'])
        P.Pair.verify_process(case,p,env,cfg)
    if case in (*P.C89.CASES,*P.Pair.CASES):
        expected = [str(engine),'--serve',*cfg['args'],'--vision','--layer-split',cfg['layer_split'],
                    '--batch','4','--conversation-cache-min-tokens','1024']
        need(argv==expected, 'Qwen4 effective arguments differ from the fixed profile')
        metrics=Launch.local_get('metrics',st['port'])['engine']
        need(all(metrics.get(k)==v for k,v in {'model':P.PROFILE,'version':P.case_runtime(case)[0],'expert_slots':10240,
             'experts':10240,'drafting':'off','batch_slots':4,'batch_groups':2,'kv':'int8',
             'kv_resident':32768,'max_context':P.CONTEXT}.items()), 'Qwen4 live precision, residency or capacity differs')
        if case in P.Pair.CASES:
            need(all(type(metrics.get(k)) is int and metrics[k]==v for k,v in {'lookup':3,'spec':4,'mtp_max':2}.items()),
                 'Native lookup window changed')
    if mapped or proposals or case in (*P.C89.ENGINE_ONLY,*P.Pair.CASES):
        engine_log=Path(st['log']); engine_log=engine_log.with_name(engine_log.stem+'-engine.log')
        with engine_log.open('rb') as f:startup=f.read(1024*1024)
        if case in (*P.C89.ENGINE_ONLY,*P.Pair.CASES):
            need(b'expert arena:' in startup and b'experts via mmap' not in startup and
                 b'100% of the experts resident' in startup and b'STRATA_PIPED_CONCURRENT is off' not in startup,
                 'Full expert arena, residency or concurrent read mode not confirmed')
        if mapped:
            need(b'experts via mmap (--mmap-experts;' in startup and b'100% of the experts resident' in startup,
                 'Exact mapped weights and full GPU expert residency not proved; no benchmark')
        if proposals:
            msg=f'STRATA_PIPED_MTP: {groups} pipelined groups of {4//groups} slots draft up to {proposals} MTP proposal'
            need(msg.encode() in startup,'MTP was requested but native drafting groups were not reported; no benchmark')
    return {'order':cfg['gpu'],'cuts':cfg['layer_split'],'groups':groups,'slots':4}


def idle(port):
    need(C.idle_metrics(Launch.local_get('metrics',port)['live'],4) and not H.active_api_connections(port),
         'Live requests/connections present; no stop or synthetic client')


def resource_ok(s, *, for_mtp=False):
    return (len(s['gpu_free_mib'])==len(s['temp_c'])==4 and min(s['gpu_free_mib'])>=(6144 if for_mtp else 4096)
            and s['ram_available_mib']>=(26 if for_mtp else 24)*1024 and max(s['temp_c'])<79)


def measured_reference(path):
    """Use only the proven fixture numbers, never identities, permits or markers."""
    data=path.read_bytes()
    need(len(data)<=100000 and hashlib.sha256(data).hexdigest()==REFERENCE_SHA256,
         'Matched .73 measurement drifted; no historical baseline substitution')
    row=json.loads(data)['samples'][V.BASE]
    need(len(row['four'])==2 and all(x['peak_occupied']==4 for x in row['four']) and
         row['mixed']['peak_occupied']==4 and
         all(x['cache']==0 and x['n']==192 and x['p']=={180:3508,1500:28588}[x['lines']]
             for q in row['four']+[row['mixed']] for x in q['rows']),
         'Reference fixture was not the exact matched comparison')
    return row


def measured_plain_reference():
    # Extract only the same-fixture performance row. No prior grant or live identity.
    data=PLAIN_REFERENCE.read_bytes()
    need(len(data)<=100000 and hashlib.sha256(data).hexdigest()==PLAIN_REFERENCE_SHA256,
         'Matched plain .74 comparison data changed')
    row=json.loads(data)['samples'][V.PLAIN]
    need(row['features'] is True and row['short_retrieval']['ordered_codes']==4 and len(row['four'])==2 and
         all(b['peak_occupied']==4 and len(b['rows'])==4 for b in row['four']+[row['mixed']]) and
         all(x['cache']==0 and x['n']==192 and x['p']=={180:3508,1500:28588}[x['lines']]
             for b in row['four']+[row['mixed']] for x in b['rows']), 'Plain .74 reference fixture differs')
    return row


def active_drafts(bursts, *, repetitions=2):
    # Native acceptance on every request in the occupied bursts, not a solo
    # counter or a successful startup claim. placement() also proves the 2x2 layout.
    need(len(bursts)==repetitions and all(b['peak_occupied']==4 and len(b['rows'])==4 for b in bursts),
         'Fully occupied drafting burst evidence is missing')
    counts=[(q.get('draft_n'),q.get('draft_accepted')) for b in bursts for q in b['rows']]
    need(all(type(n) is int and type(a) is int and 0<a<=n for n,a in counts),
         'Native accepted proposals not proved in every four-agent stream; no promotion')
    return counts


def mtp_wins(plain, mtp):
    a,b=plain['join'],mtp['join']
    return (mtp.get('features') is True and len(mtp.get('observed_verify_counters',()))==8 and
            all(x['wall_s']<y['wall_s'] for x,y in zip(mtp['four'],plain['four'])) and
            mtp['mixed']['wall_s']<=plain['mixed']['wall_s'] and
            mtp['mixed']['last_ttft_s']<=1.10*plain['mixed']['last_ttft_s'] and
            all(b[k]<=a[k] for k in ('max_writer_gap_during_read_s','longest_writer_gap_s')) and
            b['reader_ttft_s']<=1.10*a['reader_ttft_s'] and
            all(solo(mtp,n)<=1.05*solo(plain,n) for n in (180,1500)))


def score(row):
    return .70*statistics.median(x['wall_s'] for x in row['four'])+.30*row['mixed']['wall_s']


def solo(row, n):
    return statistics.median(x['seconds'] for x in row['solo'] if x['lines']==n)


def compare(rows):
    """Modest noise band and no solo/short burst regression. Test scheduler vs plain .74."""
    base=rows[V.BASE]
    winners=[V.BASE]
    for case in (V.PLAIN,V.MTP):
        if case not in rows:continue
        r=rows[case]
        if (score(r)<=.95*score(base) and all(solo(r,n)<=1.05*solo(base,n) for n in (180,1500)) and
                r['mixed']['last_ttft_s']<=1.10*base['mixed']['last_ttft_s'] and r.get('features') is True):
            winners.append(case)
    winner=min(winners,key=lambda c:score(rows[c]))
    if V.OVERLAP in rows and V.PLAIN in rows:
        a,b=rows[V.PLAIN],rows[V.OVERLAP]
        j0,j1=a['join'],b['join']
        if (b.get('features') is True and b.get('observed_concurrent_native_rows',0)>0 and
                (V.PLAIN in winners or score(b)<=.95*score(base)) and
                score(b)<=1.03*score(rows[winner]) and
                all(solo(b,n)<=1.05*solo(base,n) for n in (180,1500)) and
                j0['max_writer_gap_during_read_s']>.25 and
                j1['max_writer_gap_during_read_s']<=.75*j0['max_writer_gap_during_read_s'] and
                j1['reader_ttft_s']<=1.35*j0['reader_ttft_s'] and all(x>0 for x in j1['emissions_during_prefill'])):
            winner=V.OVERLAP
    return winner


class Session:
    def __init__(self, directory, *, fallback=V.BASE):
        need(fallback in (V.BASE,V.PLAIN),'Unknown LAN fallback recipe')
        self.fallback=fallback
        self.path=directory
        self.owner_out=CAL/directory.name
        self.boot=P.boot()
        self.grant=None
        self.base=None
        self.active=None
        self.expected_load=None
        self.rows={}
        self.resources={}
        self.winner=None
        self.lan_confirmed=False
        self.skip={}
        self.stage='precheck'

    def gate(self, *, markers=True):
        Q.health_gate()
        need(P.boot()==self.boot and H.service_state()=='active' and os.readlink(S.CURRENT)=='profiles/'+P.PROFILE and
             S.package_current(P.PROFILE) and H.read_lease() is None and not presence(S.JOURNAL) and
             not presence(P.TRIAL_APPROVAL),'Boot, admission, exact Qwen4 bundle or lease changed; no takeover')
        if markers:
            need(not presence(H.STOP) and H.RUN.is_file() and not H.RUN.is_symlink(),
                 'Stock Hive no longer authorizes this run; no retry')
        if self.grant is not None:
            actual=(P.authorize_activation() if self.grant['case'] in P.Pair.CASES else P.checked_json(P.APPROVAL,0))
            need(actual==self.grant,'Current Qwen4 permission was changed externally; no takeover')

    def state(self, case, port):
        p=P.case_state(case,port!=LAN)
        st=Q.state(p)
        if st is not None:
            version,source,exe=P.case_runtime(case)
            need((st.get('profile'),st.get('recipe'),st.get('runtime_version'),st.get('source_commit'),st.get('port'),
                  st.get('parallel'),st.get('batch_groups'),st.get('hive_commissioning'))==
                 (P.PROFILE,case,version,source,port,*P.case_recipe(case)[:2],port!=LAN) and
                 st.get('allowed_executables')==[str(P.PYTHON.resolve()),str(exe),str(P.VISION)],
                 'A different frontend appeared; no replacement adoption')
        return st

    def verify(self, case, port, birth=None):
        self.gate()
        st=self.state(case,port)
        need(st is not None and (birth is None or E.same_process(birth,st['identity'])),
             'Exact measured frontend changed; no replacement accepted')
        born=Q.token_proof(st,S.inspect_owned_workload(),port)
        Launch.normalized_health(port,4,version=P.case_runtime(case)[0])
        return st,born

    def start(self, case, port):
        # Initial CPU revalidation is done before the original drain; the ordinary
        # launcher still full-hashes the chosen payload before each spawn.
        with Q.selector_reservation():
            self.gate(markers=False)
            if self.active is not None:
                previous,old_port,identity=self.active
                self.verify(previous,old_port,identity);idle(old_port)
                stock_screen(S.inspect_owned_workload())
                self.verify(previous,old_port,identity);idle(old_port)
                if case in V.DRAFTS and port==P.BENCH_PORT:
                    need(resource_ok(Q.resource_snapshot(),for_mtp=True),
                         'Draft headroom changed before owned drain; nothing stopped')
                self.stage='draining'
                S.stop_owned_v31(P.PROFILE)
                self.active=None
            need(not (S.inspect_owned_workload() or S.llm_processes() or H.gpu_jobs()) and
                 not presence(H.RUN) and H.STOP.is_file() and not H.STOP.is_symlink() and
                 not any(Q.state(P.case_state(c,isolated)) for c in (V.BASE,*V.CASES) for isolated in (False,True)),
                 'Hive changed during drain or another workload remains; no start')
            self.gate(markers=False)
            self.stage='drained'
            Launch.capacity(True)
            # Both ports must be free: commissioning never takes over a LAN listener.
            E.launch_gate(LAN);E.launch_gate(P.BENCH_PORT)
            permission=P.contract(case) if port==LAN else P.commissioning_contract(case,int(time.monotonic())+1100,boot_id=self.boot)
            replace_grant(self.grant,permission)
            self.grant=permission
            need(P.authorize_activation()==permission,'New exact grant failed verification')
            self.gate(markers=False)
            need(not (S.inspect_owned_workload() or presence(H.RUN)) and H.STOP.is_file() and not H.STOP.is_symlink(),
                 'Stock Hive changed before start; no duplicate start')
            stock_screen({})
            self.stage='loading'
            self.expected_load=(case,port)
            S.run([H.MINER,'start'],timeout=75)
        print(f'{case}: waiting for actual owned Hive listener on port {port}',flush=True)
        deadline=time.monotonic()+620
        observed=None
        while time.monotonic()<deadline:
            # Stock miner-run can publish RUN/cur_miner after 'miner start' returns.
            self.gate(markers=False)
            snap=Q.resource_snapshot()
            self.resources.setdefault(case,[]).append(snap)
            need(len(snap['gpu_free_mib'])==len(snap['temp_c'])==4 and min(snap['gpu_free_mib'])>=768 and
                 max(snap['temp_c'])<80 and snap['ram_available_mib']>=12*1024,
                 'Qwen4 startup headroom gate refused; no GPU retry')
            need(not presence(H.STOP),'Hive stopped the new run; no retry')
            st=self.state(case,port)
            if st is not None:
                need(observed is None or E.same_process(observed,st['identity']),'Frontend replaced while loading')
                observed=st['identity']
                try:Launch.normalized_health(port,4,version=P.case_runtime(case)[0])
                except (OSError,urllib.error.URLError):pass
                else:
                    st,born=self.verify(case,port,observed)
                    self.active=(case,port,born)
                    self.expected_load=None
                    self.stage='loaded'
                    placement(st,case)
                    final=Q.resource_snapshot()
                    self.resources[case].append(final)
                    need(resource_ok(final),'Candidate did not meet the loaded four-slot headroom floor')
                    return
            time.sleep(1.5)
        raise E.SafetyError('Ordinary Hive candidate readiness deadline; no retry')

    def sample(self, mode):
        case,port,birth=self.active
        st,_=self.verify(case,port,birth);idle(port)
        preview=mode in ('trial','sweep')
        log_offset=0
        if preview and case==V.OVERLAP:
            f=Path(st['log']); engine_log=f.with_name(f.stem+'-engine.log')
            log_offset=engine_log.stat().st_size
        version=P.case_runtime(case)[0]
        out=self.owner_out/(case+'-'+mode+'.json')
        samples=self.resources.setdefault(case,[])
        deadline=time.monotonic()+150
        print(f'{case}: {mode} matched synthetic workload',flush=True)
        with Q.private_output(self.path/(case+'-'+mode+'.log')) as log:
            # A foreground timeout bounds our own synthetic client, not the miner.
            cmd=Q.owner(['/usr/bin/timeout','--foreground','--kill-after=4s','140s',P.PYTHON,'-B',CLIENT,
                         '--mode',mode,'--version',version,'--out',out])
            job=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            try:
                while job.poll() is None:
                    self.verify(case,port,birth)
                    samples.append(Q.resource_snapshot())
                    need(resource_ok(samples[-1]),'Four-slot headroom fell below the fixed test floor')
                    need(time.monotonic()<deadline,'Bounded synthetic benchmark ended without a result')
                    time.sleep(1.25)
            finally:
                if job.poll() is None:
                    ident=E.proc(job.pid)
                    if ident and ident['uid']==0 and ident['exe']=='/usr/sbin/runuser' and ident['ppid']==os.getpid():
                        E.signal_identity(ident,signal.SIGTERM)
                    job.wait(timeout=25)
            need(job.returncode==0,'Synthetic feature or speed check failed; no candidate promoted')
        self.verify(case,port,birth)
        row=P.checked_json(out,1000,private=True)
        need(row.get('complete') is True and row.get('mode')==mode and row.get('status',{}).get('engine')==version,
             'Incomplete or wrong synthetic evidence; no promotion')
        r=row['result']
        if preview and case==V.OVERLAP:
            with engine_log.open('rb') as f:
                f.seek(log_offset); fresh=f.read(2**20)
            rx=rb'strata batch: read ([0-9]+) tokens on a thread of its own in [0-9]+ ms \(concurrent, to [0-9]+ of [0-9]+\); the slots decoded ([0-9]+) rows meanwhile'
            r['observed_concurrent_native_rows']=sum(int(y) for x,y in re.findall(rx,fresh) if 8192<=int(x)<=30000)
        if case in V.DRAFTS:
            if preview:r['observed_verify_counters']=active_drafts(r.get('decode',r['four']))
            if mode in ('lan','sweep-lan'):
                need(r.get('occupied')==4,'No four-slot LAN draft burst')
                r['observed_verify_counters']=active_drafts([r['draft_burst']],repetitions=1)
        return r

    def setup(self, case, candidates, *, full=False):
        Q.require_miner_environment()
        self.gate()
        self.base=P.authorize_activation()
        need(self.fallback==case and self.base==P.contract(case),'Exact normal LAN fallback grant not proved; nothing stopped')
        self.grant=self.base
        active_root=P.case_state(case,False)
        extras=set(P.ALL_STATES)-{active_root}
        need(not any(Q.state(p) for p in extras),'Existing Qwen4 trial/state; do not adopt or copy it')
        for candidate in candidates:P.preflight(offline=True,full=full,case=candidate)
        st,birth=self.verify(case,LAN);placement(st,case);idle(LAN)
        self.active=(case,LAN,birth)
        subprocess.run(Q.owner(['/bin/mkdir','-m','700',self.owner_out]),check=True,timeout=10)

    def confirm_lan(self, mode, *, baseline=None):
        proof=self.sample(mode)
        need(proof.get('features') is True and proof.get('occupied')==4,'Normal LAN features or four slots did not pass')
        if baseline is not None:
            need(all(a>=b for a,b in zip(proof['holdout'],baseline['holdout'])) and
                 proof['cached_followup']['reused']>=.98*baseline['cached_followup']['reused'],
                 'Normal LAN model checks or native KV reuse regressed')
        self.lan_confirmed=True
        self.stage='complete'
        return proof

    def finish(self, case, mode='lan', *, baseline=None):
        self.winner=case
        if not self.active or self.active[:2]!=(case,LAN):self.start(case,LAN)
        return self.confirm_lan(mode,baseline=baseline)

    def run(self, *, overlap, mtp, reference=None):
        self.setup(V.BASE,(V.PLAIN,),full=True)
        original=Q.resource_snapshot()
        if reference is not None:
            self.rows[V.BASE]=measured_reference(reference)
            self.skip['baseline']='Reused exact same-fixture .73 measurement; no baseline restart'
            print('Using previous matched .73 sample as data only; fresh live authority gates applied.',flush=True)
        elif resource_ok(original):
            self.rows[V.BASE]=self.sample('baseline')
        else:
            # Do not benchmark a busy or memory-pressured old process, drop
            # caches, or lower the fixed floor. The operator has approved one
            # bounded comparison window: use an identical fresh .73 loopback
            # reference only when RAM is the difference, with exact owned drain.
            need(12*1024<=original['ram_available_mib']<24*1024 and
                 resource_ok({**original,'ram_available_mib':24*1024}),
                 'Baseline lacks safe hardware headroom; no benchmark or stop')
            print('Current .73 RAM below benchmark floor; measuring exact fresh loopback .73 instead.',flush=True)
            self.start(V.BASE,P.BENCH_PORT)
            self.rows[V.BASE]=self.sample('baseline-loopback')
        self.start(V.PLAIN,P.BENCH_PORT)
        self.rows[V.PLAIN]=self.sample('trial')
        if overlap:
            if self.rows[V.PLAIN]['join']['max_writer_gap_during_read_s']>.25:
                self.start(V.OVERLAP,P.BENCH_PORT)
                self.rows[V.OVERLAP]=self.sample('trial')
            else:self.skip[V.OVERLAP]='No material token pauses in the plain candidate join; no extra restart'
        if mtp:
            if len(self.resources.get(self.active[0],[]))>1 and resource_ok(Q.resource_snapshot(),for_mtp=True):
                self.start(V.MTP,P.BENCH_PORT)
                self.rows[V.MTP]=self.sample('trial')
            else:self.skip[V.MTP]='No measured four-card draft headroom; not started'
        return self.finish(compare(self.rows))

    def run_mtp(self):
        """One fresh loopback MTP arm, against exact plain .74 data only."""
        plain=measured_plain_reference()
        self.setup(V.PLAIN,(V.MTP,))
        stock_screen(S.inspect_owned_workload())
        need(resource_ok(Q.resource_snapshot(),for_mtp=True), 'Insufficient fresh draft headroom; nothing stopped')
        self.rows[V.PLAIN]=plain
        print('One matched MTP arm; plain .74 is the fallback, historical sample is data only.',flush=True)
        self.start(V.MTP,P.BENCH_PORT)
        trial=self.sample('trial')
        self.rows[V.MTP]=trial
        winner=V.MTP if mtp_wins(plain,trial) else V.PLAIN
        print(f'MTP comparison complete; selected {winner}',flush=True)
        return self.finish(winner)

    def hold_or_restore(self):
        # Roll back only on the same healthy boot with the unchanged stock
        # selector/metadata and a proved owned run or a fully idle drain.
        # Never start after an unproved/changed startup or turn off admission.
        if self.base is None or self.stage=='precheck' or self.lan_confirmed:
            return
        if self.expected_load is not None or self.stage not in ('drained','loaded'):
            print('Load or drain not proved; closing only our permission, no automatic start.',flush=True)
            return
        if self.active and self.active[:2]==(self.fallback,LAN):
            return
        self.start(self.fallback,LAN)
        print(f'Healthy owned rollback restored the exact {self.fallback} service configuration.',flush=True)

    def close(self):
        # Expire or close only a temporary loopback permit created by this run.
        # On fault/unknown ownership there is no attempt to start another miner.
        if (self.grant and self.grant!=self.base and
                (self.grant.get('phase')=='hive-commissioning' or not self.lan_confirmed)):
            with Q.selector_reservation():
                replace_grant(self.grant,self.base)
                self.grant=self.base


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    scope=ap.add_mutually_exclusive_group(required=True)
    scope.add_argument('--operator-approved-live-window',action='store_true')
    scope.add_argument('--operator-approved-mtp-window',action='store_true',help='one MTP trial against measured plain .74')
    scope.add_argument('--operator-approved-tuning-window',action='store_true',help='one bounded same-weights CUDA74 tuning sweep')
    ap.add_argument('--overlap',action='store_true',help='also test long-prompt fairness')
    ap.add_argument('--mtp',action='store_true',help='also test one pipelined MTP proposal if headroom passes')
    ap.add_argument('--measured-reference',type=Path,help='exact previous matched .73 measurement; data only')
    opt=ap.parse_args()
    if not opt.operator_approved_live_window and (opt.overlap or opt.mtp or opt.measured_reference):
        ap.error('The authorized .74 windows have their own fixed arm lists and reference fixtures')
    if os.geteuid()!=0 or P.REPO!=EXPECTED_CHECKOUT or PRIVATE.is_symlink() or not PRIVATE.is_dir() or PRIVATE.stat().st_uid or PRIVATE.stat().st_mode&0o077:
        ap.error('Installed checkout and fresh root/operator authorization required; inactive staging is not launchable')
    Q.require_miner_environment()
    os.umask(0o022)
    for s in (signal.SIGINT,signal.SIGTERM):signal.signal(s,Q.mark_stop)
    prefix='tune-sweep-' if opt.operator_approved_tuning_window else 'mtp-live-' if opt.operator_approved_mtp_window else 'live-'
    directory=PRIVATE/(prefix+secrets.token_hex(10));directory.mkdir(mode=0o700)
    job=Session(directory,fallback=V.BASE if opt.operator_approved_live_window else V.PLAIN)
    err=None;restoration=None;proof=None
    try:
        if opt.operator_approved_tuning_window:
            from localllm.qwen4.qwen4_night_sweep import run as sweep
            proof=sweep(job)
        elif opt.operator_approved_mtp_window:proof=job.run_mtp()
        else:proof=job.run(overlap=opt.overlap,mtp=opt.mtp,reference=opt.measured_reference)
    except BaseException as e:
        err=str(e) if isinstance(e,E.SafetyError) else type(e).__name__
        try:
            job.hold_or_restore()
            if (not opt.operator_approved_live_window and job.stage=='loaded' and job.active and
                    job.active[:2]==(V.PLAIN,LAN)):
                proof=job.confirm_lan('lan')
                job.stage='restored'
        except (OSError,E.SafetyError,subprocess.SubprocessError,ValueError,KeyError) as post:
            restoration=str(post) if isinstance(post,E.SafetyError) else type(post).__name__
        raise
    finally:
        try:job.close()
        finally:
            Q.save(directory/'closed.private.json',{'winner':job.winner,'normal_lan_verified':job.lan_confirmed,'stage':job.stage,
                   'error':err,'rollback_hold':restoration,'samples':job.rows,'resources':job.resources,'skipped':job.skip,
                   'lan_proof':proof,'no_hardware_retry':True,'max_live_input':49332})


if __name__=='__main__':main()
