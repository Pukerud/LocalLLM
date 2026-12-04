#!/usr/bin/env python3
"""Fixed-size, synthetic queue/throughput fixtures for the short Qwen4 sweep."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import threading
import time

from qwen4_heretic_client import P, Client, ROW, cache_reuse, features, msgs, retrieval
from localllm.qwen4.qualify_qwen4_heretic import save

CAP=192
SOLO_LINES=(180,1500)
RETRIEVAL_TARGET=49152


def sample(c,lines,cap=CAP):
    instruction=('\nWrite an enumerated list of 80 practical tips for organizing a personal bookshelf. Start with number 1.' if cap==CAP else
                 '\nWrite an enumerated list of 160 detailed tips for organizing a bookshelf. Write three full sentences per tip. Start with number 1.')
    r=c.stream(msgs(ROW*lines+instruction),cap)
    if (r['n']!=cap or r['finish']!='length' or cache_reuse(r)!=0 or r['p']>30000):
        raise RuntimeError('Unmatched speed sample: wrong token count, finish, or cache reuse')
    timing=r['timings']
    for field in ('prompt_per_second','predicted_per_second'):
        if type(timing.get(field)) not in (float,int) or not 0<timing[field]<float('inf'):
            raise RuntimeError('Missing positive native token rate')
    return dict(lines=lines, p=r['p'], n=r['n'], cache=0, pp=timing['prompt_per_second'],
                tg=timing['predicted_per_second'], ttft=r['ttft'], seconds=r['seconds'], max_emit_gap_s=r['max_emit_gap_s'],
                body_sha256=r['body_sha256'],
                draft_n=timing.get('draft_n'), draft_accepted=timing.get('draft_n_accepted'))


def occupancy(live,slots):
    if slots==1:
        return int(live.get('state') not in (None,'idle') or live.get('phase') in ('reading','decoding'))
    states=live.get('slots',[])
    busy={s['slot'] for s in states if type(s.get('slot')) is int and 0<=s['slot']<slots and
          s.get('state') in ('reading','decoding')}
    active=live.get('running')
    return min(len(busy),active) if type(active) is int and 0<=active<=slots else 0


def burst(c,lines,*,cap=CAP):
    start=threading.Barrier(len(lines));stop=threading.Event();peaks=[];observed_queue=[]
    def watch():
        while not stop.wait(.075):
            try:
                live=c.api('/metrics')['live'];peaks.append(occupancy(live,c.slots))
                if type(live.get('queued')) is int:observed_queue.append(live['queued'])
            except (OSError,RuntimeError,ValueError,KeyError,TypeError):return
    def agent(n):
        start.wait(timeout=8)
        return sample(c,n,cap)
    watcher=threading.Thread(target=watch,daemon=True);watcher.start()
    t=time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=len(lines)) as pool:
            rows=list(pool.map(agent,lines))
    finally:
        wall=time.monotonic()-t;stop.set();watcher.join(timeout=.5)
    peak=max(peaks,default=0)
    if peak!=min(c.slots,len(lines)):
        raise RuntimeError(f'Native slot overlap not observed ({peak} of {min(c.slots,len(lines))})')
    return {'rows':rows,'wall_s':wall,'aggregate_tok_s':sum(r['n'] for r in rows)/wall,
            'last_ttft_s':max(r['ttft'] for r in rows),'first_ttft_s':min(r['ttft'] for r in rows),
            'peak_occupied':peak,'peak_queued':max(observed_queue,default=0)}


def benchmark(c):
    return {'solo':[sample(c,n) for n in SOLO_LINES for _ in range(2)],
            'pairs':[burst(c,[180,180])],
            'four':[burst(c,[180]*4) for _ in range(2)],
            'mixed':burst(c,[180,180,180,1500])}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case',choices=('recover-2gpu',*P.QUICK_LAYOUTS),required=True)
    ap.add_argument('--mode',choices=('bench','features','lan'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if os.getuid()!=1000 or not a.out.is_absolute():ap.error('Exact UID and absolute output path required')
    os.umask(0o077)
    port=8080 if a.mode=='lan' or a.case=='recover-2gpu' else P.BENCH_PORT
    c=Client('192.168.1.69' if a.mode=='lan' else '127.0.0.1',port,P.CASES[a.case][0]);st=c.check()
    if a.mode=='bench':
        warm=c.stream(msgs('What is 7 times 9? Reply with only the integer.'),32)
        if warm['content'].strip()!='63' or warm['finish']!='stop':raise RuntimeError('Warmup correctness failed')
        result=benchmark(c)
    else:
        result={'features':features(c)}
        if a.mode=='lan' and c.slots>1:
            result['occupied']=burst(c,[180]*c.slots)['peak_occupied']
            r=retrieval(c,RETRIEVAL_TARGET)
            result['retrieval']={'input':r['p'],'output':r['n'],'wall_s':r['seconds'],'prefix_reused':0,'ordered_codes':4}
    save(a.out,{'complete':True,'case':a.case,'mode':a.mode,'status':st,'result':result})


if __name__=='__main__':main()
