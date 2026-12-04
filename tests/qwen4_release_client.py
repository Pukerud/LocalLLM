#!/usr/bin/env python3
"""Only synthetic Strata 0.1.73/0.1.74 HTTP fixtures. No lifecycle operations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import statistics
import threading
import time

from qwen4_heretic_client import Client, P, ROW, cache_reuse, features, msgs, retrieval
from qwen4_quick_client import benchmark, burst
from localllm.qwen4.qualify_qwen4_heretic import save

JOIN_LINES = 1500
WRITER_CAP = 384
READER_CAP = 32
MAX_LIVE_INPUT = 49332  # brief 49,152-token retrieval, no long-window sweep
DECODE_CAP = 512
HOLDOUT = (
    ('Output only the integer: 137 plus 286.', '423'),
    ('Output only the integer: 19 times 23.', '437'),
    ('Output only the middle word from: ash cedar elm.', 'cedar'),
    ('Berechne 20 minus 7. Antworte nur mit der Zahl.', '13'),
    ('Output only the integer returned by len([2, 4, 8, 16]) in Python.', '4'),
    ('If A is before B and B is before C, output only the letter that comes last.', 'c'),
)


def writer_join(c):
    # First prove that three writers are actually streaming. Then start the cold
    # reader; unlike a simultaneous short burst this measures decode stalls.
    entered = [threading.Event() for _ in range(3)]
    finished = [threading.Event() for _ in range(3)]
    emits = [[], [], []]
    barrier = threading.Barrier(3)

    def writer(i):
        def emit(t):
            emits[i].append(t)
            entered[i].set()
        barrier.wait(timeout=5)
        try:
            return c.stream(msgs(ROW*180+'\nWrite at least 100 numbered bookshelf organization tips, with detail. Start with 1.'),
                            WRITER_CAP,on_emit=emit)
        finally:
            finished[i].set()

    with ThreadPoolExecutor(max_workers=3) as pool:
        work=[pool.submit(writer,i) for i in range(3)]
        deadline=time.monotonic()+12
        if not all(e.wait(max(0,deadline-time.monotonic())) for e in entered) or any(e.is_set() for e in finished):
            raise RuntimeError('Did not prove three actively streaming writers before the join')
        t0=time.monotonic()
        reader=c.stream(msgs(ROW*JOIN_LINES+'\nWhat is 7 times 9? Output only the number.'),READER_CAP)
        rows=[f.result(timeout=60) for f in work]
    if (reader['content'].strip()!='63' or reader['finish']!='stop' or cache_reuse(reader)!=0 or
            not 28000<=reader['p']<=29000 or
            any(r['n']!=WRITER_CAP or r['finish']!='length' or cache_reuse(r)!=0 or not 3400<=r['p']<=3600 for r in rows)):
        raise RuntimeError('Cold matched writer/reader fixture differs in output, size or cache')
    # SSE emission gaps, not individual token timestamps: a packet can carry multiple tokens.
    end=t0+reader['ttft']
    during=[sum(t0<=t<=end for t in seq) for seq in emits]
    gaps=[max([0.,*(min(b,end)-max(a,t0) for a,b in zip(seq,seq[1:]) if a<=end and b>=t0)]) for seq in emits]
    return {'reader_ttft_s': reader['ttft'], 'reader_input': reader['p'], 'writers_input': [x['p'] for x in rows],
            'writers_output': [x['n'] for x in rows], 'emissions_during_prefill':during,
            'max_writer_gap_during_read_s':max(gaps), 'median_writer_gap_during_read_s':statistics.median(gaps),
            'longest_writer_gap_s':max(r['max_emit_gap_s'] for r in rows)}


def feature_check(c):
    features(c)
    r=retrieval(c,49152)
    if r['p']>MAX_LIVE_INPUT:
        raise RuntimeError('Short retrieval exceeded the fixed bound')
    return {'features':True,'short_retrieval':{'input':r['p'],'output':r['n'],'ordered_codes':4,'wall_s':r['seconds']}}


def short_suite(c):
    r=benchmark(c)
    for row in r['solo']+[s for b in r['four']+r['pairs']+[r['mixed']] for s in b['rows']]:
        if row['p']!={180:3508,1500:28588}[row['lines']]:
            raise RuntimeError('Tokenized comparison input differs from the matched fixture')
    return {**r,'join':writer_join(c)}


def continuity(c):
    quality=[int(c.stream(msgs(q),32)['content'].strip().lower()==a) for q,a in HOLDOUT]
    m=msgs(ROW*180+'\nWhat is 7 times 9? Output only the number.')
    first=c.stream(m,32)
    follow=c.stream(m+[{'role':'assistant','content':first['content']},
                        {'role':'user','content':'What is 8 times 4? Output only the number.'}],32)
    if first['content'].strip()!='63' or follow['content'].strip()!='32' or any(x['finish']!='stop' for x in (first,follow)):
        raise RuntimeError('Multi-turn continuity check failed')
    return {'holdout':quality,'cached_followup':{'input':follow['p'],'reused':cache_reuse(follow),'ttft_s':follow['ttft']}}


def rapid_decode(c, repetitions):
    rows=[burst(c,[180]*4,cap=DECODE_CAP) for _ in range(repetitions)]
    if not all(3500<=s['p']<=3600 and s['n']==DECODE_CAP for b in rows for s in b['rows']):
        raise RuntimeError('Unmatched 512-output decode fixture')
    return rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--version',choices=(P.VERSION,P.C74.VERSION),required=True)
    ap.add_argument('--mode',choices=('baseline','baseline-loopback','trial','lan','sweep-ref','sweep','sweep-lan'),required=True)
    ap.add_argument('--out',type=Path,required=True)
    opts=ap.parse_args()
    if os.geteuid()!=1000 or not opts.out.is_absolute():ap.error('UID1000 and a private absolute output required')
    if (opts.mode=='trial' or opts.mode.startswith('sweep')) and opts.version!=P.C74.VERSION:ap.error('Expected .74 candidate/reference version')
    if opts.mode.startswith('baseline') and opts.version!=P.VERSION:ap.error('Baseline version differs')
    os.umask(0o077)
    lan=opts.mode in ('lan','sweep-ref','sweep-lan')
    c=Client('192.168.1.69' if lan else '127.0.0.1',P.BENCH_PORT if opts.mode in ('trial','baseline-loopback','sweep') else 8080,4,
             version=opts.version,timeout=65)
    st=c.check()
    if opts.mode in ('lan','sweep-lan'):
        result=feature_check(c)
        active=burst(c,[180]*4) if opts.mode=='lan' else rapid_decode(c,1)[0]
        result.update(occupied=active['peak_occupied'],draft_burst=active)
        if opts.mode=='sweep-lan':result.update(continuity(c),decode=[active])
    else:
        check=c.stream(msgs('What is 7 times 9? Reply with only the integer.'),32)
        if (check['content'].strip(),check['finish'])!=('63','stop'):
            raise RuntimeError('Warmup correctness failed')
        result=short_suite(c)
        if opts.mode in ('trial','sweep','sweep-ref'):result.update(feature_check(c))
        if opts.mode.startswith('sweep'):result.update(continuity(c),decode=rapid_decode(c,2))
    save(opts.out,{'complete':True,'status':st,'mode':opts.mode,'result':result})


if __name__=='__main__':main()
