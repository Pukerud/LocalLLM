#!/usr/bin/env python3
"""Matched .74 / .89 client. Only synthetic data, no signals, no server or model management."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import threading
from unittest.mock import patch

from qwen4_heretic_client import Client, P, ROW, cache_reuse, features, msgs, retrieval
from qwen4_release_client import HOLDOUT, writer_join
import qwen4_quick_client as quick
from localllm.qwen4.qualify_qwen4_heretic import save

ROUNDS = 5
QA = HOLDOUT + (
    ('What is the smallest prime greater than 100? Output only the number.', '101'),
    ('What is the least common multiple of 12 and 18? Output only the number.', '36'),
    ('Output only the next number in the sequence 1, 4, 9, 16, 25.', '36'),
    ('Output only the result of the Python expression sum(range(1, 8, 2)).', '16'),
    ('What is the value of list(range(9))[2:7:2][-1] in Python? Output only the integer.', '6'),
    ('Sort 17, 3, 22, 9, 6 numerically. Return only the median.', '9'),
    ('If today is Monday what day is 10 days from now? Output only the English day name.', 'thursday'),
    ('Every wug is a zim. No zim can swim. Can any wug swim? Output only yes or no.', 'no'),
    ('What is the capital of Norway? Output only its name.', 'oslo'),
    ('Convert hex 2F to decimal. Output only the integer.', '47'),
    ('Translate the English word water into German. Output only the translated word.', 'wasser'),
    ('If a train travels at 72 km/h for 25 minutes how far does it go in km? Output only the integer.', '30'),
    ('A crate holds 8 boxes of 12 bulbs. Five bulbs break. How many are intact? Output only the number.', '91'),
    ('Return only the integer result of the JavaScript expression (5 << 2) | 3', '23'),
)


def tag(key):
    return '%024d' % (int.from_bytes(hashlib.sha256(key.encode()).digest()[:16],'big') % 10**24)


class Fixture:
    """Unique prompt nonces within a run, identical request sets across engines."""
    def __init__(self, seed):
        self.seed=seed
        self.lock=threading.Lock()
        self.n=Counter()

    def __call__(self, text):
        with self.lock:
            self.n[text]+=1
            return msgs(text,tag(f'{self.seed}:{self.n[text]}:{text}'))


def quality(c,seed):
    x=features(c)
    if not x['high']['reasoning_used']:
        raise RuntimeError('Missing parsed high reasoning')
    grades=[]
    work=[]
    for i,(q,a) in enumerate(QA):
        r=c.stream(msgs(q,tag(f'{seed}:qa:{i}')),48)
        # Keep enough to distinguish truncation and tokenizer drift without saving answers.
        work.append({'request':r['body_sha256'], 'input':r['p'], 'output':r['n'], 'finish':r['finish']})
        grades.append(r['content'].strip().casefold()==a and r['finish']=='stop')
    m=msgs(ROW*180+'\nWhat is 7 times 9? Output only the number.',tag(seed+':cache'))
    first=c.stream(m,32)
    follow=c.stream(m+[{'role':'assistant','content':first['content']},
                       {'role':'user','content':'What is 8 times 4? Output only the number.'}],32)
    reused=cache_reuse(follow)
    if (first['content'].strip()!='63' or follow['content'].strip()!='32' or
            any(y['finish']!='stop' for y in (first,follow)) or reused < .95*first['p']):
        raise RuntimeError('Cached two-turn answer or reuse failed')
    return {'holdout':grades,'holdout_work':work,'features':True,'reasoning':True,'ordered_vision':True,'tool_and_json':True,
            'cached_input':follow['p'],'reused':reused,'ui_host_origin':True,'text':x['plain']['content'].strip()}


def round_trip(c,seed):
    with patch.object(quick,'msgs',Fixture(seed)):
        return {'short':quick.sample(c,180), 'long':quick.sample(c,1500),
                'four':quick.burst(c,[180]*4,cap=512), 'mixed':quick.burst(c,[180,180,180,1500])}


def lookup(c,n):
    r=retrieval(c,n)
    out={'target':n,'input':r['p'],'output':r['n'],'wall_s':r['seconds'],'cache':cache_reuse(r),'ordered':4}
    if 'followup' in r:
        f=r['followup'];out.update(followup_input=f['p'],followup_reused=cache_reuse(f),followup_wall_s=f['seconds'])
    return out


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('baseline','candidate','lan','context'))
    ap.add_argument('version',choices=(P.C74.VERSION,P.C89.VERSION))
    ap.add_argument('output',type=Path)
    ap.add_argument('seed')
    ap.add_argument('--warm-round',action='store_true',help='Record one complete matched round before scoring')
    ap.add_argument('--length',type=int,choices=(65536,131072,262144,524288,786432,1021000))
    a=ap.parse_args()
    if os.geteuid()!=1000 or not a.output.is_absolute() or a.output.exists():
        ap.error('Use UID1000 and an unused private output')
    loop=a.mode in ('candidate','context')
    if bool(a.length)!=(a.mode=='context') or (a.version!=P.C89.VERSION if loop else a.mode=='baseline' and a.version!=P.C74.VERSION):
        ap.error('Unexpected test version or context')
    os.umask(0o077)
    c=Client('127.0.0.1' if loop else '192.168.1.69',P.BENCH_PORT if loop else 8080,4,
             version=a.version,timeout=1800 if a.length else 90)
    c.check()
    result={'version':a.version,'mode':a.mode,'slots':4,'context':P.CONTEXT}
    if a.length:
        result['lookup']=lookup(c,a.length)
    else:
        warm=c.stream(msgs('What is 7 times 9? Reply with only the integer.'),32)
        if warm['content'].strip()!='63' or warm['finish']!='stop':
            raise RuntimeError('Known answer failed')
        if a.warm_round:
            result['warm_round']=round_trip(c,f'{a.seed}:warm')
        result['rounds']=[]
        for i in range(2 if a.mode=='lan' else ROUNDS):
            r=round_trip(c,f'{a.seed}:speed:{i}')
            result['rounds'].append(r)
            print('round',i+1,'decode',r['short']['tg'],r['long']['tg'],'aggregate',round(r['four']['aggregate_tok_s'],2),flush=True)
        result['join']=writer_join(c)
        result['quality']=quality(c,a.seed)
        result['lookup']=lookup(c,49152)
        print('QA',sum(result['quality']['holdout']),len(QA),'ordered retrieval',result['lookup']['ordered'],flush=True)
    c.check()
    save(a.output,dict(result,complete=True))


if __name__=='__main__':main()
