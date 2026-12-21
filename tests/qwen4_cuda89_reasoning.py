#!/usr/bin/env python3
"""Extra matched high-effort holdout, deliberately separate from timed work."""
import argparse
import hashlib
import os
import re
from pathlib import Path
from qwen4_cuda89_client import Client, P, msgs, save, tag

QUESTIONS=(
    ('What is 137 plus 286?', '423'),
    ('Compute 53 times 37 minus 136.', '1825'),
    ('What is the smallest positive integer that has remainder 2 on division by 5 and remainder 3 on division by 7?', '17'),
    ('A box contains four red and six green marbles. Two are drawn without replacement. What is the numerator of the reduced probability that the colors differ?', '8'),
    ('If all people in a room shake hands with each other once and there are 66 handshakes, how many people are present?', '12'),
    ('Python: what integer is sum(i*i for i in range(10) if i % 3 == 1)?', '66'),
    ('Python: x = [[1]] * 3; x[1].append(2). What is sum(map(len,x)) after the append?', '6'),
    ('A machine takes exactly 11 minutes to complete a job. Five machines run in parallel. How many minutes are needed to complete 31 indivisible jobs starting from idle?', '77'),
)


def evaluate(client, seed):
    scores=[]
    client.check()
    for i,(prompt,answer) in enumerate(QUESTIONS):
        req=msgs(prompt+' Return only the integer as your final answer.',tag(f'{seed}:high:{i}'))
        r=client.stream(req,1536,{'reasoning_effort':'high'})
        text=r['content'].strip()
        # Keep strict format separate. A single integer wrapped in LaTeX or
        # Markdown still gives the right numeric answer. Don't mine the trace.
        wrapped=re.fullmatch(r'(?:\$|\\\(|\\\[|\*\*|`)?\s*(?:\\boxed\{)?(-?\d+)\}?\s*(?:\$|\\\)|\\\]|\*\*|`)?[.]?',text)
        scores.append({'request':r['body_sha256'],'input':r['p'],'output':r['n'],'finish':r['finish'],
                       'final_sha256':hashlib.sha256(text.encode()).hexdigest(),
                       'numeric':bool(r['finish']=='stop' and wrapped and wrapped[1]==answer),
                       'parsed':r['reasoning_used'],'correct':r['finish']=='stop' and text==answer})
    client.check()
    return scores


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('baseline','candidate','lan'))
    ap.add_argument('output',type=Path)
    ap.add_argument('seed')
    a=ap.parse_args()
    if os.geteuid()!=1000 or not a.output.is_absolute() or a.output.exists():ap.error('Use UID1000 and an unused private output')
    os.umask(0o077)
    c=Client('127.0.0.1' if a.mode=='candidate' else '192.168.1.69',P.BENCH_PORT if a.mode=='candidate' else 8080,4,
             version=P.C74.VERSION if a.mode=='baseline' else P.C89.VERSION,timeout=115)
    scores=evaluate(c,a.seed)
    save(a.output,{'version':c.version,'scores':scores})
    print('High reasoning',sum(s['correct'] for s in scores),'of',len(scores))
