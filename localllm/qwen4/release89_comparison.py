"""Decision rules for fixed four-slot 0.1.74 vs 0.1.89, with no lifecycle privileges."""
import math
from statistics import median

WORK = ('short','long','four','mixed')


def seconds(row, key):
    return row[key]['seconds' if key in ('short','long') else 'wall_s']


def require(flag, reason):
    if not flag:
        raise ValueError(reason)


def evidence(row, mode, version):
    require(row['mode']==mode and row['version']==version and row['complete'] is True and
            row['slots']==4 and row['context']==1048576,'incorrect release or capacity')
    q=row['quality']
    require(all(q[k] is True for k in ('features','reasoning','ordered_vision','tool_and_json','ui_host_origin')) and
            q['text']=='63' and len(q['holdout'])==20 and all(type(x) is bool for x in q['holdout']) and
            3300<=q['reused']<=q['cached_input'],'missing feature checks')
    a=row['lookup']
    require(a['ordered']==4 and a['cache']==0 and abs(a['input']-49152)<=180,'invalid retrieval')
    require(len(row['rounds'])==(2 if mode=='lan' else 5),'missing repeat')
    hashes=[]
    all_rounds=([row['warm_round']] if 'warm_round' in row else [])+row['rounds']
    for r in all_rounds:
        for key in WORK:
            run=r[key]; wall=seconds(r,key)
            require(math.isfinite(wall) and wall>0,'bad wall clock')
            rows=[run] if key in ('short','long') else run['rows']
            if key in ('four','mixed'):
                require(run['peak_occupied']==4 and run['peak_queued']==0 and len(rows)==4,'without four native slots')
            require(sorted(x['lines'] for x in rows)=={'short':[180],'long':[1500],'four':[180]*4,'mixed':[180]*3+[1500]}[key], 'wrong work')
            for s in rows:
                require(s['cache']==0 and s['n']==(512 if key=='four' else 192) and
                        (s['p']=={180:3508,1500:28588}[s['lines']] if key!='four' else 3500<=s['p']<=3600),
                        'prefill, output or cache differs')
            hashes.append(sorted((s['body_sha256'],s['p'],s['n']) for s in rows))
    require(len({h for batch in hashes for h,_,_ in batch})==10*len(all_rounds),'duplicate timed prompt')
    return hashes


def reasoning(reference, candidate):
    """Keep answer format and numeric accuracy separate; never grade a private reasoning trace."""
    a, b = reference['scores'], candidate['scores']
    require(reference['version']=='0.1.74' and candidate['version']=='0.1.89' and len(a)==len(b)==8,
            'wrong high effort holdout')
    require(len({q['request'] for q in a})==8, 'duplicate high effort question')
    for left, right in zip(a, b):
        require(left['request']==right['request'] and left['input']==right['input'], 'changed high effort question')
        for r in (left,right):
            require(r['parsed'] is True and all(type(r[k]) is bool for k in ('correct','numeric')),
                    'incomplete high effort result')
    lost=lambda key:[i+1 for i,(x,y) in enumerate(zip(a,b)) if x[key] and not y[key]]
    return {'lost_high':lost('correct'), 'lost_numeric':lost('numeric'),
            'same_final':sum(x['final_sha256']==y['final_sha256'] for x,y in zip(a,b))}


def compare(base, arm, *, lan=False):
    """Equal log weights, paired rounds. A small win must repeat, never buy a lost answer."""
    ah=evidence(base,'baseline','0.1.74')
    bh=evidence(arm,'lan' if lan else 'candidate','0.1.89')
    require(('warm_round' in base)==('warm_round' in arm) and ah[:len(bh)]==bh,'requests do not match')
    ratios={k:[seconds(a,k)/seconds(b,k) for a,b in zip(base['rounds'],arm['rounds'])] for k in WORK}
    paired=[math.prod(xs)**.25 for xs in zip(*ratios.values())]
    effect=median(paired)
    reasons=[]
    lost=[i+1 for i,(x,y) in enumerate(zip(base['quality']['holdout'],arm['quality']['holdout'])) if x and not y]
    if lost:reasons.append('previously correct answers lost')
    if arm['quality']['reused']<.98*base['quality']['reused']:reasons.append('cache reuse regressed')
    a,b=base['join'],arm['join']
    if (len(b['emissions_during_prefill'])!=3 or min(b['emissions_during_prefill'])<=0 or
            b['max_writer_gap_during_read_s']>1.10*a['max_writer_gap_during_read_s']+.10 or
            b['reader_ttft_s']>1.15*a['reader_ttft_s']):
        reasons.append('long reader or streaming regression')
    if min(map(median,ratios.values()))<1/1.05:reasons.append('workload more than 5% slower')
    if effect<=(1.0 if lan else 1.01) or (not lan and sum(r>1 for r in paired)<4):
        reasons.append('speedup not reproduced')
    return {'eligible':not reasons,'reasons':reasons,'lost_questions':lost,'paired_speed_ratios':paired,
            'median_speedup_pct':100*(effect-1),'by_workload_pct':{k:100*(median(v)-1) for k,v in ratios.items()}}


def decision(base, arm, base_high, arm_high, *, lan=False):
    result=compare(base,arm,lan=lan)
    result.update(reasoning(base_high,arm_high))
    if result['lost_high'] or result['lost_numeric']:
        result['eligible']=False
        result['reasons'].append('lost high effort answer')
    return result
