"""Matched four-slot .74 vs .89 or explicitly selected .99. No lifecycle privileges."""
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


def reasoning(reference, candidate, *, version='0.1.89'):
    """Keep answer format and numeric accuracy separate; never grade a private reasoning trace."""
    a, b = reference['scores'], candidate['scores']
    require(version in ('0.1.89','0.1.99') and reference['version']=='0.1.74' and
            candidate['version']==version and len(a)==len(b)==8,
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


def compare(base, arm, *, lan=False, version='0.1.89'):
    """Equal log weights, paired rounds. A small win must repeat, never buy a lost answer."""
    ah=evidence(base,'baseline','0.1.74')
    require(version in ('0.1.89','0.1.99'), 'unexpected candidate version')
    bh=evidence(arm,'lan' if lan else 'candidate',version)
    require(('warm_round' in base)==('warm_round' in arm) and ah[:len(bh)]==bh,'requests do not match')
    # Archived pairs have only the grades. Never mix them with a new capture.
    if any('holdout_work' in row['quality'] for row in (base, arm)):
        a, b = (row['quality'].get('holdout_work', []) for row in (base, arm))
        require(len(a)==len(b)==20 and len({x['request'] for x in a})==20 and
                all(x['request']==y['request'] and x['input']==y['input']>0 for x,y in zip(a,b)),
                'changed short question or token count')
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


def decision(base, arm, base_high, arm_high, *, lan=False, version='0.1.89'):
    result=compare(base,arm,lan=lan,version=version)
    result.update(reasoning(base_high,arm_high,version=version))
    if result['lost_high'] or result['lost_numeric']:
        result['eligible']=False
        result['reasons'].append('lost high effort answer')
    return result


def tuning_decision(base, arm, *, lan=False, version='0.1.89'):
    """The paired test plus independent controls for tuning several candidates."""
    result = decision(base, arm, base['high'], arm['high'], lan=lan, version=version)
    for row in (base, arm):
        require('warm_round' in row and len(row['copies']) == 3, 'missing tuning controls')
        require(len({c['body_sha256'] for c in row['copies']}) == 3, 'duplicate copy probe')
        for c in row['copies']:
            require(c['cache'] == 0 and type(c['correct']) is bool and c['n'] > 0, 'invalid copy probe')
        for r in row['rounds']:
            for k in ('short', 'long'):
                require(math.isfinite(r[k]['tg']) and r[k]['tg'] > 0, 'invalid native decode')
        join = row['join']
        require(len(join['emissions_during_prefill']) == 3 and join['writers_output'] == [384]*3 and
                all(math.isfinite(join[k]) and join[k] > 0 for k in ('reader_ttft_s','max_writer_gap_during_read_s')),
                'missing writer measurements')
    require(base['lookup']['input'] == arm['lookup']['input'] and
            all(base['join'][k] == arm['join'][k] for k in ('writers_input', 'reader_input')),
            'different retrieval or writer inputs')
    lost = []
    for i, (a, b) in enumerate(zip(base['copies'], arm['copies']), 1):
        require((a['body_sha256'], a['p']) == (b['body_sha256'], b['p']), 'unmatched copy probe')
        if a['correct'] and not b['correct']:
            lost.append(i)
    if lost:
        result['reasons'].append('copy answer lost')
    n = len(arm['rounds'])
    def total(r):
        return sum(seconds(row, k) for row in r['rounds'][:n] for k in WORK)
    def rate(r, k):
        return median(row[k]['tg'] for row in r['rounds'][:n])
    change = {k:100*(rate(arm,k)/rate(base,k)-1) for k in ('short','long')}
    if total(arm) >= total(base):
        result['reasons'].append('no total wall-time win')
    if min(*change.values(), result['by_workload_pct']['four']) < -2.0:
        result['reasons'].append('decode or four-client regression over 2%')
    if lan and not all(x>1 for x in result['paired_speed_ratios']):
        result['reasons'].append('LAN gain did not repeat twice')
    result.update(lost_copies=lost, decode_pct=change, total_wall_change_pct=100*(total(arm)/total(base)-1),
                  eligible=not result['reasons'])
    return result
