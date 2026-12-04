"""A bounded, same-weights Qwen4 sweep. Launched only by the explicit ReleaseCompare window."""
import statistics
import subprocess
import time

from localllm.qwen4 import qwen4_release_compare as R

V, P, Q = R.V, R.P, R.Q
WINDOW_S = 55*60
CANDIDATE_BUDGET_S = 14*60  # leave enough for one ordinary candidate and one LAN start


def decode_wall(row):
    return statistics.median(x['wall_s'] for x in row['decode'])


def regressions(base, arm):
    """Discrete quality/cache and bounded latency regressions; no weighted vanity score."""
    reasons=[]
    if not arm['features'] or any(a<b for a,b in zip(arm['holdout'],base['holdout'])):
        reasons.append('feature or holdout regression')
    if arm['cached_followup']['reused']<.98*base['cached_followup']['reused']:
        reasons.append('native KV reuse regression')
    if any(R.solo(arm,n)>1.08*R.solo(base,n) for n in (180,1500)):
        reasons.append('solo wall >8% worse')
    if R.score(arm)>1.05*R.score(base):
        reasons.append('short/mixed wall score >5% worse')
    if arm['mixed']['last_ttft_s']>1.15*base['mixed']['last_ttft_s']:
        reasons.append('mixed tail TTFT >15% worse')
    a,b=base['join'],arm['join']
    if b['max_writer_gap_during_read_s']>1.10*a['max_writer_gap_during_read_s']+.10:
        reasons.append('reader-induced writer pause regression')
    return reasons


def qualifying(base, case, arm):
    reasons=regressions(base,arm)
    clean_decode=(len(arm['decode'])==len(base['decode'])==2 and
                  max(b['wall_s'] for b in arm['decode'])<min(b['wall_s'] for b in base['decode']))
    if case in V.DRAFTS and len(arm.get('observed_verify_counters',()))!=8:
        reasons.append('native drafts not proved')
    if case==V.OVERLAP:
        a,b=base['join'],arm['join']
        fairness=(arm.get('observed_concurrent_native_rows',0)>0 and
                  b['max_writer_gap_during_read_s']<=.75*a['max_writer_gap_during_read_s'] and
                  b['reader_ttft_s']<=1.35*a['reader_ttft_s'] and all(b['emissions_during_prefill']))
        if not clean_decode and not (fairness and decode_wall(arm)<=1.03*decode_wall(base)):
            reasons.append('no proved throughput or streaming-fairness gain')
    elif not clean_decode:
        reasons.append('512-output bursts did not consistently beat reference')
    return reasons


def pick(rows):
    base=rows[V.PLAIN]
    accepted=[c for c,z in rows.items() if c!=V.PLAIN and not qualifying(base,c,z)]
    if not accepted:return V.PLAIN
    return min(accepted,key=lambda c:(decode_wall(rows[c]),R.score(rows[c])))


def run(job):
    # Use the same audited owner/commissioning/restore implementation as the old
    # comparisons. No new process ownership, stock start/stop or signal logic.
    job.setup(V.PLAIN,V.TUNING)
    R.stock_screen(R.S.inspect_owned_workload())
    R.need(R.resource_ok(Q.resource_snapshot()),'Live plain .74 is below the unchanged benchmark floor; nothing stopped')
    end=time.monotonic()+WINDOW_S
    job.rows[V.PLAIN]=job.sample('sweep-ref')
    R.idle(R.LAN)
    R.need(job.rows[V.PLAIN]['cached_followup']['reused']>0,'Reference reuse not proved; no candidate start')
    # First prove the low-host-RAM source and one native MTP variant. Test
    # groups/placement/admission and concurrency independently afterwards.
    for case in V.TUNING:
        if time.monotonic()+CANDIDATE_BUDGET_S>end:
            job.skip[case]='Reserved remaining time for LAN handoff';continue
        if case in V.MAPPED and case!=V.MMAP and V.MMAP not in job.rows:
            job.skip[case]='Mapped control did not complete';continue
        if case in V.DRAFTS and (not R.resource_ok(Q.resource_snapshot(),for_mtp=True) or
                                not R.resource_ok(job.resources[V.MMAP][-1],for_mtp=True)):
            job.skip[case]='No observed draft headroom under the existing gate';continue
        if case==V.MAPPED_MTP2 and (V.MAPPED_MTP not in job.rows or
                decode_wall(job.rows[V.MAPPED_MTP])>1.05*decode_wall(job.rows[V.MMAP])):
            job.skip[case]='One-proposal control did not finish competitively';continue
        job.start(case,P.BENCH_PORT)
        # A failed client is kept as failure evidence, never as speed. Continue
        # only if the SAME owned listener, hardware, resource and idle gates hold.
        try:job.rows[case]=job.sample('sweep')
        except R.E.SafetyError as exc:
            if str(exc) not in ('Synthetic feature or speed check failed; no candidate promoted',
                                'Native accepted proposals not proved in every four-agent stream; no promotion'):
                raise
            _,_,birth=job.active
            st,_=job.verify(case,P.BENCH_PORT,birth)
            R.idle(P.BENCH_PORT);R.placement(st,case)
            R.need(R.resource_ok(Q.resource_snapshot()),'Headroom changed after the invalid synthetic result')
            job.skip[case]=str(exc)
        if case in job.rows:
            arm=job.rows[case]
            print(f'{case}: 512-output four-stream median {decode_wall(arm):.3f} s; '+
                  ('; '.join(qualifying(job.rows[V.PLAIN],case,arm)) or 'qualified'),flush=True)
    chosen=pick(job.rows)
    print(f'Window chose {chosen}; proving real LAN text, vision, cache, 49K retrieval and four streams.',flush=True)
    proof=job.finish(chosen,'sweep-lan',baseline=job.rows[V.PLAIN])
    return proof
