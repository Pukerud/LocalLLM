"""Bounded trial measurements. Import only; no automatic launch, endpoint selection or CLI.

Caller must prove the exact Hive pair and loopback listener, keep an independent
resource/rental guard running and stop on failure. Only return numeric evidence.
"""
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from statistics import median
import sys
import threading
import time

from hy41_live_client import Hy41
from nano95_live_client import SPEED, need

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/hy41-strata'))
import handoff


class TrialAPI(Hy41):
    def __init__(self, chunk=32):
        need(type(chunk) is int and chunk in (32, 64, 128), 'Unknown trial quantum')
        self.chunk = chunk
        super().__init__(*handoff.ENDPOINT)

    def idle(self):
        handoff.check_api(self.obj('/health', timeout=4), self.obj('/v1/status', timeout=4),
                          self.obj('/slots', timeout=4), idle=True, chunk=self.chunk)

    def occupancy(self):
        state = self.obj('/health', timeout=4)
        view = state['gsq']
        need(state['loaded'] is True and state['model'] == self.model_id and view['slots'] == 2 and
             view['primed'] == 1 and view['experts'] == 20992 and view['chunk'] == self.chunk and
             all(type(view[k]) is int and 0 <= view[k] <= 2 for k in ('busy', 'waiting', 'admitting')),
             'Strata engine changed')
        return view['busy'], view['waiting'] + view['admitting']


def lookup_prompt(code):
    filler = ''.join(f'Archive row {i}: ordinary paper and blue ink.\n' for i in range(640))
    return (f'The pass number for this record is {code}.\n' + filler +
            'Copy the pass number for this record on six separate lines. No other text.')


def summarize(reply, expected, paired, *, sampled=False, code=None, high=False):
    t, usage = reply['timings'], reply['usage']
    native = t['gsq']
    lookup = code is not None
    if lookup:
        need(reply['content'].split() == [code] * 6, 'Wrong lookup result')
    reasoning = usage['completion_tokens_details']['reasoning_tokens']
    need(type(reasoning) is int and (0 < reasoning <= 128 if high else reasoning == 0) and
         (reply['reasoning'].strip() and sampled and not lookup if high else
          reply['content'].strip() and not reply['reasoning'].strip()), 'Wrong reasoning mode')
    need(reply['finish'] == native['finish'] == ('stop' if lookup else 'length') and
         t['prompt_n'] == usage['prompt_tokens'] == expected and
         t['cache_n'] == usage['prompt_tokens_details']['cached_tokens'] == 0 and
         all(type(native[k]) is int for k in ('slot', 'cold', 'ignore_eos', 'greedy921', 'emissions', 'overlap_steps')) and
         native['cold'] == 1 and native['ignore_eos'] == int(not (lookup or high)) and
         native['greedy921'] == int(not sampled) and
         t['predicted_n'] == usage['completion_tokens'] == native['emissions'] == (24 if lookup else 128) and
         native['slot'] in (0, 1), 'Mismatched generation, benchmark flags, cache or token counts')
    steps = native['emissions'] - 1
    ms = native['interval_ms']
    gap = native['gap_ms']
    ttft, wall = reply['ttft_s'], reply['wall_s']
    need(all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in (ttft, wall, ms, gap, t['prompt_ms']))
         and ttft < wall and gap <= ms <= wall * 1000 + 1 and
         0 <= native['overlap_steps'] <= steps and (paired is None or (native['overlap_steps'] > 0) == paired),
         'Missing native intervals or peer overlap')
    need(math.isclose(t['predicted_per_second'], steps * 1000 / ms, rel_tol=1e-5) and
         abs(t['predicted_ms'] - ms) <= .1, 'Inconsistent decode denominator')
    return {'input': expected, 'output': native['emissions'], 'slot': native['slot'], 'ttft_s': round(ttft, 4),
            'wall_s': round(wall, 4), 'decode_intervals': steps, 'max_gap_ms': gap,
            'prompt_ms': t['prompt_ms'], 'interval_ms': ms,
            'native_overlap_steps': native['overlap_steps'], 'decode_tok_s': round(steps * 1000 / ms, 3),
            'prefill_tok_s': round(expected * 1000 / t['prompt_ms'], 3)}


def gaps(stamps):
    # The client sees content deltas, not necessarily individual model tokens.
    need(len(stamps) >= 2 and all(math.isfinite(x) for x in stamps), 'No valid visible streaming intervals')
    ms = sorted((b - a) * 1000 for a, b in zip(stamps, stamps[1:]))
    need(0 <= ms[0] and math.isfinite(ms[-1]), 'Invalid stream clock')
    return dict(content_events=len(stamps), sse_p95_ms=round(ms[math.ceil(.95 * len(ms)) - 1], 3),
                sse_max_ms=round(ms[-1], 3), sse_over_100ms=sum(v > 100 for v in ms))


# Fixed timing challenges, paired by index across arms. Quality uses random codes.
CODES = ('70000123', '70000456', '70000789')


def ask_high(api, index, paired):
    """Cold publisher High. EOS stays enabled; a length run is not a completed answer."""
    stamps = []
    start = time.monotonic()
    reply = api.chat(SPEED[index], stream=True, cap=128, deadline=30, on_delta=stamps.append,
                     chat_template_kwargs={'reasoning_effort': 'high'}, temperature=.9, top_p=1., top_k=-1)
    end = time.monotonic()
    row = summarize(reply, (42, 44, 42)[index], paired, sampled=True, high=True)
    row.update(gaps(stamps))
    row['model_events'] = row.pop('content_events')
    row['reasoning_tokens'] = reply['usage']['completion_tokens_details']['reasoning_tokens']
    row['prompt_index'] = index
    return start, stamps, end, row


def group(rows, peak, waiting):
    """Same clocks on the reference and trial. Keep request order, not race order."""
    streams = len(rows)
    need(peak == streams and waiting == 0 and len({r[3]['slot'] for r in rows}) == streams,
         'Wrong occupancy, pending admission or slot count')
    overlap = min(r[1][-1] for r in rows) - max(r[1][0] for r in rows)
    if streams == 2 and 'from_join' not in rows[0][3]:
        need(overlap > 0, 'No client overlap')
    origin = min(r[0] for r in rows)
    wall = max(r[2] for r in rows) - origin
    for start, stamps, end, row in rows:
        row.update(start_s=start-origin, first_s=stamps[0]-origin, last_s=stamps[-1]-origin, end_s=end-origin)
    return {'peak': peak, 'max_pending': waiting, 'rows': [r[3] for r in rows], 'elapsed_s': wall,
            'combined_wall_tok_s': round(sum(r[3]['output'] for r in rows) / wall, 3),
            'client_overlap_s': round(max(0., overlap), 4) if streams == 2 else None}


def sample(streams, guard, *, chunk=32, sampled=False, lookup=None, high_index=None):
    """One sample. guard(idle) must re-prove ownership and return current resources."""
    need(type(streams) is int and streams in (1, 2) and callable(guard) and type(sampled) is bool and
         (lookup is None or (not sampled and lookup in CODES)), 'Expected reviewed trial guard and workload')
    api = TrialAPI(chunk)
    barrier = threading.Barrier(streams, timeout=6)
    joining = streams == 2 and lookup is not None
    prompt = lookup_prompt(lookup) if lookup else None
    visible = threading.Event()

    def check(idle):
        snapshot = guard(idle)
        handoff.bounds(snapshot['ram_mib'], snapshot['vram_free_mib'], snapshot['temp_c'], snapshot['disk_bytes'])

    def ask(i):
        if high_index is not None:
            need(sampled and not lookup and high_index in range(3), 'Unexpected High workload')
            barrier.wait()
            return ask_high(api, (high_index + i) % 3, streams == 2)
        code = lookup if i == streams - 1 else None
        stamps = []
        def event(stamp):
            stamps.append(stamp)
            if joining and i == 0 and len(stamps) == 8:
                visible.set()
        # top_k=-1 omits top_k on the HY4 wire (native k=0, unrestricted);
        # the generic HTTP top_k=0 would instead select only 64 candidates.
        options = dict(temperature=.9, top_p=1., top_k=-1, min_p=0) if sampled else {}
        barrier.wait()
        if joining and i == 1:
            need(visible.wait(10), 'No ongoing short stream for joining prefill')
        start = time.monotonic()
        reply = api.fast(prompt if code else SPEED[i], stream=True, cap=128, deadline=110,
                         ignore_eos=code is None, on_content=event, **options)
        end = time.monotonic()
        row = summarize(reply, 7092 if code else (45, 47)[i], None if joining else streams == 2,
                        sampled=sampled, code=code)
        row.update(gaps(stamps))
        return start, stamps, end, row

    check(True)
    api.idle()
    check(True)
    peak = waiting = 0
    with ThreadPoolExecutor(streams) as pool:
        jobs = [pool.submit(ask, i) for i in range(streams)]
        while not all(j.done() for j in jobs):
            for job in jobs:
                if job.done():
                    job.result()
            check(False)
            n, queued = api.occupancy()
            need(n <= streams and not queued, 'Unexpected request or pending admission')
            peak, waiting = max(n, peak), max(queued, waiting)
            time.sleep(.15)
        rows = [job.result() for job in jobs]
    check(True)
    api.idle()
    check(True)
    if joining:
        # Request overlap is mandatory. A long read need not decode before the
        # short stream ends; measure its effect, never call that dual decode.
        short, at = rows[0][1], rows[1][0]
        need(short[7] <= at < short[-1], 'Second request missed the active stream')
        before = sum(t <= at for t in short)
        # Include the gap that straddles the arrival; do not include time before
        # the last visible event prior to the request.
        rows[0][3].update(events_before_join=before, from_join=gaps(short[before-1:]))
    return group(rows, peak, waiting)


def series(mode, guard, *, chunk=32):
    """Exactly three complete observations. No replays, dropped outliers or partial scores."""
    need(mode in handoff.BENCH_MODES, 'Unknown timing mode')
    streams = 2 if mode in ('pair', 'sampled_pair', 'high_pair', 'joining') else 1
    high = mode in handoff.HIGH_MODES
    sampled = high or mode.startswith('sampled_')
    has_lookup = mode in ('prefill', 'joining')
    runs = [sample(streams, guard, chunk=chunk, sampled=sampled, lookup=code if has_lookup else None,
                   high_index=i if high else None) for i, code in enumerate(CODES)]
    return statistics(mode, runs, streams, sampled, chunk)


def statistics(mode, runs, streams, sampled, chunk):
    # Group by request position, not whichever physical slot won the race.
    summaries = []
    for i in range(streams):
        rows = [run['rows'][i] for run in runs]
        stats = {k: median(r[k] for r in rows) for k in ('wall_s', 'ttft_s', 'decode_tok_s', 'prefill_tok_s',
                                                       'sse_p95_ms', 'sse_over_100ms')}
        stats.update(worst_gap_ms=max(r['max_gap_ms'] for r in rows), worst_sse_ms=max(r['sse_max_ms'] for r in rows))
        if mode == 'joining' and i == 0:
            stats.update(worst_join_sse_ms=max(r['from_join']['sse_max_ms'] for r in rows),
                         median_join_over_100ms=median(r['from_join']['sse_over_100ms'] for r in rows))
        summaries.append(stats)
    return dict(runs=runs, per_request=summaries, sampled=sampled, seed=921, chunk=chunk,
                median_combined_wall_tok_s=median(run['combined_wall_tok_s'] for run in runs))
