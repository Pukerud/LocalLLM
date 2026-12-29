"""One bounded trial sample. Import only; no automatic launch, endpoint selection or CLI.

Caller must prove the exact Hive pair and loopback listener, keep an independent
resource/rental guard running and stop on failure. Only return numeric evidence.
"""
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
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


def summarize(reply, expected, paired):
    t, usage = reply['timings'], reply['usage']
    native = t['gsq']
    need(reply['finish'] == native['finish'] == 'length' and reply['content'].strip() and
         not reply['reasoning'].strip() and usage['completion_tokens_details']['reasoning_tokens'] == 0 and
         t['prompt_n'] == usage['prompt_tokens'] == expected and
         t['cache_n'] == usage['prompt_tokens_details']['cached_tokens'] == 0 and
         native['cold'] == native['ignore_eos'] == native['greedy921'] == 1 and
         t['predicted_n'] == usage['completion_tokens'] == native['emissions'] == 128 and
         native['slot'] in (0, 1), 'Mismatched generation, benchmark flags, cache or token counts')
    steps = native['emissions'] - 1
    ms = native['interval_ms']
    gap = native['gap_ms']
    ttft, wall = reply['ttft_s'], reply['wall_s']
    need(all(type(x) in (float, int) and math.isfinite(x) and x > 0 for x in (ttft, wall, ms, gap, t['prompt_ms']))
         and ttft < wall and gap <= ms <= wall * 1000 + 1 and
         0 <= native['overlap_steps'] <= steps and (native['overlap_steps'] > 0) == paired,
         'Missing native intervals or peer overlap')
    need(math.isclose(t['predicted_per_second'], steps * 1000 / ms, rel_tol=1e-5) and
         abs(t['predicted_ms'] - ms) <= .1, 'Inconsistent decode denominator')
    return {'input': expected, 'output': 128, 'slot': native['slot'], 'ttft_s': round(ttft, 4),
            'wall_s': round(wall, 4), 'decode_intervals': steps, 'max_gap_ms': gap,
            'native_overlap_steps': native['overlap_steps'], 'decode_tok_s': round(steps * 1000 / ms, 3),
            'prefill_tok_s': round(expected * 1000 / t['prompt_ms'], 3)}


def sample(streams, guard, *, chunk=32):
    """One sample, not a speed sweep. guard(idle) must re-prove ownership and return current resources."""
    need(type(streams) is int and streams in (1, 2) and callable(guard), 'Expected reviewed trial guard')
    api = TrialAPI(chunk)
    barrier = threading.Barrier(streams, timeout=6)

    def check(idle):
        snapshot = guard(idle)
        handoff.bounds(snapshot['ram_mib'], snapshot['vram_free_mib'], snapshot['temp_c'], snapshot['disk_bytes'])

    def ask(i):
        barrier.wait()
        start = time.monotonic()
        reply = api.fast(SPEED[i], stream=True, cap=128, deadline=110, ignore_eos=True)
        end = time.monotonic()
        return start, start + reply['ttft_s'], end, summarize(reply, (45, 47)[i], streams == 2)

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
            peak, waiting = max(n, peak), max(queued, waiting)
            time.sleep(.15)
        rows = [job.result() for job in jobs]
    check(True)
    api.idle()
    check(True)
    need(peak == streams and waiting == 0 and len({r[3]['slot'] for r in rows}) == streams,
         'Wrong occupancy, pending admission or slot count')
    overlap = min(r[2] for r in rows) - max(r[1] for r in rows)
    need(overlap > 0, 'No client overlap')
    wall = max(r[2] for r in rows) - min(r[0] for r in rows)
    return {'peak': peak, 'max_pending': waiting, 'rows': [r[3] for r in rows],
            'combined_wall_tok_s': round(128 * streams / wall, 3),
            'client_overlap_s': round(overlap, 4) if streams == 2 else None}
