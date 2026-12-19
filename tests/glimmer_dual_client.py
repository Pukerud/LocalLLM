"""UID1000-only Glimmer concurrency measurements on an already approved, idle endpoint."""
import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import re
import statistics
import threading
import time

from glimmer_live_client import GlimmerAPI, HOLDOUT, PROMPTS, timed_set
from nano95_live_client import LAN, LOOP, need
from nano95_tune_client import corpus


def occupancy(api):
    metrics = api.read('/metrics', timeout=4).decode('ascii')
    counts = []
    for kind in ('processing', 'deferred'):
        values = re.findall(r'^llamacpp:requests_' + kind + r'[ \t]+([0-9]+)[ \t]*$', metrics, re.M)
        need(len(values) == 1, 'Missing or ambiguous native request counters')
        counts.append(int(values[0]))
    return tuple(counts)


def pair(api, prompts, *, slots, drafts, seed, cap=256, answers=None, deadline=75):
    """Two clients on distinct TCP connections. Time the streams, not the monitoring loop."""
    need(slots in (1, 2) and len(prompts) == 2 and prompts[0] != prompts[1], 'Expected two distinct prompts')
    need(occupancy(api) == (0, 0), 'Not idle before paired request')
    start_gate = threading.Barrier(2, timeout=5)

    def stream(i):
        start_gate.wait()
        start = time.monotonic()
        result = api.chat(prompts[i], cap=cap, stream=True, deadline=deadline, temperature=1 if answers is None else 0,
                          seed=seed, ignore_eos=answers is None)
        end = time.monotonic()
        usage, t = result['usage'], result['timings']
        count, accepted = t.get('draft_n', 0), t.get('draft_n_accepted', 0)
        need(t['cache_n'] == 0 and t['prompt_n'] == usage['prompt_tokens'] and
             t['predicted_n'] == usage['completion_tokens'] and 0 < t['predicted_n'] <= cap,
             'Cold token accounting failed')
        need(0 < accepted <= count <= drafts * (t['predicted_n'] + 1), 'Missing or inconsistent speculative counters')
        need(all(math.isfinite(x) and x > 0 for x in (result['ttft_s'], result['wall_s'], t['predicted_per_second'])),
             'Bad timings')
        row = dict(input=t['prompt_n'], output=t['predicted_n'], cache=t['cache_n'], ttft_s=result['ttft_s'],
                   wall_s=result['wall_s'], decode_tok_s=t['predicted_per_second'], drafted=count, accepted=accepted)
        if answers is None:
            need(t['predicted_n'] == cap and result['finish'] == 'length', 'Incomplete fixed-length stream')
        else:
            codes, raw = answers[i]
            need(result['finish'] == 'stop' and re.findall(r'\b\d{6}\b', result['content']) == codes and
                 0 <= row['input'] - raw <= 512, 'Incorrect, cross-stream or truncated records')
            row.update(correct=len(codes), prefill_tok_s=t['prompt_per_second'])
        return start, end, row

    peak, queue = 0, 0
    until = time.monotonic() + deadline + 5
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(stream, i) for i in range(2)]
        while not all(job.done() for job in jobs):
            need(time.monotonic() < until, 'Paired deadline')
            active, pending = occupancy(api)
            peak, queue = max(peak, active), max(queue, pending)
            time.sleep(.10)
        data = [job.result() for job in jobs]
    need(peak == slots and (slots == 1 or queue == 0), 'Expected native slot occupancy not proved')
    wall = max(end for _, end, _ in data) - min(start for start, _, _ in data)
    overlap = min(end for _, end, _ in data) - max(start + row['ttft_s'] for start, _, row in data)
    if slots == 2 and answers is None:
        need(overlap > 0, 'No overlap between generated streams')
    return {'peak_processing': peak, 'peak_deferred': queue, 'overlap_s': max(0, overlap), 'wall_s': wall,
            'combined_tok_s': sum(row['output'] for _, _, row in data) / wall, 'rows': [row for _, _, row in data]}


def isolated_retrieval(api, drafts, *, long):
    # Same keys at the same depths, but mutually exclusive answers in the two windows.
    text, codes, *_ = corpus('cold41k')
    if not long:
        text = '\n'.join(s for i, s in enumerate(text.splitlines()) if not s.startswith('Archive row ') or not i % 8)
    other = ['346819', '857201', '294736', '125384']
    alternate = text
    for old, new in zip(codes, other):
        need(text.count(old) == 1 and new not in text, 'Ambiguous record')
        alternate = alternate.replace(old, new)
    prompts = (text, alternate)
    expected = []
    for prompt, values in zip(prompts, (codes, other)):
        n = len(api.obj('/tokenize', {'content': prompt, 'add_special': False, 'parse_special': False})['tokens'])
        need((40000 <= n <= 42500) if long else (4800 <= n <= 5800), 'Unexpected fixture token count')
        expected.append((values, n))
    return pair(api, prompts, slots=2, drafts=drafts, seed=921, cap=768, answers=expected, deadline=220 if long else 75)


def benchmark(api, slots, drafts, *, holdout):
    prompts, seed = (HOLDOUT, 19083) if holdout else (PROMPTS, 528)
    out = {}
    if not holdout:
        out['solo'] = timed_set(api, drafts, prompts, temperature=1, seed=seed)
    pairs = [pair(api, (prompts[i], prompts[j]), slots=slots, drafts=drafts, seed=seed)
             for i, j in ((0, 1), (1, 2), (2, 0))]
    seconds = sum(r['wall_s'] for r in pairs)
    out.update(pairs=pairs, total_pair_wall_s=seconds, combined_tok_s=1536 / seconds,
               median_pair_wall_s=statistics.median(r['wall_s'] for r in pairs))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('baseline', 'screen', 'holdout', 'isolation', 'long', 'lan'))
    p.add_argument('--drafts', required=True, type=int, choices=(3, 5, 7))
    a = p.parse_args()
    need(os.geteuid() == 1000, 'Unprivileged client only')
    slots = 1 if a.mode == 'baseline' else 2
    need(slots != 1 or a.drafts == 7, 'The reference is single-slot q8-p7')
    api = GlimmerAPI(LAN, 8080) if a.mode in ('baseline', 'lan') else GlimmerAPI(LOOP, 18080)
    effort = api.defaults(slots=slots)
    need(Path(api.obj('/props')['model_path']).name == 'glimmer-Q8_0.gguf', 'Wrong Glimmer target')
    if a.mode in ('baseline', 'screen', 'holdout'):
        result = benchmark(api, slots, a.drafts, holdout=a.mode == 'holdout')
    else:
        result = isolated_retrieval(api, a.drafts, long=a.mode == 'long')
    print(json.dumps({'slots': slots, 'drafts': a.drafts, 'effort': effort, a.mode: result}, allow_nan=False))


if __name__ == '__main__':
    main()
