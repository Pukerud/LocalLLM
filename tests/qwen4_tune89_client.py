#!/usr/bin/env python3
"""Idle-only synthetic client for the .89 tuning matrix; no lifecycle actions."""
import argparse
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import qwen4_cuda89_client as bench
import qwen4_cuda89_reasoning as reasoning
import qwen4_heretic_client as api
import qwen4_release_client as release
from localllm.qwen4 import release89_comparison as scoring

P = bench.P


def copies(client, seed):
    """A separate repeat-heavy control for target-verified suffix lookup, not a speed vote."""
    records = []
    for i in range(3):
        lines = [f'Item {j}: {color} glass beads and two paper labels.'
                 for j, color in enumerate(('red', 'blue', 'green', 'orange', 'pink', 'yellow')*3, 1)]
        text = '\n'.join(lines)
        messages = api.msgs('Copy the following list exactly, with no introduction or Markdown.\n'+text,
                            bench.tag(f'{seed}:copy:{i}'))
        r = client.stream(messages, 512)
        timing = r['timings']
        records.append(dict(body_sha256=r['body_sha256'], p=r['p'], n=r['n'], cache=api.cache_reuse(r),
                            seconds=r['seconds'], correct=r['finish']=='stop' and r['content'].strip()==text,
                            offered=timing.get('draft_n'), accepted=timing.get('draft_n_accepted')))
    return records


def measure(client, seed, mode, out):
    client.check()
    if client.api('/metrics')['live']['running'] or client.api('/metrics')['live']['queued']:
        raise RuntimeError('Not idle; no synthetic traffic')
    warm = client.stream(api.msgs('What is 7 times 9? Reply with only the integer.', bench.tag(seed+':warmup')), 32)
    if warm['content'].strip()!='63' or warm['finish']!='stop':
        raise RuntimeError('Warm-up correctness failed')
    r = dict(version=client.version, mode=mode, slots=4, context=P.CONTEXT, complete=False, rounds=[])
    r['warm_round'] = bench.round_trip(client, seed+':warm')
    for i in range(2 if mode=='lan' else bench.ROUNDS):
        row = bench.round_trip(client, f'{seed}:speed:{i}')
        r['rounds'].append(row)
        print('round', i+1, row['short']['tg'], row['long']['tg'], round(row['four']['aggregate_tok_s'], 2), flush=True)
    # Keep partial timings if a subsequent functional check fails. Never promote them.
    bench.save(out.with_suffix('.timed.json'), r)
    with patch.object(release, 'msgs', bench.Fixture(seed+':join')):
        r['join'] = release.writer_join(client)
    with patch.object(api, 'msgs', bench.Fixture(seed+':features')):
        r['quality'] = bench.quality(client, seed)
    nonce = hashlib.sha256((seed+':archive').encode()).hexdigest()[:32]
    with patch.object(api, 'uuid', SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=nonce))):
        r['lookup'] = bench.lookup(client, 49152)
    r['high'] = dict(version=client.version, scores=reasoning.evaluate(client, seed))
    r['copies'] = copies(client, seed)
    client.check()
    r['complete'] = True
    scoring.evidence(r, mode, client.version)
    bench.save(out, r)


def endpoint(mode):
    # The same measurement function can run on a freshly loaded .74 loopback
    # reference. Never fall back to the other port when the expected one is busy.
    isolated = mode in ('baseline-loopback', 'candidate')
    baseline = mode in ('baseline', 'baseline-loopback')
    return api.Client('127.0.0.1' if isolated else '192.168.1.69', P.BENCH_PORT if isolated else 8080, 4,
                      version=P.C74.VERSION if baseline else P.C89.VERSION, timeout=115)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('baseline', 'baseline-loopback', 'candidate', 'lan'))
    parser.add_argument('output', type=Path)
    parser.add_argument('seed')
    a = parser.parse_args()
    if os.geteuid()!=1000 or not a.output.is_absolute() or a.output.exists() or a.output.with_suffix('.timed.json').exists():
        parser.error('Use UID1000 and a fresh private output')
    os.umask(0o077)
    measure(endpoint(a.mode), a.seed, 'baseline' if a.mode=='baseline-loopback' else a.mode, a.output)


if __name__=='__main__':
    main()
