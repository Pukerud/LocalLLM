"""Validate the numeric child packet before crediting any qualification mode.

Only the sealed UID1000 client compares private answers. The supervisor can
independently verify the shape, coverage and accounting of its measurements.
"""
import json
import math
from statistics import median

from handoff import BENCH_MODES, HIGH_MODES, QUALITY_MODES, need


def _fields(obj, names):
    need(type(obj) is dict and set(obj) == set(names.split()), 'unexpected measurement fields')


def _rows(items, count):
    need(type(items) is list and len(items) == count, 'wrong number of measurements')
    return items


def _nat(x):
    return type(x) is int and x >= 0


def _real(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def _stream(r):
    need(_nat(r['slot']) and r['slot'] < 2 and _nat(r['output']) and r['output'] > 0 and
         _real(r['ttft_s']) and _real(r['wall_s']) and 0 < r['ttft_s'] < r['wall_s'], 'invalid stream')


def _quality(group, count=1, *, high=False, cancel=False, simultaneous=False, sampled=False):
    _fields(group, 'peak rows')
    need(_nat(group['peak']) and group['peak'] <= count and (not simultaneous or group['peak'] == count),
         'wrong quality activity')
    rows = _rows(group['rows'], count)
    for i, row in enumerate(rows):
        if cancel and i == 1:
            _fields(row, 'disconnected')
            need(row['disconnected'] is True, 'missing disconnect')
            continue
        extra = ' reasoning_tokens visible_s elapsed_s interval_ms decode_tok_s' if sampled else ''
        _fields(row, 'input output slot high ttft_s wall_s gap_ms overlap_steps' + extra)
        _stream(row)
        need(row['high'] is high and _nat(row['input']) and row['input'] and _real(row['gap_ms']) and
             _nat(row['overlap_steps']) and row['overlap_steps'] < row['output'], 'invalid quality counts')
        if sampled:
            ms = row['interval_ms']
            need(high and _nat(row['reasoning_tokens']) and 0 < row['reasoning_tokens'] < row['output'] <= 384 and
                 not row['overlap_steps'] and all(_real(row[k]) for k in ('visible_s', 'elapsed_s', 'interval_ms', 'decode_tok_s')) and
                 row['ttft_s'] <= row['visible_s'] + .00005 < row['elapsed_s'] + .00005 and
                 row['wall_s'] <= row['elapsed_s'] + .00005 and 0 < row['gap_ms'] <= ms <= row['wall_s'] * 1000 + 1.05 and
                 row['decode_tok_s'] == round((row['output'] - 1) * 1000 / ms, 3), 'invalid sampled answer clock')
    if count == 2 and not cancel:
        need(rows[0]['slot'] != rows[1]['slot'], 'duplicate slot')


_GAPS = 'content_events sse_p95_ms sse_max_ms sse_over_100ms'
_HIGH = 'model_events reasoning_tokens prompt_index sse_p95_ms sse_max_ms sse_over_100ms'
_MEDIANS = 'wall_s ttft_s decode_tok_s prefill_tok_s sse_p95_ms sse_over_100ms'


def _gaps(r):
    events = r['model_events'] if 'model_events' in r else r['content_events']
    need(_nat(events) and events >= 2 and _nat(r['sse_over_100ms']) and
         r['sse_over_100ms'] < events and _real(r['sse_max_ms']) and _real(r['sse_p95_ms']) and
         r['sse_max_ms'] >= r['sse_p95_ms'], 'invalid visible gaps')


def _series(mode, data):
    _fields(data, 'runs per_request sampled seed chunk median_combined_wall_tok_s')
    n = 2 if mode in ('pair', 'sampled_pair', 'high_pair', 'joining') else 1
    high = mode in HIGH_MODES
    need(data['sampled'] is (high or mode.startswith('sampled_')) and _nat(data['seed']) and _nat(data['chunk']) and
         data['seed'] == 921 and data['chunk'] == 32,
         'different timing protocol')
    runs = _rows(data['runs'], 3)
    for j, group in enumerate(runs):
        _fields(group, 'peak max_pending rows combined_wall_tok_s client_overlap_s elapsed_s')
        overlap, speed, elapsed = group['client_overlap_s'], group['combined_wall_tok_s'], group['elapsed_s']
        need(_nat(group['peak']) and group['peak'] == n and _nat(group['max_pending']) and not group['max_pending']
             and _real(speed) and speed > 0 and _real(elapsed) and elapsed > 0 and
             (overlap is None if n == 1 else _real(overlap) and overlap <= elapsed + .00005), 'invalid timing run')
        rows = _rows(group['rows'], n)
        for i, r in enumerate(rows):
            short = mode == 'joining' and i == 0
            lookup = mode in ('joining', 'prefill') and i == n - 1
            _fields(r, 'input output slot ttft_s wall_s prompt_ms interval_ms decode_intervals max_gap_ms native_overlap_steps '
                    'start_s first_s last_s end_s decode_tok_s prefill_tok_s ' + (_HIGH if high else _GAPS) +
                    (' events_before_join from_join' if short else ''))
            _stream(r)
            _gaps(r)
            need(all(_real(r[k]) for k in ('start_s', 'first_s', 'last_s', 'end_s')) and
                 r['start_s'] < r['first_s'] <= r['last_s'] <= r['end_s'] <= elapsed and
                 r['wall_s'] <= r['end_s'] - r['start_s'] + .00005 and
                 r['ttft_s'] <= r['first_s'] - r['start_s'] + .00005, 'invalid request clock')
            expected = (45, 47)[i]
            if high:
                index = (j + i) % 3
                need(_nat(r['prompt_index']) and r['prompt_index'] == index and
                     _nat(r['reasoning_tokens']) and 0 < r['reasoning_tokens'] <= 128, 'missing High evidence')
                expected = (42, 44, 42)[index]
            need(all(_nat(r[k]) for k in ('input', 'decode_intervals', 'native_overlap_steps')) and
                 (r['input'], r['output']) == ((7092, 24) if lookup else (expected, 128)) and
                 r['decode_intervals'] == r['output'] - 1 >= r['native_overlap_steps'] and
                 (mode == 'joining' or (r['native_overlap_steps'] > 0) == (n == 2)) and
                 all(_real(r[k]) and r[k] > 0 for k in ('max_gap_ms', 'decode_tok_s', 'prefill_tok_s')),
                 'invalid timing counters')
            # Raw denominators, not the rounded rates or the sum of two
            # client durations. Per-request wall_s is rounded to 0.1 ms.
            ms, prompt = r['interval_ms'], r['prompt_ms']
            need(_real(ms) and _real(prompt) and prompt > 0 and r['max_gap_ms'] <= ms <= r['wall_s'] * 1000 + 1.05
                 and r['wall_s'] <= elapsed + .00005 and r['decode_tok_s'] == round((r['output'] - 1) * 1000 / ms, 3)
                 and r['prefill_tok_s'] == round(r['input'] * 1000 / prompt, 3), 'wrong timing denominator')
            if short:
                _fields(r['from_join'], _GAPS)
                _gaps(r['from_join'])
                need(_nat(r['events_before_join']) and 8 <= r['events_before_join'] < r['content_events'] and
                     r['from_join']['content_events'] == r['content_events'] - r['events_before_join'] + 1,
                     'missing active join')
        if n == 2:
            span = min(r['last_s'] for r in rows) - max(r['first_s'] for r in rows)
            need((mode == 'joining' or span > 0) and overlap == round(max(0., span), 4), 'wrong stream overlap')
        need(min(r['start_s'] for r in rows) == 0 and max(r['end_s'] for r in rows) == elapsed and
             len({r['slot'] for r in rows}) == n and speed == round(sum(r['output'] for r in rows) / elapsed, 3),
             'timing slots reused or wrong wall throughput')
    need(_real(data['median_combined_wall_tok_s']) and
         data['median_combined_wall_tok_s'] == median(r['combined_wall_tok_s'] for r in runs), 'wrong aggregate')
    for i, summary in enumerate(_rows(data['per_request'], n)):
        rows = [g['rows'][i] for g in runs]
        expected = {k: median(r[k] for r in rows) for k in _MEDIANS.split()}
        expected.update(worst_gap_ms=max(r['max_gap_ms'] for r in rows), worst_sse_ms=max(r['sse_max_ms'] for r in rows))
        if mode == 'joining' and not i:
            expected.update(worst_join_sse_ms=max(r['from_join']['sse_max_ms'] for r in rows),
                            median_join_over_100ms=median(r['from_join']['sse_over_100ms'] for r in rows))
        need(summary == expected and all(_real(v) for v in summary.values()), 'wrong per-request statistics')


def parse(mode, packet):
    def unique(pairs):
        obj = dict(pairs)
        need(len(obj) == len(pairs), 'duplicate measurement key')
        return obj
    data = json.loads(packet, object_pairs_hook=unique)
    need(mode in QUALITY_MODES + BENCH_MODES, 'unexpected trial mode')
    if mode in BENCH_MODES:
        _series(mode, data)
    elif mode == 'controls':
        _fields(data, 'ui_host_origin off default sampled_high')
        need(data['ui_host_origin'] is True, 'missing API controls')
        _quality(data['off'])
        _quality(data['default'], high=True)
        _quality(data['sampled_high'], high=True, sampled=True)
    elif mode == 'reasoning':
        _fields(data, 'transfer python_alias sql_null')
        for group in data.values():
            _quality(group, high=True)
    elif mode == 'cancel':
        _fields(data, 'disconnect reuse')
        _quality(data['disconnect'], 2, cancel=True)
        need(data['disconnect']['rows'][0]['overlap_steps'] > 0, 'missing cancel overlap')
        _quality(data['reuse'])
    else:
        need(mode in ('vision', 'mixed', 'retrieval', 'competing'), 'missing quality schema')
        _quality(data, 2, simultaneous=mode != 'mixed')
        if mode == 'retrieval':
            need(all(r['overlap_steps'] > 0 for r in data['rows']), 'missing paired decode')
    return data
