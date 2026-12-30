"""Validate the numeric child packet before crediting any qualification mode.

Only the sealed UID1000 client compares private answers. The supervisor can
independently verify the shape, coverage and accounting of its measurements.
"""
from enum import IntEnum
import json
import math
from statistics import median

from handoff import BENCH_MODES, QUALITY_MODES, E, need


class EdgeCheck(IntEnum):
    COUNTERS = 1
    SLOT = 2
    OVERLAP = 3
    SAMPLER = 4
    COLD_FLAG = 5
    EOS_FLAG = 6
    EMISSIONS = 7
    CACHE_REPORTS = 8
    CACHE_EXPECTED = 9
    TOTAL = 10
    READ = 11
    FINISH = 12
    REASONING = 13
    ANSWER = 14
    DURATIONS = 15
    FIRST_DELTA = 16
    DECODE_INTERVAL = 17
    SETUP_LIMIT = 18
    OWNER = 19
    REPLAY_ANSWER = 20
    REPLAY_REASONING = 21
    REPLAY_COUNT = 22
    LENGTH_AT_CAP = 23
    LENGTH_BELOW_CAP = 24
    FINISH_MISMATCH = 25


class BoundaryMismatch(E.SafetyError):
    """Failure only. Two fixed bytes; never transmit observed values or exception text."""
    def __init__(self, mode, step, check):
        # One-based ordinal within the group. The mode is independently known
        # to the parent and is never supplied by the measurement child.
        phases = {'carry_edges': ('setup', 'warm', 'cold') * 2,
                  'resident_edge': ('setup', 'warm', 'over', 'cold')}
        need(mode in phases and type(step) is int and 1 <= step <= len(phases[mode]) and
             type(check) is EdgeCheck, 'bad boundary refusal')
        phase = phases[mode][step - 1]
        need((check != EdgeCheck.OWNER or phase == 'warm') and
             (check != EdgeCheck.SETUP_LIMIT or phase == 'setup') and
             (check not in (EdgeCheck.REPLAY_ANSWER, EdgeCheck.REPLAY_REASONING, EdgeCheck.REPLAY_COUNT)
              or phase == 'cold'), 'bad boundary phase')
        super().__init__('boundary measurement refused')
        self.step, self.check = step, check

    def packet(self):
        return b'edge ' + bytes((self.step, self.check))

    @classmethod
    def unpack(cls, mode, msg):
        need(len(msg) == 7 and msg.startswith(b'edge ') and msg[6] in tuple(EdgeCheck),
             'bad boundary packet')
        return cls(mode, msg[5], EdgeCheck(msg[6]))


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


def _quality(group, count=1, *, high=False, cancel=False, simultaneous=False):
    _fields(group, 'peak rows')
    need(_nat(group['peak']) and group['peak'] <= count and (not simultaneous or group['peak'] == count),
         'wrong quality activity')
    rows = _rows(group['rows'], count)
    for i, row in enumerate(rows):
        if cancel and i == 1:
            _fields(row, 'disconnected')
            need(row['disconnected'] is True, 'missing disconnect')
            continue
        _fields(row, 'input output slot high ttft_s wall_s gap_ms overlap_steps')
        _stream(row)
        need(row['high'] is high and _nat(row['input']) and row['input'] and _real(row['gap_ms']) and
             _nat(row['overlap_steps']) and row['overlap_steps'] < row['output'], 'invalid quality counts')
    if count == 2 and not cancel:
        need(rows[0]['slot'] != rows[1]['slot'], 'duplicate slot')


def _turns(data, paired):
    n = 2 if paired else 1
    _fields(data, 'setup warm edited cold' if paired else 'setup warm cold')
    for phase, rows in data.items():
        for r in _rows(rows, n):
            _fields(r, 'total read cached output slot overlap ttft_s wall_s')
            _stream(r)
            need(all(_nat(r[k]) for k in ('total', 'read', 'cached', 'overlap')) and
                 1 < r['output'] <= 768 and (r['overlap'] > 0) == paired and r['overlap'] < r['output'] and
                 r['read'] > 0 and r['read'] + r['cached'] == r['total'] and
                 (phase == 'warm') == (r['cached'] > 0), 'wrong turn accounting')
        need(len({r['slot'] for r in rows}) == n, 'duplicate turn slot')
    for i, (a, b, d) in enumerate(zip(data['setup'], data['warm'], data['cold'])):
        lo, hi = (2400, 3100) if paired else (8300, 9300)
        need(lo <= a['total'] <= hi and a['total'] < b['total'] == d['total'] and
             a['slot'] == b['slot'] and b['cached'] == (a['total'] - 1) // 32 * 32 and b['read'] <= 96 and
             b['output'] == d['output'] and (not paired or data['edited'][i]['total'] > b['total']),
             'incomplete turn comparison')


_GAPS = 'content_events sse_p95_ms sse_max_ms sse_over_100ms'
_MEDIANS = 'wall_s ttft_s decode_tok_s prefill_tok_s sse_p95_ms sse_over_100ms'


def _gaps(r):
    need(_nat(r['content_events']) and r['content_events'] >= 2 and _nat(r['sse_over_100ms']) and
         r['sse_over_100ms'] < r['content_events'] and _real(r['sse_max_ms']) and _real(r['sse_p95_ms']) and
         r['sse_max_ms'] >= r['sse_p95_ms'], 'invalid visible gaps')


def _series(mode, data):
    _fields(data, 'runs per_request sampled seed chunk median_combined_wall_tok_s')
    n = 2 if mode in ('pair', 'sampled_pair', 'joining') else 1
    need(data['sampled'] is mode.startswith('sampled_') and _nat(data['seed']) and _nat(data['chunk']) and
         data['seed'] == 921 and data['chunk'] == 32,
         'different timing protocol')
    runs = _rows(data['runs'], 3)
    for group in runs:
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
                    'decode_tok_s prefill_tok_s ' + _GAPS + (' events_before_join from_join' if short else ''))
            _stream(r)
            _gaps(r)
            need(all(_nat(r[k]) for k in ('input', 'decode_intervals', 'native_overlap_steps')) and
                 (r['input'], r['output']) == ((7092, 24) if lookup else ((45, 47)[i], 128)) and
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
        need(len({r['slot'] for r in rows}) == n and speed == round(sum(r['output'] for r in rows) / elapsed, 3),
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


def _boundary(mode, data):
    edge = mode == 'resident_edge'
    _fields(data, 'records')
    sizes = (64762,) if edge else (2690, 2691)
    for size, item in zip(sizes, _rows(data['records'], len(sizes))):
        _fields(item, 'setup warm over cold' if edge else 'setup warm cold')
        end = 65536 if edge else size + 25
        for phase, r in item.items():
            _fields(r, 'total read cached output slot cold ttft_s wall_s')
            _stream(r)
            total = size if phase == 'setup' else 65561 if phase == 'over' else end
            cached = (size - 1) // 32 * 32 if phase == 'warm' else 0
            need(all(_nat(r[k]) for k in ('total', 'read', 'cached', 'cold')) and
                 r['total'] == total == r['read'] + r['cached'] and r['cached'] == cached and
                 r['cold'] == int(phase == 'cold') and 1 < r['output'] <= 768 and
                 r['wall_s'] < (560 if edge else 90), 'invalid boundary measurement')
        a, b, d = (item[n] for n in ('setup', 'warm', 'cold'))
        need(a['slot'] == b['slot'] and size + a['output'] - 1 <= 65536 and b['output'] == d['output'],
             'missing checkpoint parity')


def parse(mode, packet):
    def unique(pairs):
        obj = dict(pairs)
        need(len(obj) == len(pairs), 'duplicate measurement key')
        return obj
    data = json.loads(packet, object_pairs_hook=unique)
    if mode in ('carry_edges', 'resident_edge'):
        _boundary(mode, data)
        return data
    need(mode in QUALITY_MODES + BENCH_MODES, 'unexpected trial mode')
    if mode in BENCH_MODES:
        _series(mode, data)
    elif mode in ('turn_single', 'turn_pair'):
        _turns(data, mode == 'turn_pair')
    elif mode == 'controls':
        _fields(data, 'ui_host_origin off default')
        need(data['ui_host_origin'] is True, 'missing API controls')
        _quality(data['off'])
        _quality(data['default'], high=True)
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
