"""Matched follow-up latency on *one* pre-authorized, independently guarded HY4 service.

Import only. No endpoint discovery, launch, retry or timer that waits for idle.
The caller supplies a supervised request function. No text leaves the scorer.
"""
import math
from pathlib import Path
import secrets
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from hy41_chat import Chat, require

MODES = ('off', 'high', 'high', 'off', 'off', 'high')
EXACT = ('high_exact',) * 3  # separate follow-on experiment; never replace a missed hit
OPTIONS = dict(temperature=0, seed=921, max_tokens=768)


def ledger(a, b, salt):
    depots = ('North', 'West', 'East', 'South')
    rows = ''.join(f'Crate {i:04}: {depots[(i + salt) % 4]} depot, {(31*i + salt) % 900 + 100} packs.\n'
                   for i in range(1, 1101))
    return (f'Warehouse inventory. Batch identifier: {a}.\n{rows}End of ledger. Dispatch code: {b}.\n'
            'What is the batch identifier from the header? Reply with only its eight digits.')


def dialogue(mode, call):
    """Real benchmark: accept only a miss or a complete committed-prefix hit."""
    pair = _triplet(mode, call)
    initial, warm = pair['setup'], pair['warm']
    require(warm['cached'] in (0, initial['total'] + initial['output'] - 1))
    return pair


def _triplet(mode, call):
    """Common checks. The CPU fixture validates its own exact synthetic rewind offset."""
    require(mode in MODES + EXACT)
    high, exact = mode != 'off', mode == 'high_exact'
    session = Chat(effort='high' if high else 'off', preserve=high, exact_history=exact)
    a = str(10_000_000 + secrets.randbelow(40_000_000))
    b = str(50_000_000 + secrets.randbelow(50_000_000))
    setup = session._request(ledger(a, b, secrets.randbelow(900)))
    setup.update(OPTIONS)
    answer, initial = call(setup, exact_history=exact)
    require(answer['content'].strip() == a and not initial['cached'] and
            bool(answer.get('reasoning_content')) == exact)
    # The same new question, assistant history and settings in both arms.
    # Force a full read only after measuring the cache-eligible follow-up.
    follow = dict(setup, messages=setup['messages'] + [answer,
        {'role': 'user', 'content': 'What is the dispatch code? Only its eight digits.'}])
    response, warm = call(follow, exact_history=False)
    control, cold = call(dict(follow, cache_prompt=False), exact_history=False)
    require(response['content'].strip() == control['content'].strip() == b)
    require(cold['cold'] == 1 and cold['cached'] == 0 and warm['cold'] == initial['cold'] == 0 and
            initial['total'] < warm['total'] == cold['total'] and
            (not warm['cached'] or warm['slot'] == initial['slot']))
    for row in (initial, warm, cold):
        require(12_000 <= row['total'] <= 16_000 and row['slot'] in (0, 1) and
                row['greedy921'] == 1 and row['ignore_eos'] == row['overlap'] == 0 and
                (row['reasoning'] > 0) == high and row['output'] > 1 and
                0 < row['ttft_s'] <= row['visible_s'] <= row['wall_s'] and
                0 < row['interval_ms'] <= row['wall_s'] * 1000 + 1 and row['prompt_ms'] > 0 and
                all(type(x) in (int, float) and x >= 0 and math.isfinite(x) for x in row.values()))
    return dict(mode=mode, setup=initial, warm=warm, cold=cold)


def summary(pairs):
    modes = tuple(p['mode'] for p in pairs)
    require(modes in (MODES, EXACT, MODES + EXACT))
    result = {}
    for mode in dict.fromkeys(modes):
        rows = [p for p in pairs if p['mode'] == mode]
        result[mode] = {'hits': sum(bool(p['warm']['cached']) for p in rows)}
        for key in ('ttft_s', 'visible_s', 'wall_s'):
            result[mode][key] = {k: median(p[k][key] for p in rows) for k in ('setup', 'cold', 'warm')}
            result[mode][key]['median_paired_ratio'] = median(p['cold'][key] / p['warm'][key] for p in rows)
        result[mode]['both_turns_wall_ratio'] = median(
            (p['setup']['wall_s'] + p['cold']['wall_s']) / (p['setup']['wall_s'] + p['warm']['wall_s']) for p in rows)
    return result
