"""Additional High follow-up qualification. Import only, no launch, text logs or saved history."""
import math
import secrets

from nano95_live_client import need


def boundary(api, run, mode, randbelow):
    """Private High dialogue, no network outside the existing guarded client."""
    from trial_results import BoundaryMismatch, EdgeCheck as Check
    edge = mode == 'resident_edge'
    need(edge or mode == 'carry_edges', 'unexpected supplemental mode')
    cap = 768
    step = 0

    def verify(condition, check):
        if not condition:
            raise BoundaryMismatch(mode, step, check)

    records = []
    for index, size in enumerate((64762,) if edge else (2690, 2691)):
        scope = secrets.token_hex(24)
        first = str(10_000_000 + randbelow(10_000_000))
        second = str(50_000_000 + randbelow(10_000_000))
        filler = ''.join(f'Archive row {j}: ordinary paper and blue ink.\n' for j in range(5476 if edge else 240))
        adj = 'assigned ' if index else ''
        header = (f'{filler}Batch identifier: {first}.\nDispatch code: {second}.\n'
                  f'What is the {adj}batch identifier? Reply with only its eight digits.')
        initial = [dict(role='user', content=header)]
        question = 'What is the dispatch code? Only its eight digits.'
        pad = (''.join(f'Packing row {j}: ordinary paper and blue ink.\n' for j in range(62)) +
               'One note: blue.\n') if edge else ''
        target = 65536 if edge else size + 25
        offset = (size - 1) // 32 * 32

        def ask(messages, answer, total, cached, *, cold=False):
            nonlocal step
            step += 1  # The single action below is joined before advancing.

            def request():
                r = api.chat(messages=messages, conversation_id=scope, cap=cap, stream=True,
                             deadline=560 if edge else 90, cache_prompt=not cold,
                             chat_template_kwargs={'reasoning_effort': 'high'})
                t, u = r['timings'], r['usage']
                g = t['gsq']
                n = t['predicted_n']
                counts = (n, t['cache_n'], t['prompt_n'], u['completion_tokens'], u['prompt_tokens'],
                          u['prompt_tokens_details']['cached_tokens'], g['emissions'], g['overlap_steps'],
                          g['slot'], g['greedy921'], g['ignore_eos'], g['cold'])
                verify(all(type(x) is int and x >= 0 for x in counts), Check.COUNTERS)
                verify(g['slot'] in (0, 1), Check.SLOT)
                verify(not g['overlap_steps'], Check.OVERLAP)
                verify(g['greedy921'] == 1, Check.SAMPLER)
                verify(g['cold'] == int(cold), Check.COLD_FLAG)
                verify(g['ignore_eos'] == 0, Check.EOS_FLAG)
                verify(1 < n == g['emissions'] == u['completion_tokens'] <= cap, Check.EMISSIONS)
                verify(t['cache_n'] == u['prompt_tokens_details']['cached_tokens'], Check.CACHE_REPORTS)
                verify(t['cache_n'] == cached, Check.CACHE_EXPECTED)
                verify(total == u['prompt_tokens'], Check.TOTAL)
                verify(total == t['prompt_n'] + cached, Check.READ)
                # Count alone cannot identify truncation: EOS on the last allowed
                # token is a stop. Never transmit observed values or private text.
                verify(r['finish'] == g['finish'], Check.FINISH_MISMATCH)
                verify(r['finish'] != 'length', Check.LENGTH_AT_CAP if n == cap else Check.LENGTH_BELOW_CAP)
                verify(r['finish'] == 'stop', Check.FINISH)
                verify(r['reasoning'].strip(), Check.REASONING)
                verify(r['content'].strip() == answer, Check.ANSWER)
                verify(all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in
                           (r['ttft_s'], r['wall_s'], t['prompt_ms'], g['interval_ms'])), Check.DURATIONS)
                verify(r['ttft_s'] < r['wall_s'], Check.FIRST_DELTA)
                verify(g['interval_ms'] <= r['wall_s'] * 1000 + 1, Check.DECODE_INTERVAL)
                return (dict(total=total, cached=cached, read=t['prompt_n'], output=n, slot=g['slot'],
                             cold=g['cold'], ttft_s=r['ttft_s'], wall_s=r['wall_s']),
                        (r['content'], r['reasoning'], n))
            row, = run(request)['rows']
            return row

        setup, _ = ask(initial, first, size, 0)
        verify(size + setup['output'] - 1 <= 65536, Check.SETUP_LIMIT)
        # Resend only the verified visible eight digits; no hidden history.
        follow = initial + [dict(role='assistant', content=first), dict(role='user', content=pad + question)]
        warm, reference = ask(follow, second, target, offset)
        verify(setup['slot'] == warm['slot'], Check.OWNER)
        record = dict(setup=setup, warm=warm)
        if edge:
            # Prior prompt ended on the final hot row, and decoding crossed it.
            # An extension must still work, with no partial reuse on either slot.
            over = follow + [dict(role='assistant', content=second), dict(role='user', content=question)]
            record['over'], _ = ask(over, second, 65561, 0)
        record['cold'], replay = ask(follow, second, target, 0, cold=True)
        verify(replay[0] == reference[0], Check.REPLAY_ANSWER)
        verify(replay[1] == reference[1], Check.REPLAY_REASONING)
        verify(replay[2] == reference[2], Check.REPLAY_COUNT)
        records.append(record)
    return {'records': records}


def dialogue(api, run, *, paired, randbelow):
    """Use the foreground trial's existing guard/run function and loopback client.

    Answer a different second question, omitting prior reasoning as in a default
    chat. Compare with a forced full read of exactly that extended conversation.
    Neither the random challenge, the answer nor reasoning leaves this scope.
    """
    count = 2 if paired else 1
    setup, follow, expected = [], [], []
    for i in range(count):
        first = str(10_000_000 + i * 10_000_000 + randbelow(10_000_000))
        second = str(50_000_000 + i * 10_000_000 + randbelow(10_000_000))
        filler = ''.join(f'Archive row {j}: ordinary paper and blue ink.\n' for j in range(240 if paired else 784))
        prompt = (f'Batch identifier: {first}.\n{filler}Dispatch code: {second}.\n'
                  'What is the batch identifier from the header? Reply with only its eight digits.')
        setup.append(dict(messages=[{'role': 'user', 'content': prompt}], conversation_id=secrets.token_hex(24)))
        # Keep each stream's challenge in a disjoint range, including the
        # edited history. Even identical random draws must not conceal a swap.
        edited = str(80_000_000 + i * 10_000_000 + randbelow(10_000_000))
        expected.append((first, second, edited))

    def ask(data, name):
        def one(i):
            def call():
                r = api.chat(**data[i], cap=768, stream=True, deadline=150, cache_prompt=name != 'cold',
                             chat_template_kwargs={'reasoning_effort': 'high'})
                t, u = r['timings'], r['usage']
                g = t['gsq']
                row = dict(total=u['prompt_tokens'], read=t['prompt_n'], cached=t['cache_n'], output=t['predicted_n'],
                           slot=g['slot'], overlap=g['overlap_steps'], ttft_s=r['ttft_s'], wall_s=r['wall_s'])
                counts = [row[k] for k in ('total', 'read', 'cached', 'output', 'slot', 'overlap')]
                counts.extend((g['cold'], g['ignore_eos'], g['greedy921'], g['emissions'],
                               u['completion_tokens'], u['prompt_tokens_details']['cached_tokens']))
                wanted = {'setup': 0, 'warm': 1, 'cold': 1, 'edited': 2}[name]
                need(all(type(x) is int and x >= 0 for x in counts)
                     and row['slot'] in (0, 1) and row['total'] == row['read'] + row['cached']
                     and 0 < row['read'] and row['cached'] == u['prompt_tokens_details']['cached_tokens']
                     and 1 < row['output'] == g['emissions'] == u['completion_tokens'] <= 768
                     and row['overlap'] < row['output'] and (paired or not row['overlap'])
                     and g['ignore_eos'] == 0 and g['greedy921'] == 1 and g['cold'] == int(name == 'cold')
                     and (name == 'warm' or row['cached'] == 0) and r['finish'] == g['finish'] == 'stop'
                     and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in
                             (r['ttft_s'], r['wall_s'], t['prompt_ms'], g['interval_ms']))
                     and r['ttft_s'] < r['wall_s'] and r['reasoning'].strip()
                     and r['content'].strip() == expected[i][wanted], 'turn answer or accounting differs')
                return dict(row, _answer=r['content'], _thought=r['reasoning'])
            return call
        observation = run(*(one(i) for i in range(count)))
        rows = observation['rows']
        need(len(rows) == count and (not paired or
             (observation['peak'] == 2 and {r['slot'] for r in rows} == {0, 1} and min(r['overlap'] for r in rows) > 0)),
             'missing simultaneous checkpoint clients')
        return rows

    initial = ask(setup, 'setup')
    questions = ('What is the dispatch code? Only its eight digits.', 'Return the dispatch code as eight digits.')
    for data, row, question in zip(setup, initial, questions):
        lo, hi = (2400, 3100) if paired else (8300, 9300)
        need(lo <= row['total'] <= hi, 'unexpected checkpoint test length')
        follow.append(dict(data, messages=data['messages'] + [
            {'role': 'assistant', 'content': row['_answer']},
            {'role': 'user', 'content': question}]))
    warm = ask(follow, 'warm')
    for a, b in zip(initial, warm):
        need(b['total'] > a['total'] and b['cached'] == (a['total'] - 1) // 32 * 32 and
             a['slot'] == b['slot'] and 1 <= b['read'] <= 96, 'checkpoint missing or wrong slot')
    phases = dict(setup=initial, warm=warm)
    if paired:
        # Keep both slots populated. Change a late token in each long prefix
        # and extend the final question. A stale rewind would use the old code.
        edits = []
        for data, (_, original, replacement) in zip(follow, expected):
            first, answer, last = data['messages']
            changed = first['content'].replace('Dispatch code: ' + original, 'Dispatch code: ' + replacement)
            need(changed != first['content'], 'missing challenge')
            edits.append(dict(data, messages=[dict(first, content=changed), answer,
                         dict(last, content=last['content'] + ' Read it from the record above.')]))
        phases['edited'] = ask(edits, 'edited')
        need(all(e['total'] > b['total'] for b, e in zip(warm, phases['edited'])), 'edit not extended')
    phases['cold'] = ask(follow, 'cold')
    for b, d in zip(warm, phases['cold']):
        need(all(b[k] == d[k] for k in ('_answer', '_thought', 'output', 'total')), 'extended replay mismatch')
    fields = ('total', 'read', 'cached', 'output', 'slot', 'overlap', 'ttft_s', 'wall_s')
    return {key: [{k: row[k] for k in fields} for row in rows] for key, rows in phases.items()}
