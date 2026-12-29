"""Small matched LAN quality checks, only after separate Hive owner/idle verification.

Bounded, non-executing exact answers. Never store prompts from the server, generated
code, reasoning or raw completions. A cap hit counts as a failed task.
"""
import json
import sys
from fractions import Fraction
from statistics import median

from hy41_live_client import Hy41
from nano95_live_client import LAN, http_controls, need


# Include numerical reasoning, stateful execution, data handling and exact format.
# No generated code is evaluated. Answers come from these local reference computations.
def tasks():
    yield 'transfer', ('A box has red and blue balls in ratio 5:7. After removing 9 blue balls and adding '
                       '3 red balls the ratio is 4:5. How many balls were there originally? Return an integer.'), 204
    yield 'route', ('Travel along directed edges A>B:4,A>C:2,C>B:1,B>D:5,C>D:9,B>E:3,E>D:1,D>F:2,E>F:6. '
                    'You must visit B and E. What is the minimum total cost from A to F? Return an integer.'), 9
    yield 'schedule', ('Jobs run in parallel whenever possible with unlimited workers. A takes 6, B takes 4. '
                       'C needs A and takes 3, D needs B and takes 8, E needs C and D and takes 5. '
                       'F needs C and takes 9. When are ALL done, starting at zero? Return an integer.'), 18
    yield 'bayes', ('A factory has lines X,Y,Z producing 20%,30%,50% of items. Their defect probabilities '
                    'are 5%,2%,1%. Given a random item is defective, what is the probability it came from X? '
                    'Return a reduced fraction as a quoted string like "1/2".'), str(Fraction(20 * 5, 20 * 5 + 30 * 2 + 50))
    yield 'python_alias', ('Python 3: what is the last value of a?\na = [[1], [2]]\nb = a[:]\nb[1] += [4]\n'
                           'b[0] = b[0]+[3]\na.append(b[1])\nb[1][0]=7\nReturn a nested array.'), [[1], [7, 4], [7, 4]]
    nums = [3, -2, 4, 4, 1, -5, 7, 2]
    state = 0
    seq = []
    for i, x in enumerate(nums):
        state = (state + x) % 7
        if state % 2:
            seq.append(i)
    yield 'python_mod', (f'Python 3: x={nums}\ns=0; a=[]\nfor i,v in enumerate(x):\n    s=(s+v)%7\n'
                         '    if s%2: a.append(i)\nReturn the final list a.'), seq
    yield 'sql_null', ('In SQL the rows of t(id,x) are (1,NULL),(2,0),(3,0),(4,2),(5,NULL),(6,3). '
                       'SELECT count(*), count(x), count(distinct x), sum(x) FROM t WHERE id<>2; '
                       'Return the result as an array in column order.'), [5, 3, 3, 5]
    yield 'intervals', ('Combine overlapping or touching half-open ranges [9,11),[1,4),[5,7),[2,5),[13,14),[10,13). '
                        'Return sorted [start,end] pairs as a nested array.'), [[1, 7], [9, 14]]
    yield 'ledger', ('Starting inventory A:6 B:7. Process unique transactions once, ignoring duplicate ids: '
                     'id4 move 2 A to B; id5 receive 8 A; id4 move 2 A to B; id6 ship 3 B; id7 move 4 B to A. '
                     'Return an object with just keys A and B.'), {'A': 16, 'B': 2}
    yield 'filter', ('Each record is (name,score,region): (Una,8,x),(Cal,9,y),(Ada,8,x),(Tim,10,x),(Bob,8,x). '
                     'Keep x, sort by score descending then by name ascending, skip the first, return the next two '
                     'names as an array of strings.'), ['Ada', 'Bob']
    yield 'calendar', ('A meeting starts 23:48 on Friday in UTC+5:30 and lasts 137 minutes. '
                       'What is its ending weekday and time in UTC-4? Return a quoted string "Weekday HH:MM".'), 'Friday 16:35'
    yield 'subsets', ('How many three-element subsets of {1,2,3,4,5,6,7,8,9} sum to 15? '
                      'Return an integer.'), sum(i+j+k == 15 for i in range(1, 10) for j in range(i+1, 10) for k in range(j+1, 10))


def correct(answer, expected):
    try:
        actual = json.loads(answer.strip())
    except (ValueError, RecursionError):
        return False
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def run(api):
    api.model(1048576, 2)
    api.idle()
    controls = http_controls(api)
    rows = []
    for name, question, answer in tasks():
        api.idle()
        r = api.chat(question + ' Output only the requested valid JSON value. No markdown or explanation.',
                     reasoning_effort='high', stream=True, cap=768, deadline=80)
        t = r['timings']
        need(t['cache_n'] == 0 and t['prompt_n'] == r['usage']['prompt_tokens'] and
             t['predicted_n'] == r['usage']['completion_tokens'], 'Unmatched token accounting')
        item = {'task': name, 'correct': r['finish'] == 'stop' and correct(r['content'], answer),
                'capped': r['finish'] == 'length', 'in': t['prompt_n'], 'out': t['predicted_n'],
                'ttft_s': round(r['ttft_s'], 3), 'wall_s': round(r['wall_s'], 3),
                'decode_tok_s': round(t['predicted_per_second'], 3)}
        rows.append(item)
        print(json.dumps(item), file=sys.stderr, flush=True)
    api.idle()
    return {'model': api.model_id, 'effort': 'high', 'cap': 768, 'temperature': 0, 'seed': 921, 'controls': controls,
            'score': sum(x['correct'] for x in rows), 'count': len(rows), 'capped': sum(x['capped'] for x in rows),
            'median_wall_s': median(x['wall_s'] for x in rows), 'median_decode_tok_s': median(x['decode_tok_s'] for x in rows),
            'rows': rows}


if __name__ == '__main__':
    print(json.dumps(run(Hy41(LAN, 8080)), indent=2, allow_nan=False))
