"""Bounded, key-free probes of a separately verified idle Hive endpoint. No lifecycle controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import secrets
import sys
import threading
import time

from nano95_live_client import API, LAN, LOOP, SPEED, http_controls, need, png, response


class Hy41(API):
    model_id = 'hy4.1-flash-gsq-rco-q3_k_s-gcsa'
    vocab_size = 120832

    def fast(self, prompt, **options):
        return self.chat(prompt, chat_template_kwargs={'reasoning_effort': 'no_think'}, **options)

    def occupancy(self):
        metrics = self.read('/metrics', timeout=5).decode('ascii')
        counts = []
        for name in ('processing', 'deferred'):
            [value] = re.findall(r'^llamacpp:requests_' + name + r'[ \t]+(\d+)[ \t]*$', metrics, re.M)
            counts.append(int(value))
        return tuple(counts)

    def idle(self):
        need(self.occupancy() == (0, 0), 'Endpoint busy; no further requests')


def effort_controls(api):
    """Llama Chat sends a boolean; the unadapted GGUF silently ignored Off."""
    prompt = 'What is 17 times 13? Give only the integer.'
    off = {'chat_template_kwargs': {'enable_thinking': False}}

    def render(**options):
        return api.obj('/apply-template', {'model': api.model_id,
                       'messages': [{'role': 'user', 'content': prompt}], **options})['prompt']

    high = render(reasoning_effort='high')
    fast = render(chat_template_kwargs={'reasoning_effort': 'no_think'})
    need('reasoning_effort:high' in high and 'reasoning_effort:no_think' in fast and render() == high and
         render(**off) == render(reasoning_effort='none') == render(reasoning_effort='off') == fast,
         'Unexpected High or Off rendering')
    api.idle()
    answer = api.chat(prompt, cap=32, stream=True, **off)
    need(not answer['reasoning'] and answer['content'].strip().strip('` .') == '221' and answer['finish'] == 'stop',
         'Off did not produce a direct answer')
    return {'effort_prompt_parity': True, 'off_integer': 221, 'off_output_tokens': answer['usage']['completion_tokens']}


def features(api):
    checks = http_controls(api)
    checks.update(effort_controls(api))
    api.idle()
    text = api.chat('What is 9 times 7? Give only the integer.', cap=384, stream=True, deadline=120)
    need(text['finish'] == 'stop' and text['content'].strip().strip('` .') == '63', 'Wrong streamed answer')
    colors = []
    for pair in (['red', 'blue'], ['blue', 'red']):
        api.idle()
        data = [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': png(*pair)}},
            {'type': 'text', 'text': 'Name the two solid colors from left to right. Return only two English color words.'}]}]
        msg, finish = response(api.fast(data, cap=96), api.model_id)
        words = re.findall(r'\b(red|blue)\b', (msg['content'] or '').lower())
        need(finish == 'stop' and words == pair, 'Swapped-image check failed')
        colors.append(words)
    return {**checks, 'streamed_integer': 63, 'separate_reasoning': bool(text['reasoning'].strip()),
            'ordered_vision': colors, 'text_decode_tok_s': text['timings']['predicted_per_second']}


def dual(api, lines):
    """Measure admission and stream overlap, not just two successful serial responses."""
    codes = [str(i * 10000000 + secrets.randbelow(10000000)) for i in (3, 7)]
    gate = threading.Barrier(2, timeout=8)
    filler = ''.join(f'Archive row {i}: ordinary paper and blue ink.\n' for i in range(lines))
    # Prompt ingestion can alternate between slots; the second stream may
    # wait for nearly both prefills even when both requests are processing.
    deadline = 1050 if lines else 120

    def one(i):
        prompt = (f'The pass number for this record is {codes[i]}.\n' + filler +
                  'Copy the pass number for this record on six separate lines. No other text.')
        gate.wait()
        result = api.fast(prompt, stream=True, cap=128, deadline=deadline)
        end = time.monotonic()
        t = result['timings']
        need(result['finish'] == 'stop' and re.findall(r'\d+', result['content']) == [codes[i]] * 6,
             'Cross-talk or wrong pass numbers')
        need(t['cache_n'] == 0 and t['prompt_n'] == result['usage']['prompt_tokens'] and
             t['predicted_n'] == result['usage']['completion_tokens'] and t['prompt_n'] >= 8 * lines,
             'Unexpected reuse, truncation or token accounting')
        return end - result['wall_s'] + result['ttft_s'], end, {
            'input': t['prompt_n'], 'output': t['predicted_n'], 'decode_tok_s': t['predicted_per_second'],
            'ttft_s': result['ttft_s'], 'prefill_tok_s': t['prompt_per_second']}

    api.idle()
    peak = queued = 0
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(one, i) for i in range(2)]
        while not all(job.done() for job in jobs):
            active, waiting = api.occupancy()
            peak, queued = max(peak, active), max(queued, waiting)
            time.sleep(.12)
        results = [job.result() for job in jobs]
    overlap = min(x[1] for x in results) - max(x[0] for x in results)
    need(peak == 2 and queued == 0 and (lines or overlap > 0), 'Two simultaneous streams not demonstrated')
    return {'peak_processing': peak, 'peak_deferred': queued, 'decode_overlap_s': max(0., overlap),
            'correct_isolated_streams': 2, 'rows': [x[2] for x in results]}


def speed(api, streams):
    """Same uncached prompts and 128-token budget as the Q8 LAN baseline."""
    need(streams in (1, 2), 'Expected one or two streams')
    gate = threading.Barrier(streams, timeout=6)

    def ask(prompt):
        gate.wait()
        start = time.monotonic()
        r = api.fast(prompt, stream=True, cap=128, deadline=110, ignore_eos=True)
        end = time.monotonic()
        t = r['timings']
        need(r['content'].strip() and not r['reasoning'].strip() and r['finish'] == 'length' and
             t['cache_n'] == 0 and t['prompt_n'] == r['usage']['prompt_tokens'] and
             t['predicted_n'] == r['usage']['completion_tokens'] == 128, 'Unmatched speed sample')
        return start, start + r['ttft_s'], end, {
            'input': t['prompt_n'], 'output': t['predicted_n'], 'ttft_s': round(r['ttft_s'], 3),
            'wall_s': round(r['wall_s'], 3), 'decode_tok_s': round(t['predicted_per_second'], 3),
            'prefill_tok_s': round(t['prompt_per_second'], 3)}

    api.idle()
    peak = queued = 0
    with ThreadPoolExecutor(max_workers=streams) as pool:
        jobs = [pool.submit(ask, prompt) for prompt in SPEED[:streams]]
        while not all(job.done() for job in jobs):
            active, waiting = api.occupancy()
            peak, queued = max(peak, active), max(queued, waiting)
            time.sleep(.2)
        rows = [job.result() for job in jobs]
    api.idle()
    need(peak == streams and queued == 0, 'Missing occupancy or deferred speed sample')
    wall = max(x[2] for x in rows) - min(x[0] for x in rows)
    report = {'peak': peak, 'max_deferred': queued, 'rows': [x[-1] for x in rows],
              'combined_wall_tok_s': round(128 * streams / wall, 3)}
    if streams == 2:
        overlap = min(x[2] for x in rows) - max(x[1] for x in rows)
        need(overlap > 0, 'No overlapping generation')
        report['overlap_s'] = round(overlap, 3)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('endpoint', choices=('loopback', 'lan'))
    p.add_argument('--long', action='store_true', help='Also check two longer cold retrieval prompts')
    p.add_argument('--speed', action='store_true', help='Compare uncached 128-token solo and paired output')
    args = p.parse_args()
    api = Hy41(LAN, 8080) if args.endpoint == 'lan' else Hy41(LOOP, 18080)
    api.model(1048576, 2)
    api.idle()
    report = {'endpoint': args.endpoint, 'model': api.model_id, 'slots': 2, 'context_per_slot': 1048576,
              'features': features(api), 'dual': dual(api, 0)}
    if args.speed:
        report['speed'] = {'solo': speed(api, 1), 'paired': speed(api, 2)}
    if args.long:
        print('Short checks passed: ' + json.dumps(report, allow_nan=False), file=sys.stderr, flush=True)
        report['retrieval'] = dual(api, 640)
    api.idle()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
