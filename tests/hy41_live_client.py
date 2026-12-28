"""Bounded, key-free probes of a separately verified idle Hive endpoint. No lifecycle controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import secrets
import sys
import threading
import time

from nano95_live_client import API, LAN, LOOP, http_controls, need, png, response


class Hy41(API):
    model_id = 'hy4.1-flash-unbound-q3_k_m'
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


def features(api):
    checks = http_controls(api)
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
    deadline = 750 if lines else 120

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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('endpoint', choices=('loopback', 'lan'))
    p.add_argument('--long', action='store_true', help='Also check two longer cold retrieval prompts')
    args = p.parse_args()
    api = Hy41(LAN, 8080) if args.endpoint == 'lan' else Hy41(LOOP, 18080)
    api.model(1048576, 2)
    api.idle()
    report = {'endpoint': args.endpoint, 'model': api.model_id, 'slots': 2, 'context_per_slot': 1048576,
              'features': features(api), 'dual': dual(api, 0)}
    if args.long:
        print('Short checks passed: ' + json.dumps(report, allow_nan=False), file=sys.stderr, flush=True)
        report['retrieval'] = dual(api, 640)
    api.idle()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
