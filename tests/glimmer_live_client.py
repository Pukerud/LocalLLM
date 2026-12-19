"""Bounded UID1000 client for an already owned Glimmer endpoint. Never select or stop a model."""
import argparse
import json
import os
import re
import statistics

from nano95_live_client import API, LAN, LOOP, SPEED, features, need
from nano95_tune_client import corpus

CTX = 1048576
PROMPTS = (
    SPEED[0],
    'In Python, implement a streaming CSV report grouped by day with a command line interface. Include unit tests.',
    'Explain why the seasons differ between hemispheres. Include a detailed month-by-month guide for students.',
)


class GlimmerAPI(API):
    model_id = 'muse-glimmer-1.5-30b-uncensored'
    vocab_size = 202048

    def defaults(self, *, slots=2):
        self.model(CTX, slots)
        messages = [{'role': 'user', 'content': 'Reply with 63.'}]
        strengths = {}
        for k, v in ((None, 512), ('low', 8), ('medium', 32), ('high', 256), ('xhigh', 512)):
            body = {'messages': messages}
            if k:
                body['reasoning_effort'] = k
            rendered = self.obj('/apply-template', body)['prompt']
            need(re.findall(r'Reasoning strength: (\d+)\.', rendered) == [str(v)], f'Incorrect effort: {k}')
            strengths[k or 'default'] = v
        return strengths


def timed_set(api, drafts, prompts, *, temperature, seed):
    """One fixed-length, cold stream per prompt. Do not retain answer or reasoning text."""
    rows = []
    for prompt in prompts:
        r = api.chat(prompt, cap=256, stream=True, temperature=temperature, seed=seed, ignore_eos=True)
        t = r['timings']
        n, a = t.get('draft_n', 0), t.get('draft_n_accepted', 0)
        need(t['predicted_n'] == r['usage']['completion_tokens'] == 256 and r['finish'] == 'length' and
             t['cache_n'] == 0 and t['prompt_n'] == r['usage']['prompt_tokens'], 'Unmatched speed sample')
        need((0 < a <= n <= drafts * 256) if drafts else (a == n == 0), 'Unexpected native speculative decoding counters')
        rows.append({'input': t['prompt_n'], 'output': 256, 'ttft_s': r['ttft_s'], 'wall_s': r['wall_s'],
                     'decode_tok_s': t['predicted_per_second'], 'accepted': a, 'drafted': n})
    return {'rows': rows, 'median_tok_s': statistics.median(r['decode_tok_s'] for r in rows),
            'median_wall_s': statistics.median(r['wall_s'] for r in rows)}


def speed(api, drafts):
    """Keep the original six-stream baseline comparable across target quantizations."""
    return {kind: timed_set(api, drafts, PROMPTS, temperature=temp, seed=528)
            for kind, temp in (('greedy', 0), ('sampled', 1))}


# Different tasks and seed from the original comparison. Never use these to pick a draft length.
HOLDOUT = (
    'A shop cuts 3-metre rolls into 35 cm and 55 cm lengths. Find the minimum waste for 32 of each. Explain your proof.',
    'Implement an LRU cache in Rust using standard library types. Give edge cases, tradeoffs and tests.',
    'Write a story in which two cartographers disagree about the location of a bridge. Give each a distinct voice.',
)


def retrieval(api, *, long):
    text, codes, *_ = corpus('cold41k')
    if not long:
        # Same four unique records at four depths; retain every eighth filler row.
        text = '\n'.join(s for i, s in enumerate(text.splitlines()) if not s.startswith('Archive row ') or not i % 8)
    raw = len(api.obj('/tokenize', {'content': text, 'add_special': False, 'parse_special': False})['tokens'])
    low, high = (35000, 57000) if long else (4000, 8000)
    need(low <= raw <= high and raw + 2048 < CTX, f'Payload outside the pre-count range: {raw}')
    r = api.chat(text, stream=True, cap=768, deadline=175)
    t, n = r['timings'], r['usage']['prompt_tokens']
    need(0 <= n - raw <= 512 and n == t['prompt_n'] and t['cache_n'] == 0, 'Not a cold, intact prompt')
    need(r['finish'] == 'stop' and re.findall(r'\b\d{6}\b', r['content']) == codes, 'Four ordered records not recovered')
    return {'input': n, 'output': r['usage']['completion_tokens'], 'cache': t['cache_n'], 'correct': 4,
            'ttft_s': r['ttft_s'], 'wall_s': r['wall_s'], 'prefill_tok_s': t['prompt_per_second'],
            'decode_tok_s': t['predicted_per_second']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('features', 'speed', 'holdout', 'long', 'lan'))
    p.add_argument('--drafts', type=int, choices=(0, 3, 5, 7, 11, 15), default=0)
    a = p.parse_args()
    need(os.geteuid() == 1000, 'Run as the unprivileged inference user')
    api = GlimmerAPI(LAN, 8080) if a.mode == 'lan' else GlimmerAPI(LOOP, 18080)
    result = {'effort': api.defaults()}
    if a.mode in ('features', 'lan'):
        result['features'] = features(api, effort=None, budget=768, tool_budget=512)
        result['cold'] = retrieval(api, long=False)
    if a.mode == 'speed':
        result['speed'] = speed(api, a.drafts)
    if a.mode == 'holdout':
        result['holdout'] = timed_set(api, a.drafts, HOLDOUT, temperature=1, seed=19083)
    if a.mode == 'long':
        result['cold'] = retrieval(api, long=True)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
