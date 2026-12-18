#!/usr/bin/env python3
"""Fixed Nano95 decode, prefill and retrieval probes. Clients only; no model lifecycle."""
import argparse
import json
import re

from nano95_live_client import API, LAN, LOOP, features, need, speed

CTX128, CTX256 = 131072, 262144
# Keep exact identical 41K prompt bytes on every arm, not random nonces of variable token length.
FIXTURES = {
    'cold41k': (1860, 40000, 42500, 100),
    'over128k': (6688, 143000, 153000, 260),
    'near256k': (11136, 240000, 250000, 420),
    'over256k': (14032, 303000, 316000, 530),
}


def corpus(mode):
    rows, low, high, deadline = FIXTURES[mode]
    # Use distinct deterministic keys/codes at four prompt depths; none appear in filler.
    keys = ['NEBULA-K7', 'LARK-T3', 'BIRCH-Z9', 'COVE-V2']
    codes = ['732618', '519064', '681357', '908243']
    positions = (rows // 25, rows // 3, rows * 2 // 3, rows - rows // 25)
    table = dict(zip(positions, zip(keys, codes)))
    text = ['Read this catalog. Key-value records marked VERIFIED are authoritative. Do not summarize.']
    for i in range(rows):
        if i in table:
            key, code = table[i]
            text.append(f'VERIFIED register entry: key {key}; exact inventory code {code}.')
        text.append(f'Archive row {i:05d}: a storage receipt lists wood shelves and ordinary markers, without a verified inventory code.')
    text.append('Return the four exact inventory codes for these keys in order, one line with just the four codes separated by spaces: ' + ', '.join(keys))
    return '\n'.join(text), codes, low, high, deadline


def cold(api, mode, context):
    prompt, codes, low, high, deadline = corpus(mode)
    # Count with the actual server's vocabulary before submitting a long prompt. There is a full
    # 1K-position fit reserve for the small chat wrapper plus the bounded decode. No hidden truncation.
    n_raw = len(api.obj('/tokenize', {'content': prompt, 'add_special': False, 'parse_special': False}, timeout=20)['tokens'])
    need(low <= n_raw <= high and n_raw + 1024 <= context, f'Fixture pre-count outside the bounded range: {n_raw}')
    a = api.chat(prompt, cap=192, stream=True, reasoning_effort='low', deadline=deadline)
    t, n = a['timings'], a['usage']['prompt_tokens']
    actual = a['content'].strip().strip('` .')
    result = {'pass': actual == ' '.join(codes) and a['finish'] == 'stop',
              'matches': sum(x == y for x, y in zip(re.findall(r'\b\d{6}\b', actual), codes)),
              'finish': a['finish'], 'input': n, 'payload_tokens': n_raw, 'cache': t['cache_n'],
              'output': a['usage']['completion_tokens'], 'wall_s': a['wall_s'], 'ttft_s': a['ttft_s'],
              'prefill_tok_s': t['prompt_per_second'], 'decode_tok_s': t['predicted_per_second']}
    need(low <= n <= high and 0 <= n - n_raw <= 64 and n + 192 <= context and t['cache_n'] == 0 and t['prompt_n'] == n,
         f'Unexpected length, truncation or cache reuse: {result}')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True, choices=('compare', 'over128k', 'near256k', 'features'))
    p.add_argument('--context', required=True, type=int, choices=(CTX128, CTX256))
    p.add_argument('--lan', action='store_true')
    args = p.parse_args()
    need(not args.lan or (args.context == CTX128 and args.mode == 'compare'),
         'Only the 128K reference comparison may use LAN; extended retrieval and loopback boundary checks may not')
    need(args.context == CTX256 or args.mode not in ('over128k', 'near256k'), 'Large fixture needs 256K per slot')
    api = API(LAN, 8080) if args.lan else API(LOOP, 18080)
    api.model(args.context, 2)
    if args.mode == 'compare':
        out = {'cold41k': cold(api, 'cold41k', args.context), 'speed': speed(api, 2, 0)}
    elif args.mode == 'features':
        out = {'features': features(api)}
    else:
        out = {args.mode: cold(api, args.mode, args.context)}
    print(json.dumps(out, indent=2), flush=True)
    need(all(row.get('pass', True) for row in out.values()), 'The exact four-way sparse-context fixture did not pass')


if __name__ == '__main__':
    main()
