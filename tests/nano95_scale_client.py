#!/usr/bin/env python3
"""Bounded Nano95 capacity/MTP comparisons. Actual input is measured separately from configured capacity."""
import argparse
import json
import re

from nano95_live_client import png, response
from nano95_tune_client import API, LAN, LOOP, cold, features, need, speed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True, choices=('compare', 'features', 'over256k', 'lan-smoke'))
    p.add_argument('--context', required=True, type=int, choices=(131072, 262144, 524288, 1048576))
    p.add_argument('--proposals', required=True, type=int, choices=(0, 3))
    p.add_argument('--lan', action='store_true')
    args = p.parse_args()
    need(args.lan == (args.mode == 'lan-smoke') and (not args.lan or (args.context == 131072 and args.proposals == 0)),
         'Only a short restored-serving smoke may use LAN; comparisons stay loopback-only')
    need(args.proposals == 0 or args.context == 262144, 'The MTP3 check keeps the measured 256K F16 context')
    need(args.mode != 'over256k' or (args.context in (524288, 1048576) and args.proposals == 0),
         'Deeper check is one large slot with no MTP, never a near-1M request')
    api = API(LAN, 8080) if args.lan else API(LOOP, 18080)
    api.model(args.context, 2)
    if args.mode == 'compare':
        out = {'cold41k': cold(api, 'cold41k', args.context), 'speed': speed(api, 2, args.proposals)}
    elif args.mode == 'features':
        out = {'features': features(api)}
    elif args.mode == 'lan-smoke':
        x = api.chat('Calculate 9 times 7. Return only the integer answer, without punctuation.', cap=128,
                     stream=True, reasoning_effort='low')
        need(x['content'].strip().strip('` .') == '63' and x['reasoning'].strip() and x['finish'] == 'stop',
             'Restored LAN text or separate reasoning did not pass')
        image = {'type': 'image_url', 'image_url': {'url': png('red', 'blue')}}
        question = {'type': 'text', 'text': 'What are the two solid colors in this image from left to right? Output only the two color words in order.'}
        m, finish = response(api.chat([{'role': 'user', 'content': [question, image]}], cap=160, reasoning_effort='low'))
        need(finish == 'stop' and re.findall(r'\b(red|blue)\b', m['content'].lower()) == ['red', 'blue'],
             'Restored LAN Pixtral image control did not pass')
        out = {'lan_smoke': {'text': '63', 'stream_done': True, 'parsed_reasoning': True,
                             'vision': ['red', 'blue'], 'key_free': True}}
    else:
        out = {'over256k': cold(api, 'over256k', args.context)}
    print(json.dumps(out, indent=2), flush=True)
    need(all(row.get('pass', True) for row in out.values()), 'Cold sparse-attention retrieval did not pass')


if __name__ == '__main__':
    main()
