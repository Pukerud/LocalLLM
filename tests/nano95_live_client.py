#!/usr/bin/env python3
"""Bounded key-free checks for an already-authorized NemoChonk process. Never starts/stops it."""
import argparse
import base64
import concurrent.futures
import gzip
import http.client
import json
import re
import secrets
import statistics
import struct
import time
import zlib

MODEL = 'nemochonk-nano-95b-heretic-mxfp4'
LAN = '192.168.1.69'
LOOP = '127.0.0.1'


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


class API:
    model_id = MODEL
    vocab_size = 262144

    def __init__(self, host, port):
        need((host, port) in ((LOOP, 18080), (LAN, 8080)), 'Not a fixed NemoChonk qualification endpoint')
        self.host, self.port = host, port

    def open(self, path, data=None, headers=None, *, timeout=90):
        cx = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        body = None if data is None else json.dumps(data, separators=(',', ':'))
        try:
            cx.request('GET' if body is None else 'POST', path, body=body, headers={
                'Content-Type': 'application/json', 'Connection': 'close', **(headers or {})})
            return cx, cx.getresponse()
        except BaseException:
            cx.close()
            raise

    def read(self, path, data=None, headers=None, *, status=200, timeout=20):
        cx, response = self.open(path, data, headers, timeout=timeout)
        try:
            need(response.status == status, f'{path}: HTTP {response.status}, expected {status}')
            out = response.read(8 * 1024 * 1024 + 1)
            need(len(out) <= 8 * 1024 * 1024, 'Unexpected response size')
            return out
        finally:
            cx.close()

    def obj(self, path, data=None, *, timeout=20):
        return json.loads(self.read(path, data, timeout=timeout))

    def model(self, context, slots):
        need(self.obj('/health', timeout=4).get('status') == 'ok', 'Server not ready')
        [model] = self.obj('/v1/models', timeout=4)['data']
        props = self.obj('/props', timeout=4)
        need(model['id'] == self.model_id and model['meta']['n_ctx'] == context and
             model['meta']['n_ctx_train'] == 1048576 and model['meta']['n_vocab'] == self.vocab_size and
             props['model_alias'] == self.model_id and props['total_slots'] == slots and
             props['default_generation_settings']['n_ctx'] == context and props['modalities']['vision'] is True and
             props.get('endpoint_props') is False and props.get('cors_proxy_enabled') is False,
             'Wrong model/context/slots/vision or public mutation enabled')
        return model

    def chat(self, messages, *, cap=128, stream=False, deadline=95, on_content=None, on_delta=None, **extra):
        # Observers receive only timestamps, never text. A model delta can
        # contain reasoning, whereas a visible content delta cannot.
        need(all(cb is None or (stream and callable(cb)) for cb in (on_content, on_delta)),
             'Expected streaming clock observer')
        if isinstance(messages, str):
            messages = [{'role': 'user', 'content': messages}]
        data = {'model': self.model_id, 'messages': messages, 'temperature': 0, 'seed': 921,
                'max_tokens': cap, 'cache_prompt': False, 'stream': stream, **extra}
        if not stream:
            return self.obj('/v1/chat/completions', data, timeout=90)
        data['stream_options'] = {'include_usage': True}
        start = time.monotonic()
        cx, r = self.open('/v1/chat/completions', data, timeout=deadline)
        first = finish = usage = timings = None
        content, reasoning = [], []
        complete = False
        try:
            need(r.status == 200 and 'text/event-stream' in r.getheader('Content-Type', ''), f'SSE refused: {r.status}')
            for _ in range(12000):
                ln = r.readline(1024 * 1024)
                need(time.monotonic() - start < deadline, 'SSE deadline')
                if not ln:
                    break
                if not ln.startswith(b'data:'):
                    continue
                val = ln[5:].strip()
                if val == b'[DONE]':
                    complete = True
                    break
                obj = json.loads(val)
                need('error' not in obj and obj.get('model') in (None, self.model_id), 'SSE failed or wrong model')
                usage = obj.get('usage') or usage
                timings = obj.get('timings') or timings
                for choice in obj.get('choices', []):
                    delta = choice['delta']
                    content.append(delta.get('content') or '')
                    reasoning.append(delta.get('reasoning_content') or '')
                    if content[-1] or reasoning[-1]:
                        if first is None:
                            first = time.monotonic() - start
                        if on_delta is not None:
                            on_delta(time.monotonic())
                    if content[-1] and on_content is not None:
                        on_content(time.monotonic())
                    finish = choice.get('finish_reason') or finish
        finally:
            cx.close()
        need(complete and finish in ('stop', 'length') and usage and timings and first is not None,
             'Incomplete stream or native metrics missing')
        return {'content': ''.join(content), 'reasoning': ''.join(reasoning), 'finish': finish,
                'usage': usage, 'timings': timings, 'ttft_s': first, 'wall_s': time.monotonic() - start}


def png(left, right):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    w, h = 224, 112
    rgb = {'red': b'\xf8\x11\x15', 'blue': b'\x11\x1b\xf8'}
    rows = (b'\0' + rgb[left] * (w // 2) + rgb[right] * (w // 2)) * h
    img = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) +
           chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))
    return 'data:image/png;base64,' + base64.b64encode(img).decode()


def response(obj, model_id=MODEL):
    [item] = obj['choices']
    need(obj['model'] == model_id and item['finish_reason'] in ('stop', 'tool_calls'), 'Unexpected completion finish/model')
    return item['message'], item['finish_reason']


def http_controls(api):
    origin = f'http://{api.host}:{api.port}'
    body = api.read('/', headers={'Accept-Encoding': 'gzip', 'Origin': origin})
    if body.startswith(b'\x1f\x8b'):
        body = gzip.decompress(body)
    need(len(body) <= 262144 and b'<html' in body.lower() and b'llama' in body.lower(), 'Embedded Llama Chat missing')
    api.read('/health', headers={'Origin': 'https://not-the-local-origin.invalid'}, status=403)
    if api.host == LOOP:
        # In this pinned upstream the Host-only DNS-rebinding check applies to loopback, not LAN.
        api.read('/health', headers={'Host': 'not-the-local-host.invalid'}, status=403)
        return {'ui_http': True, 'host_origin_rejected': True}
    return {'ui_http': True, 'foreign_origin_rejected': True}


def features(api, *, effort='high', budget=256, tool_budget=192):
    http_checks = http_controls(api)
    s = api.chat('Calculate 9 times 7. Return only the integer answer, without punctuation.', cap=budget, stream=True,
                 **({'reasoning_effort': effort} if effort else {}))
    need(s['content'].strip().strip('` .') == '63' and s['reasoning'].strip() and s['finish'] == 'stop' and
         not any(t in s['content'] for t in ('[THINK]', '[/THINK]', '[TOOL_CALLS]', '<|message|>', '<|eom|>', '<|start|>')), 'Text/reasoning separation failed')
    seen = []
    for left, right in (('red', 'blue'), ('blue', 'red')):
        v, why = response(api.chat([{'role': 'user', 'content': [
            {'type': 'text', 'text': 'What are the two solid colors in this image from left to right? Output only the two color words in order.'},
            {'type': 'image_url', 'image_url': {'url': png(left, right)}}]}], cap=budget, reasoning_effort='low'), api.model_id)
        words = re.findall(r'\b(red|blue)\b', v['content'].lower())
        need(words == [left, right] and why == 'stop', 'Ordered vision control failed')
        seen.append(words)
    messages = [{'role': 'user', 'content': 'Use lookup_label with city Rome. When it returns, print only the code from the tool.'}]
    tools = [{'type': 'function', 'function': {'name': 'lookup_label', 'description': 'Look up one city label',
              'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city'],
                             'additionalProperties': False}}}]
    message, finish = response(api.chat(messages, cap=tool_budget, tools=tools, tool_choice='required', reasoning_effort='low'), api.model_id)
    [call] = message['tool_calls']
    need(finish == 'tool_calls' and call['type'] == 'function' and call['function']['name'] == 'lookup_label' and
         json.loads(call['function']['arguments']) == {'city': 'Rome'} and call.get('id'), 'Allowlisted tool call mismatch')
    messages += [message, {'role': 'tool', 'tool_call_id': call['id'], 'name': 'lookup_label', 'content': '{"code":"LARK-4827"}'}]
    ret, finish = response(api.chat(messages, cap=tool_budget, tools=tools, tool_choice='none', reasoning_effort='low'), api.model_id)
    need(ret['content'].strip().strip('` .') == 'LARK-4827' and finish == 'stop', 'Tool-result roundtrip failed')
    return {'text': '63', 'parsed_reasoning': True, 'ordered_vision': seen, 'typed_tool_roundtrip': True, **http_checks}


def retrieval(api, blocks, min_prompt):
    nonce = secrets.token_hex(4)
    positions = (blocks // 25, blocks // 3, blocks * 2 // 3, blocks - blocks // 25)
    keys = [f'R-{nonce}-{k}' for k in 'ABCD']
    codes = [str(100000 + secrets.randbelow(900000)) for _ in keys]
    need(len(set(codes)) == 4, 'Non-unique test labels; no request sent')
    table = dict(zip(positions, zip(keys, codes)))
    prompt = ['Read this catalog. Key-value records marked VERIFIED are authoritative. Do not summarize.']
    for i in range(blocks):
        if i in table:
            key, code = table[i]
            prompt.append(f'VERIFIED register entry: key {key}; exact inventory code {code}.')
        prompt.append(f'Archive row {i:05d}: a storage receipt lists wood shelves and ordinary markers, without a verified inventory code.')
    prompt.append('Return the four exact inventory codes for these keys in order, one line with just the four codes separated by spaces: ' + ', '.join(keys))
    s = api.chat('\n'.join(prompt), cap=256, stream=True, reasoning_effort='low', deadline=180)
    t = s['timings']
    n = s['usage']['prompt_tokens']
    expected = ' '.join(codes)
    actual = s['content'].strip().strip('` .')
    out = {'pass': actual == expected and s['finish'] == 'stop', 'complete': s['finish'],
           'matches': sum(a == b for a, b in zip(re.findall(r'\d{6}', actual), codes)),
           'input': n, 'cache': t['cache_n'], 'output': s['usage']['completion_tokens'],
           'wall_s': s['wall_s'], 'ttft_s': s['ttft_s'], 'prefill_tok_s': t['prompt_per_second']}
    need(n >= min_prompt and t['cache_n'] == 0 and t['prompt_n'] == n, f'Not a fully cold retrieval at or above {min_prompt} tokens: {out}')
    return out


SPEED = (
    'Write a detailed field guide to maintaining a public reading garden through four seasons. Use numbered sections with examples.',
    'Write a detailed tutorial on designing a small greenhouse controller with ordinary temperature and humidity sensors. Use numbered sections with examples.',
    'Write a detailed historical vignette about an observatory team cataloging stars, including dialog and concrete details.',
)


def speed(api, slots, proposals):
    def shot(prompt):
        s = api.chat(prompt, cap=256, stream=True, ignore_eos=True, reasoning_effort='low')
        t = s['timings']
        need(t['cache_n'] == 0 and t['predicted_n'] == s['usage']['completion_tokens'] == 256 and s['finish'] == 'length',
             'Matched speed sample did not complete its cold 256-token budget')
        n, a = t.get('draft_n', 0), t.get('draft_n_accepted', 0)
        need((proposals > 0 and 0 < a <= n) or (not proposals and a == n == 0), 'Expected native draft acceptance missing/wrong')
        return {'p': s['usage']['prompt_tokens'], 'n': 256, 'decode_tok_s': t['predicted_per_second'],
                'accepted': a, 'drafted': n, 'ttft_s': s['ttft_s'], 'wall_s': s['wall_s']}
    solo = [shot(t) for t in SPEED]
    pairs = []
    if slots == 2:
        for i in range(2):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                start = time.monotonic()
                rows = list(pool.map(shot, (SPEED[i], SPEED[i + 1])))
                wall = time.monotonic() - start
            pairs.append({'combined_tok_s': 512 / wall, 'wall_s': wall, 'rows': rows})
    return {'solo': solo, 'median_decode_tok_s': statistics.median(s['decode_tok_s'] for s in solo),
            'median_wall_s': statistics.median(s['wall_s'] for s in solo), 'pairs': pairs}


def paired_smoke(api):
    """Prove observed native occupancy as well as two finished cold streams; not a speed claim."""
    n = 128

    def work(prompt):
        s = api.chat(prompt, cap=n, stream=True, deadline=16, ignore_eos=True, reasoning_effort='low')
        t = s['timings']
        need(s['usage']['completion_tokens'] == t['predicted_n'] == n and s['finish'] == 'length' and
             t['cache_n'] == t.get('draft_n', 0) == 0, 'Paired no-draft stream did not complete its cold budget')
        return True

    until = time.monotonic() + 16
    peak = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(work, prompt) for prompt in SPEED[:2]]
        while not all(j.done() for j in jobs) and time.monotonic() < until:
            metrics = api.read('/metrics', timeout=3).decode('ascii')
            [processing] = re.findall(r'^llamacpp:requests_processing\s+([0-9]+)\s*$', metrics, re.M)
            peak = max(peak, int(processing))
            time.sleep(.05)
        need(all(j.result(timeout=4) for j in jobs) and peak == 2, 'Two simultaneous native slots were not observed')
    return {'peak_processing': peak, 'complete_sse': len(jobs), 'tokens_per_stream': n}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('features', 'bench', 'long', 'lan'), required=True)
    p.add_argument('--slots', type=int, choices=(1, 2), required=True)
    p.add_argument('--context', type=int, choices=(65536, 131072, 262144, 524288), required=True)
    p.add_argument('--proposals', type=int, choices=(0, 1, 3), required=True)
    args = p.parse_args()
    need(args.mode != 'lan' or (args.context in (131072, 524288) and args.slots == 2 and args.proposals == 0),
         'Normal LAN smoke requires an exact reviewed two-slot no-draft context')
    api = API(LAN, 8080) if args.mode == 'lan' else API(LOOP, 18080)
    api.model(args.context, args.slots)
    if args.mode in ('features', 'lan'):
        out = {'features': features(api), 'retrieval': [retrieval(api, 170, 3000)]}
        if args.mode == 'lan':
            out['paired'] = paired_smoke(api)
    elif args.mode == 'long':
        out = {'retrieval': [retrieval(api, 900, 18000), retrieval(api, 1860, 38000)]}
    else:
        out = speed(api, args.slots, args.proposals)
    print(json.dumps(out, indent=2), flush=True)
    need(all(r['pass'] for r in out.get('retrieval', [])), 'Sparse-context retrieval did not return all four ordered codes')


if __name__ == '__main__':
    main()
