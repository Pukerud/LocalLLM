"""Import-only, loopback-only qualification steps for an externally supervised GSQ trial.

Never execute generated code, persist prompts, or return completions or reasoning.
The real client runs as UID1000 under a separate foreground resource guard.
"""
from concurrent.futures import ThreadPoolExecutor, wait
import base64
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
import traceback

from hy41_strata_bench import TrialAPI, handoff, series, lookup_prompt
from llama_balance_client import correct, tasks
from nano95_live_client import need, png, SPEED

MODES = handoff.MODES


def label(code, circle):
    """Use printed numerals as in the LAN test, not enlarged 5x7 pixel art."""
    from io import BytesIO
    from PIL import Image, ImageDraw, ImageFont
    need(re.fullmatch('[0-9]{5}', code), 'Expected a five-digit challenge')
    im = Image.new('RGB', (448, 336), 'white')
    draw = ImageDraw.Draw(im)
    if circle:
        draw.ellipse((122, 18, 326, 222), fill=(240, 8, 18))
    else:
        draw.polygon([(224, 20), (101, 225), (347, 225)], fill=(5, 147, 34))
    # Embedded in the already pinned private Pillow wheel. No host font lookup.
    draw.text((224, 278), code, font=ImageFont.load_default(size=88), anchor='mm', fill='black', stroke_width=1)
    buf = BytesIO()
    im.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


class LabelMismatch(RuntimeError):
    def __init__(self, verdicts):
        super().__init__('Image answer mismatch')
        self.verdicts = verdicts


def label_verdict(text, expected, code, peer, slot):
    """Keep the original exact, single digit run rule. All other classes fail."""
    digits = re.findall(r'\d+', text)
    kind = handoff.Digits
    if digits == [code]:
        status = kind.EXACT
    elif not digits:
        status = kind.MISSING
    elif digits == [peer]:
        status = kind.PEER
    elif len(digits) == 1:
        status = kind.OTHER_FIVE if len(digits[0]) == 5 else kind.OTHER_LENGTH
    elif ''.join(digits) == code:
        status = kind.SPLIT
    elif code in digits:
        status = kind.EXTRA
    else:
        status = kind.MULTIPLE
    return [slot, *(word in text.lower() for word in expected), int(status)]


def check_labels(result):
    # Only reach here after both requests finished, including checks of actual
    # stop, sampler, cold accounting, occupancy and distinct slots. Preserve
    # request order (triangle, circle) regardless of completion or slot order.
    verdicts = [row.pop('ocr') for row in result['rows']]
    if not handoff.labels_match(verdicts):
        raise LabelMismatch(verdicts)
    return result


def image(url, question):
    return [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url}},
                                         {'type': 'text', 'text': question}]}]


def validate(r, check, *, high=False, minimum=1, finish='stop', sampled=False):
    t, usage = r['timings'], r['usage']
    g = t['gsq']
    need(r['finish'] == finish and g['finish'] == finish and bool(r['reasoning'].strip()) == high and
         bool(r['content'].strip()) and check(r['content'].strip()) and g['slot'] in (0, 1) and
         t['cache_n'] == 0 and g['cold'] == 1 and g['greedy921'] == int(not sampled) and
         g['ignore_eos'] == int(finish == 'length') and
         t['prompt_n'] == usage['prompt_tokens'] >= minimum and
         t['predicted_n'] == g['emissions'] == usage['completion_tokens'] > 0,
         'Answer, reasoning, stream or uncached accounting differs')
    return {'input': t['prompt_n'], 'output': t['predicted_n'], 'slot': g['slot'], 'high': high,
            'ttft_s': round(r['ttft_s'], 4), 'wall_s': round(r['wall_s'], 4),
            'gap_ms': g['gap_ms'], 'overlap_steps': g['overlap_steps']}


def high_answer(api):
    """A real stop and checked visible result, separate from fixed 128-emission timing."""
    visible = []
    begin = time.monotonic()
    reply = api.chat('What is 9 times 7? Give only the integer.', cap=384, stream=True,
                     chat_template_kwargs={'reasoning_effort': 'high'}, temperature=.9, top_p=1., top_k=-1,
                     on_content=visible.append)
    end = time.monotonic()
    row = validate(reply, lambda text: text.strip('` .') == '63', high=True, sampled=True)
    usage = reply['usage']
    count = usage['completion_tokens_details']['reasoning_tokens']
    ms = reply['timings']['gsq']['interval_ms']
    need(visible and begin < visible[0] < end and usage['prompt_tokens_details']['cached_tokens'] == 0 and
         type(count) is int and 0 < count < row['output'] <= 384 and not row['overlap_steps'] and
         0 < row['gap_ms'] <= ms <= reply['wall_s'] * 1000 + 1, 'missing sampled High answer')
    row.update(reasoning_tokens=count, visible_s=visible[0]-begin, elapsed_s=end-begin,
               interval_ms=ms, decode_tok_s=round((row['output'] - 1) * 1000 / ms, 3))
    return row


def exercise(mode, guard, *, chunk=32):
    need(mode in MODES and callable(guard), 'Unknown trial probe')
    if mode in handoff.BENCH_MODES:
        return series(mode, guard, chunk=chunk)
    api = TrialAPI(chunk)
    def check(idle):
        state = guard(idle)
        handoff.bounds(state['ram_mib'], state['vram_free_mib'], state['temp_c'], state['disk_bytes'])
    def run(*actions):
        check(True)
        api.idle()
        gate = threading.Barrier(len(actions), timeout=5)
        def one(call):
            gate.wait()
            return call()
        peak = 0
        with ThreadPoolExecutor(len(actions)) as pool:
            jobs = [pool.submit(one, action) for action in actions]
            while wait(jobs, timeout=.12).not_done:
                check(False)
                busy, pending = api.occupancy()
                need(busy <= len(jobs) and not pending, 'Unexpected queue or additional user')
                peak = max(peak, busy)
            rows = [job.result() for job in jobs]
        check(True)
        api.idle()
        if len(rows) == 2 and mode != 'cancel':
            need({r['slot'] for r in rows} == {0, 1}, 'Requests were serialized')
        return {'peak': peak, 'rows': rows}
    def off(prompt, test, minimum=1):
        return lambda: validate(api.fast(prompt, stream=True, deadline=210, cap=128), test, minimum=minimum)
    def essay():
        r = api.fast(SPEED[0], cap=128, stream=True, ignore_eos=True, deadline=180)
        need(r['usage']['completion_tokens'] == 128, 'Missing emissions')
        return validate(r, lambda text: bool(text), finish='length')
    check(True)
    api.idle()
    if mode == 'controls':
        need(b'<html' in api.read('/').lower() and len(api.read('/web/tokens.css')) > 100 and
             [m['id'] for m in api.obj('/v1/models')['data']] == [api.model_id], 'Wrong UI or model')
        api.read('/health', headers={'Host': 'foreign.invalid'}, status=403)
        api.read('/health', headers={'Origin': 'https://foreign.invalid'}, status=403)
        direct = run(lambda: validate(api.chat('What is 17 times 13? Give only the integer.', cap=32, stream=True,
                                                chat_template_kwargs={'enable_thinking': False}),
                                      lambda text: text.strip('` .') == '221'))
        high = run(lambda: validate(api.chat('What is 9 times 7? Give only the integer.', cap=384, stream=True),
                                    lambda text: text.strip('` .') == '63', high=True))
        return {'ui_host_origin': True, 'off': direct, 'default': high,
                'sampled_high': run(lambda: high_answer(api))}
    if mode == 'reasoning':
        by_name = {n: (q, a) for n, q, a in tasks()}
        def ask(name):
            q, expected = by_name[name]
            r = api.chat(q + ' Output only the requested valid JSON value. No markdown or explanation.',
                         reasoning_effort='high', stream=True, cap=768, deadline=80)
            return validate(r, lambda text: correct(text, expected), high=True)
        return {n: run(lambda: ask(n)) for n in ('transfer', 'python_alias', 'sql_null')}
    if mode == 'vision':
        codes = [str(start + secrets.randbelow(30000)) for start in (10000, 60000)]
        def test(circle):
            code = codes[int(circle)]
            expected = ('red', 'circle') if circle else ('green', 'triangle')
            question = 'Identify the filled shape, its color and the digits printed below it. Output only the color, shape and number in English.'
            prompt = image(label(code, circle), question)
            def read_label():
                reply = api.fast(prompt, stream=True, deadline=210, cap=128)
                row = validate(reply, bool, minimum=100)
                row['ocr'] = label_verdict(reply['content'].strip(), expected, code, codes[int(not circle)], row['slot'])
                return row
            return read_label
        result = run(test(False), test(True))
        need(result['peak'] == 2, 'Missing simultaneous vision activity')
        return check_labels(result)
    if mode == 'mixed':
        q = 'Name the two solid colors from left to right. Return only two English color words.'
        return run(essay, off(image(png('blue', 'red'), q), lambda t: re.findall(r'\b(blue|red)\b', t.lower()) == ['blue', 'red']))
    if mode in ('retrieval', 'competing'):
        def retrieve(i):
            code = str(i * 10000000 + secrets.randbelow(10000000))
            return off(lookup_prompt(code), lambda text: re.findall(r'\d+', text) == [code] * 6, 7000)
        result = run(retrieve(3) if mode == 'retrieval' else essay, retrieve(7))
        need(result['peak'] == 2, 'Dual ingestion was not observed')
        if mode == 'retrieval':
            need(min(r['overlap_steps'] for r in result['rows']) > 0, 'No paired retrieval decode overlap')
        return result
    def disconnect():
        data = dict(model=api.model_id, stream=True, max_tokens=256, cache_prompt=False, temperature=0, seed=921,
                    ignore_eos=True, messages=[{'role': 'user', 'content': SPEED[1]}], reasoning_effort='no_think')
        cx, response = api.open('/v1/chat/completions', data, timeout=15)
        try:
            need(response.status == 200, 'No cancellation stream')
            seen = 0
            for _ in range(40):
                line = response.readline(65536)
                if line.startswith(b'data:') and any(x.get('delta', {}).get('content')
                                                      for x in json.loads(line[5:]).get('choices', [])):
                    seen += 1
                    if seen == 8:
                        return {'disconnected': True}
            raise RuntimeError('Never received cancellable output')
        finally:
            response.close()
            cx.close()
    result = run(essay, disconnect)
    need(result['rows'][0]['overlap_steps'] > 0, 'No peer overlap before cancellation')
    return {'disconnect': result, 'reuse': run(off('What is 17 times 13? Only the number.', lambda s: s == '221'))}


def private_client(fd, mode, chunk):
    """One sealed child. No default mode, user prompts, network control interface or CLI."""
    handoff.candidate.offline()
    need(os.getgid() == os.getegid() == 1000, 'wrong client group')
    with socket.socket(fileno=fd) as channel:
        need(channel.family == socket.AF_UNIX and channel.type == socket.SOCK_SEQPACKET, 'missing private guard')
        channel.settimeout(9)
        def guard(idle):
            channel.sendall(b'idle' if idle else b'busy')
            return json.loads(channel.recv(2048))
        try:
            if mode == 'vision' and sys.flags.isolated:
                from trial_frontend import DEPENDENCIES
                from dependencies import DEP_PIN, inventory
                need(inventory(handoff.candidate.manifest(DEPENDENCIES)) == DEP_PIN, 'wrong private image dependency')
                sys.path.insert(0, str(DEPENDENCIES))
            data = exercise(mode, guard, chunk=chunk)
        except Exception as exc:
            # No exception messages, filenames, prompt text, codes or replies cross this boundary.
            detail = [f.lineno for f in traceback.extract_tb(exc.__traceback__)[-6:]]
            verdicts = exc.verdicts if type(exc) is LabelMismatch else []
            channel.sendall(b'failed ' + json.dumps([detail, verdicts], separators=(',', ':')).encode('ascii'))
            raise
        channel.sendall(b'report ' + json.dumps(data, allow_nan=False).encode('ascii'))
