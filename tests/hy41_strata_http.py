"""CPU-only HTTP handler integration: no listener, GPU, real engine or network calls.

Use the actual patched Strata Service, Handler, BPE, GCSA template and image
bundle writer with the synthetic native loop. Synthetic X/Y/Z are test labels,
not vision inference. Requires the pinned checkout prepared by bundle.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import io
import json
import os
from pathlib import Path
import socket
import subprocess as sp
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from hy41_strata_dual import KIT, compile_mock, require
from nano95_live_client import png

sys.path.insert(0, str(KIT))
import candidate as kit


def scripts(tk, path):
    """Predetermined test emissions. Distinct markers and image tags; never model answers."""
    from llama_balance_client import tasks
    answers = {name: json.dumps(value) for name, _, value in tasks()}
    with path.open('x') as f:
        def add(tag, marker, answer, high=False):
            key = tk.encode(marker, parse_special=True)
            response = ([57, 120030] if high else []) + tk.encode(answer, parse_special=True) + [120025]
            print(tag, len(key), len(response), *key, *response, file=f)
        add(0, ' 17 times 13', '221')
        add(0, ' 9 times 7', '63', high=True)
        for marker, task in [(' red and blue balls', 'transfer'), (' last value of', 'python_alias'),
                             (' count(distinct', 'sql_null')]:
            add(0, marker, answers[task], high=True)
        add(61, tk.tokens[120120], 'red circle 60123')
        add(62, tk.tokens[120120], 'green triangle 10123')
        add(56, ' solid colors', 'blue red')
        for code in ('30000123', '70000123', '70000456', '70000789'):
            add(0, ' is ' + code, '\n'.join([code] * 6))


def check_http(svc, engine, tk, tpl, pics, *, vision_probe=None):
    from serve import server
    handler = server.make_handler(svc)
    httpd = SimpleNamespace(server_address=('127.0.0.1', 18080), svc=svc)

    def request(path='/v1/models', obj=None, headers=None, expected=200, *, normal=None):
        # A private connected socket pair exercises HTTP parsing, not a TCP bind.
        a, b = socket.socketpair()
        a.settimeout(6)
        b.settimeout(6)
        conn = http.client.HTTPConnection('127.0.0.1', 18080, timeout=6)
        conn.sock = a
        def run():
            with b:
                if normal is None:
                    handler(b, ('127.0.0.1', 12345), httpd)
                else:
                    normal.handler(b, ('192.168.1.42', 12345), normal)
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(run)
            try:
                payload = None if obj is None else json.dumps(obj).encode()
                conn.request('GET' if obj is None else 'POST', path, payload,
                             {'Content-Type': 'application/json', **(headers or {})})
                reply = conn.getresponse()
                require(reply.status == expected, f'HTTP {reply.status}, expected {expected}')
                if expected != 200 or not obj or not obj.get('stream'):
                    return reply.read()
                events, stamps = [], []
                for line in reply:
                    if not line.startswith(b'data:'):
                        continue
                    if line[5:].strip() == b'[DONE]':
                        return events, stamps
                    event = json.loads(line[5:])
                    require('error' not in event, 'failed mock stream')
                    events.append(event)
                    if any(x.get('delta', {}).get('content') for x in event.get('choices', [])):
                        stamps.append(time.monotonic_ns())
                raise RuntimeError('truncated mock stream')
            finally:
                conn.close()
                job.result(timeout=8)

    require(any(m['id'] == kit.MODEL for m in json.loads(request())['data']), 'wrong alias')
    request(headers={'Host': 'foreign.invalid'}, expected=403)
    request(headers={'Origin': 'https://foreign.invalid'}, expected=403)
    request('/health', headers={'Origin': 'https://foreign.invalid'}, expected=403)
    require(b'<html' in request('/').lower() and len(request('/web/tokens.css')) > 100, 'missing Strata UI assets')
    health = json.loads(request('/health'))
    require(health['loaded'] and health['images'] and health['max_context'] == kit.CTX and health['gsq'] ==
            {'busy': 0, 'waiting': 0, 'admitting': 0, 'slots': 2, 'primed': 1, 'experts': 20992, 'chunk': 32},
            'bad slot state in health response')
    status = json.loads(request('/v1/status'))
    import handoff
    slots = json.loads(request('/slots'))
    require(handoff.check_api(health, status, slots, idle=True) == (0, 0, 0, 0), 'bad scheduler counts')
    for h, s, v in (({**health, 'gsq': {**health['gsq'], 'chunk': 64}}, status, slots),
                    ({**health, 'gsq': {**health['gsq'], 'waiting': 1}}, status, slots),
                    (health, {**status, 'engine': None}, slots),
                    (health, {**status, 'auto_load': True}, slots),
                    (health, status, [slots[0], slots[0]]),
                    (health, status, [slots[0], {**slots[1], 'is_processing': True}])):
        try:
            handoff.check_api(h, s, v, idle=True)
        except handoff.E.SafetyError:
            continue
        raise RuntimeError('inconsistent trial telemetry accepted')
    for invalid, total in (({'busy': 1, 'waiting': 1}, 2), ({'busy': 3}, 2), ({'admitting': 2}, 2),
                           ({'busy': True}, 1), ({'waiting': -1}, 0), ({'busy': 2}, 3)):
        try:
            handoff.check_api({**health, 'gsq': {**health['gsq'], **invalid}},
                              {**status, 'activity': {**status['activity'], 'in_flight': total}}, slots, idle=False)
        except handoff.E.SafetyError:
            continue
        raise RuntimeError('live queue or invalid count accepted')
    for path in ('/config', '/settings', '/slots/0', '/unload', '/load', '/v1/vram', '/v1/load', '/v1/unload'):
        request(path, {}, expected=404)
    for path in ('/config', '/status', '/api/requests'):
        request(path, expected=404)
    require(not svc.idle_warmup_enabled and not svc._schedule_eager_reload() and svc.unload() == 'unsupported',
            'unmanaged recovery enabled')
    msg = [{'role': 'user', 'content': 'What is 17 times 13? Give only the integer.'}]
    for effort, closed in [('high', False), ('no_think', True)]:
        ids, actual = svc._encode_prompt_locked(msg, None, {'reasoning_effort': effort}, store=False)
        require(actual is closed and ids == tk.encode(tpl.render(msg, reasoning_effort=effort), parse_special=True),
                'template and service disagree')
    from PIL import Image
    buf = io.BytesIO()
    Image.new('RGB', (64, 64)).save(buf, format='BMP')
    try:
        svc.vision.prepare(buf.getvalue())
    except ValueError:
        pass
    else:
        raise RuntimeError('unreviewed picture decoder')
    buf = io.BytesIO()
    Image.new('RGB', (2048, 2048)).save(buf, format='PNG')
    try:
        svc.vision.prepare(buf.getvalue())
    except ValueError as exc:
        require('4096' in str(exc), 'unexpected picture rejection')
    else:
        raise RuntimeError('image budget not enforced')

    buf = io.BytesIO()
    Image.new('RGB', (1536, 1536)).save(buf, format='PNG')
    try:
        svc.vision.prepare(buf.getvalue())
    except ValueError as exc:
        require('2097152' in str(exc), 'wrong CPU image ceiling')
    else:
        raise RuntimeError('oversized input could kill an admitted CPU task')
    buf = io.BytesIO()
    Image.new('RGB', (1408, 1472)).save(buf, format='PNG')  # 2070 tokens each, individually under 2 MP
    try:
        svc.vision.build([120120, 120120], [buf.getvalue()] * 2, count_only=True)
    except ValueError as exc:
        require('4096' in str(exc), 'unexpected aggregate picture rejection')
    else:
        raise RuntimeError('combined image budget not enforced')
    for field in ({'ignore_eos': 'false'}, {'cache_prompt': 0}, {'_hy4_flash_raw': [0, 1]}):
        request('/v1/chat/completions', {'messages': msg, 'model': kit.MODEL, **field}, expected=400)

    def stream(which, barrier):
        cap = 48
        content = 'Answer with the label.'
        if which != 'Z':
            colors = ('red', 'blue') if which == 'X' else ('blue', 'red')
            content = [{'type': 'image_url', 'image_url': {'url': png(*colors)}}, {'type': 'text', 'text': content}]
        obj = {'model': kit.MODEL, 'stream': True, 'stream_options': {'include_usage': True},
               'messages': [{'role': 'user', 'content': content}], 'temperature': 0, 'max_tokens': cap,
               'seed': 921, 'cache_prompt': False, 'ignore_eos': False,
               'chat_template_kwargs': {'enable_thinking': False}}
        barrier.wait(timeout=3)
        events, stamps = request('/v1/chat/completions', obj)
        choices = [x for e in events for x in e.get('choices', [])]
        require(''.join(x['delta'].get('content') or '' for x in choices) == which * cap,
                'wrong mock slot, image or effort')
        require(not any(x['delta'].get('reasoning_content') for x in choices), 'Off produced reasoning')
        require(choices[-1]['finish_reason'] == 'length' and len(stamps) >= 4 and
                any((e.get('usage') or {}).get('completion_tokens') == cap for e in events), 'bad counters')
        [usage] = [e['usage'] for e in events if e.get('usage')]
        [timing] = [e['timings'] for e in events if e.get('timings')]
        sample = timing['gsq']
        require(sample['cold'] == sample['greedy921'] == 1 and sample['ignore_eos'] == 0 and
                timing['cache_n'] == 0 and timing['prompt_n'] == usage['prompt_tokens'] and
                timing['predicted_n'] == sample['emissions'] == cap and sample['finish'] == 'length' and
                0 < sample['gap_ms'] <= sample['interval_ms'] and timing['prompt_ms'] > 0 and
                abs(timing['predicted_per_second'] * sample['interval_ms'] / 1000 - (cap-1)) < .001,
                'unmatched native telemetry')
        return stamps, timing

    for cases in ('ZZ', 'XY', 'ZX'):
        barrier = threading.Barrier(2)
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(stream, which, barrier) for which in cases]
            (a, x), (b, y) = [j.result(timeout=12) for j in jobs]
        require(max(a[1], b[1]) < min(a[-2], b[-2]) and {t['gsq']['slot'] for t in (x, y)} == {0, 1} and
                min(t['gsq']['overlap_steps'] for t in (x, y)) > 0, 'serialized SSE or native delivery')
        require(not any(engine.slot_busy) and not list(pics.glob('*.dsi')), 'retained slot or image file')
    from hy41_strata_monitor import check as check_monitor
    with patch.object(server.Vision, 'load'), patch.object(server.Vision, 'download'):
        check_monitor(svc, request)
    print('CPU_HANDLER_OK: private socket pairs; Host, Origin, High/Off, 4096 limit, dual text, dual DSI1 and mixed SSE')
    # Exercise the same bounded comparison client as a future loopback trial.
    # Even if the client changes, no socket may connect to a real listener.
    from hy41_strata_bench import sample
    def resources(idle):
        if idle:
            require(not any(engine.slot_busy), 'synthetic client still active')
        return {'ram_mib': 24576, 'vram_free_mib': [4096] * 4, 'temp_c': [78] * 4, 'disk_bytes': 128 << 30}
    jobs = []
    with ThreadPoolExecutor(6) as pool:
        def private(conn):
            require((conn.host, conn.port) == handoff.ENDPOINT, 'unexpected endpoint')
            local, remote = socket.socketpair()
            # The CPU mock deliberately sleeps 3 ms per 32-token tile.
            local.settimeout(25)
            remote.settimeout(25)
            conn.sock = local
            def serve():
                with remote:
                    handler(remote, ('127.0.0.1', 12345), httpd)
            jobs.append(pool.submit(serve))
        with patch.object(socket.socket, 'connect', side_effect=AssertionError('no network')), \
                patch.object(http.client.HTTPConnection, 'connect', private):
            if vision_probe is not None:
                vision_probe(resources)
                for job in jobs:
                    job.result(timeout=6)
                require(not any(engine.slot_busy) and not list(pics.glob('*.dsi')), 'retained image or slot')
                return
            try:
                sample(1, lambda idle: {**resources(idle), 'temp_c': [79] * 4})
            except handoff.E.SafetyError:
                require(not jobs, 'sent a probe below the guard')
            else:
                raise RuntimeError('missing resource check')
            for n in (1, 2):
                report = sample(n, resources)
                require([t['input'] for t in report['rows']] == [45, 47][:n] and report['peak'] == n and
                        all((t['native_overlap_steps'] > 0) == (n == 2) for t in report['rows']),
                        'bad speed inputs or overlap')
            # Exercise the bidirectional guard/report channel as well. Replace the
            # UID switch with one CPU thread, and leave the real client code intact.
            import commission
            from hy41_strata_guard import refused
            import hy41_strata_quality as quality
            policy = SimpleNamespace(closed_clean=False, chunk=32, passed=set(),
                                     grant={'expires_monotonic': int(time.monotonic()) + 300})
            for mode in handoff.BENCH_MODES:
                try:
                    commission.measure(policy, resources, mode)
                except handoff.E.SafetyError:
                    pass
                else:
                    raise RuntimeError('benchmark accepted without qualification')
            def mock_client(argv, **kw):
                fd, mode, chunk = argv[-3:]
                require(kw['user'] == kw['group'] == 1000 and kw['env']['CUDA_VISIBLE_DEVICES'] == '' and
                        kw['env']['NVIDIA_VISIBLE_DEVICES'] == 'void' and kw['pass_fds'] == (int(fd),) and
                        'LD_LIBRARY_PATH' not in kw['env'] and 'PYTHONPATH' not in kw['env'], 'unsafe client')
                job = pool.submit(quality.private_client, os.dup(int(fd)), mode, int(chunk))
                return SimpleNamespace(poll=lambda: 0 if job.done() else None,
                                       wait=lambda timeout: job.result(timeout=timeout) or 0)
            with patch.object(sp, 'Popen', mock_client), patch.object(commission, 'parent_link', return_value=None):
                # Exercise all modes through the supervisor, including private
                # guard exchanges, message size limits and evidence validation.
                with patch.object(quality, 'secrets', SimpleNamespace(randbelow=lambda _: 123)):
                    if handoff.MODES == ('carry_edges', 'resident_edge'):
                        for denied in (*handoff.QUALITY_MODES, 'resident_edge'):
                            with refused():
                                commission.measure(policy, resources, denied)
                        for mode in handoff.MODES:
                            evidence = commission.measure(policy, resources, mode)
                            report = evidence['result']
                            require(mode in policy.passed and commission.numeric_report(report) and
                                    not any(engine.slot_busy), 'unconfirmed edge report')
                            for record in report['records']:
                                print('EDGE_FIXTURE', mode, [(k, r['total'], r['cached'], r['read'])
                                                            for k, r in record.items()])
                                for row, key in (('warm', 'slot'), ('warm', 'cached'), ('setup', 'read'),
                                                 ('cold', 'cold'), ('cold', 'output')):
                                    item = record[row]
                                    with patch.dict(item, {key: item[key] ^ 1}), refused():
                                        commission.trial_results.parse(mode, json.dumps(report))
                                if 'over' in record:
                                    with patch.dict(record['over'], {'cached': 32, 'read': 65529}), refused():
                                        commission.trial_results.parse(mode, json.dumps(report))
                            with refused():
                                commission.measure(policy, resources, mode)
                        for job in jobs:
                            job.result(timeout=6)
                        require(policy.passed == set(handoff.MODES), 'incomplete supplement')
                        print('PRIVATE_EDGE_OK: exact prompt geometry, no repeat, malformed packets refused')
                        return
                    for mode in handoff.QUALITY_MODES:
                        evidence = commission.measure(policy, resources, mode)
                        require(commission.numeric_report(evidence) and mode in policy.passed,
                                'unexpected private output or incomplete mode')
                        require(not any(engine.slot_busy) and not list(pics.glob('*.dsi')), 'retained slot or image')
                        if mode in ('turn_single', 'turn_pair'):
                            for phase, rows in evidence['result'].items():
                                print('MOCK_TURN', mode, phase, [(r['total'], r['cached'], r['read']) for r in rows])
                        print('SCRIPTED_HANDLER_OK', mode)
                for mode in handoff.BENCH_MODES:
                    evidence = commission.measure(policy, resources, mode)
                    result = evidence['result']
                    runs = result['runs']
                    peak = 2 if mode in ('pair', 'sampled_pair', 'joining') else 1
                    require(len(evidence['resources']) >= 5 and mode in policy.passed and len(runs) == 3 and
                            result['sampled'] == mode.startswith('sampled_') and
                            result['median_combined_wall_tok_s'] == sorted(r['combined_wall_tok_s'] for r in runs)[1],
                            'missing supervised observations or bad median')
                    for run in runs:
                        rows = run['rows']
                        require(run['peak'] == peak == len(rows) and not run['max_pending'] and
                                all(r['content_events'] > 1 and r['sse_max_ms'] >= r['sse_p95_ms'] and
                                    r['decode_intervals'] == r['output'] - 1 for r in rows), 'unmatched timing row')
                        if mode in ('prefill', 'joining'):
                            require((rows[-1]['input'], rows[-1]['output']) == (7092, 24), 'mismatched lookup')
                        if mode == 'joining':
                            require(8 <= rows[0]['events_before_join'] < rows[0]['content_events'], 'late join')
                    # Corrupt only denominators. Previously the rates and
                    # medians would still agree with each other and pass.
                    for item, field in ((runs[0], 'elapsed_s'), (runs[0]['rows'][0], 'interval_ms'),
                                        (runs[0]['rows'][0], 'prompt_ms')):
                        with patch.dict(item, {field: item[field] * 1.1}):
                            try:
                                commission.trial_results.parse(mode, json.dumps(result))
                            except handoff.E.SafetyError:
                                continue
                            raise RuntimeError('accepted inconsistent throughput')
                    print('MOCK_SERIES_OK', mode, len(runs))
                require(policy.passed == set(quality.MODES), 'missing a planned mode')
                try:
                    commission.measure(policy, resources, 'sampled_solo')
                except handoff.E.SafetyError:
                    pass
                else:
                    raise RuntimeError('duplicate benchmark accepted')
            for job in jobs:
                job.result(timeout=6)
    print('MOCK_MEASURE_OK: private client and supervisor channel, benchmark gate, guarded dual stream')
    print('MOCK_TIMINGS_OK: 45/47 prompt tokens, 128 emissions, 127 intervals, no reuse, seed, EOS and overlap')


def run(tree, header, dest, packaged=None, *, compiler=compile_mock, vision_probe=None):
    frontend = packaged or tree
    tk, tpl = kit.tokenizer(frontend, header, dest / 'tokenizer')
    print('CPU_TOKENIZER_OK: hy_v4, 120832 tokens, 119744 merges, sealed template and effort checks')
    from serve import server
    from trial_frontend import assemble
    require(Path(server.__file__).resolve() == frontend / 'terminal/serve/server.py', 'wrong HTTP implementation')
    exe = compiler(tree / 'engine/src/hy4flash_gguf', dest)
    pics = dest / 'pictures'
    # Supply the CPU fixture only. Never invoke the real binary in this test.
    plan = kit.recipe()
    path = dest / 'scripted.txt'
    scripts(tk, path)
    if (tree / 'engine/src/hy4flash_gguf/gsq_replay.inc').is_file():
        # Match the second question first; the full original prompt also survives in the history.
        # Extra synthetic reasoning keeps both replies active across the 120 ms sampling period.
        with path.open('a') as f:
            for marker, answer in [(' 80000123', '80000123'), (' 90000123', '90000123'),
                                   (' the dispatch code?', '50000123'), (' the dispatch code as', '60000123'),
                                   (' 10000123', '10000123'), (' 20000123', '20000123')]:
                key = tk.encode(marker, parse_special=True)
                response = [57] * 50 + [120030] + tk.encode(answer, parse_special=True) + [120025]
                print(0, len(key), len(response), *key, *response, file=f)
    # A scripted label takes only ~12 synthetic 3 ms steps. Both can finish
    # before the first 120 ms occupancy poll. Model a slow projector only in
    # the CPU mock; keep the actual client, two-slot and queue gates intact.
    env = {**os.environ, **plan['environment_overrides'], 'MOCK_PICS': str(pics), 'MOCK_SCRIPT': str(path),
           'MOCK_SLOW_VISION': '1'}
    args = [Path(a).name if a.startswith('/') else a for a in plan['native_args'][1:]]
    engine = server.StrataEngine(str(exe), args, cwd=str(dest), env=env,
                                 gsq_confirm=lambda p: Path(f'/proc/{p.pid}/exe').resolve() == exe)
    try:
        pics.mkdir(mode=0o700)
        directory = (packaged / 'tokenizer') if packaged and (packaged / 'tokenizer').exists() else dest / 'tokenizer'
        with patch.object(sp, 'Popen', side_effect=AssertionError('unexpected auxiliary process')):
            svc = assemble(engine, frontend / 'terminal', directory, pics)
            check_http(svc, engine, tk, tpl, pics, vision_probe=vision_probe)
    finally:
        engine.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tree', type=Path)
    p.add_argument('header', type=Path)
    p.add_argument('--packaged', type=Path)
    args = p.parse_args()
    kit.offline()
    with tempfile.TemporaryDirectory() as d:
        run(args.tree.resolve(), args.header, Path(d), args.packaged.resolve() if args.packaged else None)
