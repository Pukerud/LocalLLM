"""Normal LAN HTTP tests, using the CPU-only private handler fixture and fake sensor reads."""
import json
from types import SimpleNamespace
import threading
import time
from unittest.mock import patch

from hy41_strata_dual import require


def check(svc, request):
    import lan_http as lan
    from serve import server, telemetry

    class Card:
        def __init__(self, index):
            self.index = index

        def ok(self):
            return True

        def name(self):
            return 'Fixture GPU'

        def read(self):
            return dict(mem_used=15 << 30, mem_total=24 << 30, power=100, util=20, temp=55 + self.index,
                        pcie_gen=3, pcie_width=4, private_path='not-for-clients')

    request('/metrics', expected=404)  # commissioning route remains closed
    sampled = threading.Event()
    old_names = svc.host_names
    svc.host_names = {lan.LAN[0]}
    mock = SimpleNamespace(server_address=lan.LAN, svc=svc, monitor=lan.Monitor(),
                           handler=lan.trusted_handler(server.make_handler(svc)))
    same = {'Host': lan.HOST, 'Origin': 'http://' + lan.HOST}

    def get(path='/metrics', *, expected=200, extra=None, post=None):
        return request(path, post, {**same, **(extra or {})}, expected, normal=mock)

    def reader(i, *args):
        return Card(i)

    snap = svc.metrics
    def injected(**kw):
        result = snap(**kw)
        result['engine']['file'] = result['live']['prompt'] = 'not-for-clients'
        result['requests'] = [dict(r, id='not-for-clients', reasoning='not-for-clients') for r in result['requests']]
        return result

    try:
        with patch.object(telemetry, 'monitor_reader', side_effect=reader) as sensors, \
                patch.object(svc, 'metrics', side_effect=injected), \
                patch.object(svc, '_tok_s', side_effect=lambda: (sampled.set(), 0.)[1]):
            for bad in ({'Host': 'foreign.invalid'}, {'Host': lan.LAN[0]}, {'Origin': 'https://foreign.invalid'}):
                get(extra=bad, expected=403)
            with patch.object(svc, 'api_key', 'fixture-only'):
                get(expected=401)
            for path in ('/api/requests', '/config', '/mcp', '/metrics/prometheus', '/metrics?x', '/v1/telemetry'):
                get(path, expected=404)
            for path in ('/metrics', '/load', '/unload', '/config', '/mcp'):
                get(path, expected=404, post={})
            require(not sensors.called, 'disabled or rejected request sampled hardware')
            require(b'Model managed by HiveOS' in get('/web/app.js'), 'wrong web client')
            get()
            require(sampled.wait(3), 'missing sampler')
            for path in ('/metrics', '/metrics?requests=all'):
                body = get(path)
                require(b'not-for-clients' not in body, 'private data in monitor')
                data = json.loads(body)
                hw = data['hardware']
                require(hw.get('gpu_mem_total') == 96 << 30 and hw['gpu_temp'] == 58 and
                        [g['index'] for g in hw['gpus']] == [0, 1, 2, 3] and data['live']['state'] == 'idle' and
                        data['engine']['model'] == svc.model and len(data['live']['slots']) == 2 and
                        data['engine']['expert_cache_mib'] == 58581 and len(data['requests']) >= 6,
                        'incomplete dashboard')
            record = data['requests'][0]
            require('decode_ms' not in data['totals'] and record['engine_generated'] == 48 and
                    record['decode_tok_s'] == round(47_000 / record['decode_ms'], 1), 'wrong decode denominator')
            now = time.time()
            slots = [dict(started=now-2, first_token=now-1, prompt_tokens=41, generated=21, state='decoding'),
                     dict(started=now-1, first_token=None, prompt_tokens=7092, generated=0, state='reading')]
            with patch.object(svc.engine, 'slot_live', slots):
                active = json.loads(get())['live']['slots']
                require([(s['slot'], s['state'], s['generated']) for s in active] ==
                        [(0, 'decoding', 21), (1, 'reading', 0)], 'active streams disappeared')
            require(sensors.call_count == 4 and not svc.api_monitor, 'repeated sampler or request capture')
            with patch.object(svc, 'api_key', 'fixture-only'):
                get(extra={'Authorization': 'Bearer fixture-only'})
            mock.monitor.close()
            mock.monitor = lan.Monitor()
            with patch.object(telemetry, 'Telemetry', side_effect=OSError('sensor unavailable')):
                unavailable = json.loads(get())
                require(unavailable['hardware']['gpus'] == [] and 'gpu_note' in unavailable['hardware_static'] and
                        unavailable['engine']['model'] == svc.model, 'sensor failure disabled About')
    finally:
        svc.host_names = old_names
        mock.monitor.close()
    require(mock.monitor.sampler is None, 'sampler not released')
    print('MOCK_MONITOR_OK: protected JSON, four fake cards, slots, sanitized history, management closed')
