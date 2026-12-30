"""Read-only switch feedback: use private markers, an ephemeral HTTP server and a fake clock."""
from contextlib import ExitStack, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from localllm.hive import switch_status as W
from localllm.core.engine_safety import SafetyError

QWEN = W.Qwen4.HIVE_PROFILE
CASE = 'quad-4-cuda74-overlap'
LOADED = {'loaded': True, 'model': QWEN, 'engine': '0.1.74', 'context': {'max_positions': 1048576},
          'concurrency': {'serving': 4}}


class Contracts(unittest.TestCase):
    def test_qwen_exact_or_not_ready(self):
        with patch.object(W.Qwen4, 'authorize_activation', return_value={'case': CASE, 'phase': 'normal-hive'}):
            want = W.target(QWEN)
        self.assertEqual((want.version, want.slots, want.context), ('0.1.74', 4, 1048576))
        with patch.object(W, 'get', side_effect=[None, {'loaded': False}, LOADED]):
            self.assertFalse(W.ready(want))
            self.assertFalse(W.ready(want))
            self.assertTrue(W.ready(want))
        for change in (dict(engine='0.1.73'), dict(model='other'), dict(loaded=1),
                       dict(context={'max_positions': 524288}), dict(concurrency={'serving': 2})):
            with self.subTest(change=change), patch.object(W, 'get', return_value={**LOADED, **change}), \
                    self.assertRaises(SafetyError):
                W.ready(want)
        with patch.object(W.Qwen4, 'authorize_activation', return_value={'phase': 'hive-commissioning'}), \
                self.assertRaises(SafetyError):
            W.target(QWEN)

    def test_other_strata_ids_are_not_hive_directory_names(self):
        for policy, ctx in ((W.Unsloth, 524288), (W.SC117, 262144)):
            want = W.target(policy.HIVE_PROFILE)
            data = dict(LOADED, model=policy.MODEL_ID, engine=policy.VERSION,
                        context={'max_positions': ctx}, concurrency={'serving': 2})
            with patch.object(W, 'get', return_value=data):
                self.assertTrue(W.ready(want))
            with patch.object(W, 'get', return_value=dict(data, model=policy.HIVE_PROFILE)), self.assertRaises(SafetyError):
                W.ready(want)

    def test_llama_requires_health_model_slots_and_per_slot_context(self):
        self.assertEqual(W.target(W.SWIFT).model, str(W.swift.model()))
        for profile in (W.SWIFT, *W.LLAMA_PROFILES):
            want = W.target(profile)
            props = {'total_slots': want.slots, 'default_generation_settings': {'n_ctx': want.context}}
            model = {'data': [{'id': want.model}]}
            with patch.object(W, 'get', side_effect=[{'status': 'ok'}, model, props]):
                self.assertTrue(W.ready(want))
            for other, changed in (({'data': [{'id': QWEN}]}, props), (model, dict(props, total_slots=1)),
                                   (model, dict(props, default_generation_settings={'n_ctx': want.context // 2}))):
                with patch.object(W, 'get', side_effect=[{'status': 'ok'}, other, changed]), self.assertRaises(SafetyError):
                    W.ready(want)

    def test_malformed_stale_and_missing_metrics_never_prove_idle(self):
        for model, live in ((QWEN, {'queued': 0}), (QWEN, {'running': False, 'queued': 0}),
                            (QWEN, {'running': 0, 'queued': 0, 'state': 'generating'}),
                            (QWEN, {'running': 0, 'queued': -1}), ('other', {'running': 0, 'queued': 0})):
            raw = json.dumps({'engine': {'model': model}, 'live': live})
            self.assertIsNone(W.counts(raw, strata_model=QWEN))
        self.assertIsNone(W.counts(None))
        self.assertIsNone(W.counts('llamacpp:requests_processing 0'))


def gsq_metrics(**overrides):
    live = dict(running=0, queued=0, parallel=2, state='idle', waiting=0, admitting=0, outside_slots=0,
                slots=[dict(slot=i, state='idle') for i in range(2)])
    return json.dumps(dict(engine=dict(model=W.Hy41.PROFILE, version='0.1.97', max_context=1048576),
                           live={**live, **overrides}))


class Watch(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        def replace(obj, key, **kw):
            return stack.enter_context(patch.object(obj, key, **kw))
        replace(W, 'CURRENT', new=root / 'current')
        replace(W, 'JOURNAL', new=root / 'journal')
        replace(W.H, 'RUN', new=root / 'MINER_RUN')
        replace(W.H, 'STOP', new=root / 'MINER_STOP')
        W.CURRENT.symlink_to('profiles/' + QWEN)
        W.H.RUN.touch()
        self.docker = replace(W.E, 'docker_empty')
        self.admission = replace(W.H, 'service_state', return_value='active')
        self.sockets = replace(W.H, 'active_api_connections', return_value='')
        self.lease = replace(W.H, 'read_lease', return_value=None)
        self.inventory = replace(W.E, 'command_output', return_value='LISTEN 0 5 *:8080 *:* uid:1000 ino:42')
        replace(W.H, 'launch_reservation', side_effect=AssertionError('observer may not block startup'))
        replace(W.Qwen4, 'authorize_activation', return_value={'case': CASE, 'phase': 'normal-hive'})
        self.clock = replace(W, 'time')
        self.now = 0
        self.clock.monotonic.side_effect = lambda: self.now
        self.clock.sleep.side_effect = lambda seconds: setattr(self, 'now', self.now + seconds)
        self.output = stack.enter_context(redirect_stdout(io.StringIO()))

    def test_real_get_only_slow_start_receives_503_unloaded_then_correct_ready(self):
        requests = []
        responses = iter([(503, {}), (200, {'loaded': False}), (200, LOADED)])
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append((self.path, self.headers.get('Connection'), self.headers.get('Authorization')))
                code, value = next(responses)
                self.send_response(code)
                self.end_headers()
                self.wfile.write(json.dumps(value).encode())
            def log_message(self, *args):
                pass
        with HTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                want = W.Target(QWEN, QWEN, 4, 1048576, '0.1.74', server.server_address)
                with patch.object(W, 'target', return_value=want):
                    W.watch(QWEN)
            finally:
                server.shutdown()
                thread.join(timeout=3)
        self.assertEqual(requests, [('/v1/status', 'close', None)] * 3)
        report = self.output.getvalue()
        self.assertLess(report.index('LOADING'), report.index('API READY'))
        self.assertIn('4 slots / 1,048,576', report)

    def test_real_hy41_routing_for_wait_idle_and_wait_ready(self):
        hy = W.Hy41.PROFILE
        approval = W.CURRENT.parent / 'normal-hive.json'
        W.CURRENT.unlink()
        W.CURRENT.symlink_to('profiles/' + hy)
        loaded = dict(LOADED, model=hy, engine='0.1.97', concurrency={'serving': 2})
        with patch.object(W.hy41_guard, 'STRATA_APPROVAL', approval):
            self.assertFalse(W.target(hy).version)
            approval.touch()
            self.assertEqual(W.target(hy), W.Target(hy, hy, 2, 1048576, '0.1.97', W.Hy41.LAN))
            self.assertIsNone(W.counts(gsq_metrics()))  # legacy parser reproduced the refusal
            with patch.object(W, 'get', side_effect=[loaded, gsq_metrics(running=1), loaded,
                                                    gsq_metrics(queued=1), loaded, gsq_metrics(), loaded]) as get:
                W.watch(hy, draining=True)
                W.watch(hy)
            self.assertEqual(self.now, 4)
            self.assertEqual([call.args for call in get.call_args_list], [(W.Hy41.LAN, path) for path in
                             ['/v1/status', '/metrics'] * 3 + ['/v1/status']])
            self.assertIn('API READY', self.output.getvalue())
            approval.unlink()
            approval.symlink_to(W.H.RUN)
            self.assertFalse(W.target(hy).version)

    def test_strata_hy41_never_trusts_missing_inconsistent_or_ambiguous_idle(self):
        want = W.hy41_target()
        for raw in (None, gsq_metrics(running=False), gsq_metrics(admitting=1), gsq_metrics(waiting=1),
                    gsq_metrics(outside_slots=None), gsq_metrics(state='generating'), gsq_metrics(slots=[]),
                    gsq_metrics(parallel=2.0), gsq_metrics().replace('1048576', '1048576.0'),
                    gsq_metrics(slots=[dict(slot=0, state='idle')] * 2),
                    gsq_metrics().replace('"state": "idle"', '"state": "reading"'),
                    gsq_metrics().replace('0.1.97', '0.1.96'), gsq_metrics().replace(want.model, QWEN),
                    gsq_metrics().replace('"queued": 0', '"queued": 1, "queued": 0')):
            with self.subTest(raw=raw), patch.object(W, 'ready', return_value=True), \
                    patch.object(W, 'get', return_value=raw), self.assertRaises(SafetyError):
                W.drained(want)

    def test_socket_then_deferred_then_naturally_idle(self):
        self.sockets.side_effect = ['client', '', '', '']
        def metrics(n):
            return json.dumps({'engine': {'model': QWEN}, 'live': {'running': 0, 'queued': n}})
        with patch.object(W, 'get', side_effect=[LOADED, metrics(1), LOADED, metrics(0)]):
            W.watch(QWEN, draining=True)
        self.assertEqual(self.now, 4)
        self.assertIn('close idle connections', self.output.getvalue())
        self.assertNotIn('API READY', self.output.getvalue())

    def test_llama_processing_drains_then_new_socket_prevents_switch(self):
        want = W.target(next(iter(W.LLAMA_PROFILES)))
        self.sockets.side_effect = ['', '', 'returning client']
        processing = 'llamacpp:requests_processing 1\nllamacpp:requests_deferred 0'
        with patch.object(W, 'ready', return_value=True), patch.object(W, 'get', side_effect=[processing, processing.replace('1', '0')]):
            self.assertFalse(W.drained(want))
            self.assertFalse(W.drained(want))

    def test_timeouts_do_not_force_close_or_restart(self):
        self.sockets.return_value = 'keepalive'
        with patch.object(W, 'get', return_value=None) as get:
            with self.assertRaisesRegex(SafetyError, 'still busy'):
                W.watch(QWEN, draining=True)
            get.assert_not_called()
            self.assertEqual(self.now, 60)
            with self.assertRaisesRegex(SafetyError, 'not ready'):
                W.watch(QWEN)
        self.assertEqual(self.now, 960)
        self.assertNotIn('API READY', self.output.getvalue())
        self.assertTrue(W.H.RUN.exists())
        self.assertFalse(W.H.STOP.exists())
        self.assertFalse(W.JOURNAL.exists())

    def test_rental_arrives_during_load(self):
        self.docker.side_effect = [None, None, SafetyError('rental')]
        with patch.object(W, 'get', return_value=None) as get, self.assertRaisesRegex(SafetyError, 'rental'):
            W.watch(QWEN)
        get.assert_called_once()
        self.assertNotIn('API READY', self.output.getvalue())

    def test_replacement_during_drain_or_before_ready_is_not_accepted(self):
        self.inventory.side_effect = ['LISTEN ino:44', 'LISTEN ino:45']
        with patch.object(W, 'drained', return_value=True), self.assertRaisesRegex(SafetyError, 'restarted'):
            W.watch(QWEN, draining=True)
        def replace(*_):
            W.H.RUN.unlink()
            W.H.RUN.write_text('another run')
            return LOADED
        with patch.object(W, 'get', side_effect=replace), self.assertRaisesRegex(SafetyError, 'restarted'):
            W.watch(QWEN)
        self.assertNotIn('API READY', self.output.getvalue())

    def test_stop_or_no_run_is_next_start_only(self):
        W.H.RUN.unlink()
        with patch.object(W, 'get', side_effect=AssertionError('no process')):
            with self.assertRaisesRegex(SafetyError, 'Selected only'):
                W.watch(QWEN)
            W.H.STOP.write_text('operator')
            with self.assertRaisesRegex(SafetyError, 'Selected only'):
                W.watch(QWEN)
        self.assertNotIn('API READY', self.output.getvalue())
        self.assertFalse(W.H.RUN.exists())
        self.assertEqual(W.H.STOP.read_text(), 'operator')

    def test_no_probe_with_changed_selector_admission_lease_or_journal(self):
        with patch.object(W, 'get', side_effect=AssertionError('unexpected API call')):
            with self.assertRaisesRegex(SafetyError, 'selection'):
                W.watch(W.SWIFT)
            self.admission.return_value = 'inactive'
            with self.assertRaisesRegex(SafetyError, 'admission'):
                W.watch(QWEN)
            self.admission.return_value = 'active'
            self.lease.return_value = {'pause': 1}
            with self.assertRaisesRegex(SafetyError, 'session'):
                W.watch(QWEN, draining=True)
            self.lease.return_value = None
            W.JOURNAL.touch()
            with self.assertRaisesRegex(SafetyError, 'journal'):
                W.watch(QWEN)


if __name__ == '__main__':
    unittest.main()
