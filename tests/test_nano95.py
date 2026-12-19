"""CPU checks for Nano95 exact launch, package locking and no-adoption boundaries."""
import json
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest import mock

import nano95_live_client as client

from localllm.core.engine_safety import SafetyError
from localllm.hive import hive_profile_switch as S
from localllm.hive import hostllm_menu as M
from localllm.hive import llama_supervisor as N
from localllm.models.nano95 import profile as P


class Nano95Profile(unittest.TestCase):
    def test_fixed_lan_and_loopback_without_optional_exposure(self):
        for endpoint, origins, total, drafts in ((P.LAN, 'http://192.168.1.69:8080', '1048576', (0,)),
                                                 (P.TRIAL, 'localhost', '262144', P.DRAFTS)):
            for draft in drafts:
                args = P.argv(draft, endpoint)
                flags = {'--host': endpoint[0], '--port': str(endpoint[1]), '--cors-origins': origins,
                         '--fit': 'off', '--parallel': '2', '--ctx-size': total, '--split-mode': 'layer',
                         '--cache-type-k': 'f16', '--cache-type-v': 'f16', '--batch-size': '1024', '--ubatch-size': '512',
                         '--spec-type': 'draft-mtp' if draft else 'none'}
                for k, v in flags.items():
                    self.assertEqual(args.count(k), 1)
                    self.assertEqual(args[args.index(k) + 1], v)
                for k in ('--no-mmproj-offload', '--no-ui-mcp-proxy', '--no-context-shift', '--no-slots', '--no-kv-unified'):
                    self.assertIn(k, args)
                for k in ('--api-key', '--props', '--media-allow-private-urls', '--spec-draft-model', '--rope-scale'):
                    self.assertNotIn(k, args)
        for draft, bind in ((True, P.LAN), (1, P.LAN), (3, P.LAN), (2, P.TRIAL),
                            (0, ('0.0.0.0', 8080)), (0, ('127.0.0.1', 8080))):
            with self.assertRaises(SafetyError):
                P.argv(draft, bind)

    def test_missing_grant_precedes_any_transition_mutation(self):
        with mock.patch.object(P, 'authorize_activation', side_effect=FileNotFoundError), \
                mock.patch.object(S, 'inspect_owned_workload') as inspect, mock.patch.object(S, 'run') as run:
            with self.assertRaises(FileNotFoundError):
                S.switch_profile(P.PROFILE)
            inspect.assert_not_called()
            run.assert_not_called()
        for value in ([1], {'proposals': True}):
            with mock.patch.object(P, 'checked_json', return_value=value), self.assertRaises(SafetyError):
                P.authorize_activation()

    def test_trial_is_boot_bound_expiring_and_never_lan(self):
        with tempfile.TemporaryDirectory() as d:
            seal = Path(d) / 'runtime.json'
            seal.write_text('{}')
            expires = int(time.monotonic()) + 60
            with mock.patch.object(P, 'SEAL', seal):
                trial = P.contract(1, expires=expires)
                self.assertEqual(trial['phase'], 'hive-commissioning')
                self.assertEqual(len(trial['boot_sha256']), 64)
                self.assertEqual(trial['expires_monotonic'], expires)
                self.assertEqual(trial['argv'], P.argv(1, P.TRIAL))
                self.assertEqual(P.contract(0)['argv'], P.argv(0, P.LAN))
                with self.assertRaises(SafetyError):
                    P.contract(1)
                for bad in (expires + 3600, 0, True):
                    with self.assertRaises(SafetyError):
                        P.contract(1, expires=bad)

    def test_default_menu_status_without_qualification(self):
        with mock.patch.object(P, 'authorize_activation', side_effect=FileNotFoundError):
            self.assertIsNone(M.nano95_authorized())
        self.assertEqual(M.NANO95, P.PROFILE)
        self.assertNotIn(P.PROFILE, S.PROFILES)
        self.assertIn(P.PROFILE, S.PREPARED_PROFILES)


class Nano95Lifecycle(unittest.TestCase):
    def setUp(self):
        self.parent = {'pid': 4, 'ppid': 3, 'pgid': 3, 'sid': 3, 'uid': 0, 'exe': '/usr/bin/python3',
                       'cmd': ['python3', 'owned-supervisor'], 'start_ticks': 456}
        self.child = {'pid': 10, 'ppid': 4, 'pgid': 10, 'sid': 10, 'uid': 1000, 'exe': str(P.ENGINE),
                      'cmd': P.argv(0, P.LAN), 'start_ticks': 789}
        self.state = {'identity': self.child, 'parent': self.parent, 'profile': P.PROFILE,
                      'proposals': 0, 'endpoint': list(P.LAN), 'token_sha256': 'expected'}

    def prove(self, child, parent, token):
        with mock.patch.object(N.E, 'proc', side_effect={10: child, 4: parent}.get), \
                mock.patch.object(N, 'token_of', return_value=token):
            return N.prove_process(P, self.state, normal=True)

    def test_exact_parent_birth_argv_and_token(self):
        self.assertEqual(self.prove(self.child, self.parent, 'expected'), self.child)
        variants = [(dict(self.child, start_ticks=0), self.parent, 'expected'),
                    (dict(self.child, ppid=5), self.parent, 'expected'),
                    (dict(self.child, uid=0), self.parent, 'expected'),
                    (dict(self.child, cmd=P.argv(0, P.TRIAL)), self.parent, 'expected'),
                    (self.child, dict(self.parent, start_ticks=0), 'expected'),
                    (self.child, self.parent, 'replacement')]
        for v in variants:
            with self.subTest(v=v), self.assertRaises(SafetyError):
                self.prove(*v)

    def test_unknown_or_busy_api_never_counts_as_idle(self):
        ok = b'llamacpp:requests_processing 0\nllamacpp:requests_deferred 0\n'
        with mock.patch.object(N, 'http', return_value=ok), mock.patch.object(N.H, 'active_api_connections', return_value=''):
            N.idle(P.LAN)
        with mock.patch.object(N, 'http', return_value=ok), mock.patch.object(N.H, 'active_api_connections', return_value='active'):
            with self.assertRaises(SafetyError):
                N.idle(P.LAN)
        for val in (b'', ok.replace(b'deferred 0', b'deferred 1'), ok + ok):
            with mock.patch.object(N, 'http', return_value=val), self.assertRaises(SafetyError):
                N.idle(P.LAN)

    def test_loaded_metadata_cannot_substitute_for_effective_slot_context(self):
        props = {'default_generation_settings': {'n_ctx': P.CTX}, 'total_slots': P.SLOTS,
                 'modalities': {'vision': True}, 'endpoint_props': False, 'cors_proxy_enabled': False}
        info = {'id': P.PROFILE, 'meta': {'n_ctx_train': 1048576, 'n_ctx': 2048}}
        values = {'/v1/models': {'data': [info]}, '/props': props, '/health': {'status': 'ok'}}
        with mock.patch.object(N, 'listener'), mock.patch.object(N, 'http', side_effect=lambda _, k: json.dumps(values[k]).encode()):
            with self.assertRaisesRegex(SafetyError, 'geometry'):
                N.ready(P, self.child, P.LAN)
            info['meta']['n_ctx'] = P.CTX
            N.ready(P, self.child, P.LAN)
            with self.assertRaisesRegex(SafetyError, 'geometry'):
                N.ready(P, self.child, P.TRIAL)
            info['meta']['n_ctx'] = props['default_generation_settings']['n_ctx'] = P.TRIAL_CTX
            N.ready(P, self.child, P.TRIAL)
            with self.assertRaisesRegex(SafetyError, 'geometry'):
                N.ready(P, self.child, P.LAN)

    def test_only_verified_listening_identity_is_accepted(self):
        line = 'LISTEN 0 512 192.168.1.69:8080 0.0.0.0:* users:(("llama-server",pid=10,fd=7))\n'
        with mock.patch.object(N.E, 'proc', return_value=self.child), mock.patch.object(N.E, 'command_output', return_value=line):
            N.listener(self.child, P.LAN)
        for output in (line + line, line.replace('192.168.1.69', '0.0.0.0'), line.replace('pid=10', 'pid=15')):
            with mock.patch.object(N.E, 'command_output', return_value=output), self.assertRaises(SafetyError):
                N.listener(self.child, P.LAN)


class Nano95ServingSmoke(unittest.TestCase):
    def test_lan_and_loopback_http_checks_keep_their_distinct_boundaries(self):
        for host, port in ((client.LAN, 8080), (client.LOOP, 18080)):
            api = client.API(host, port)
            with mock.patch.object(api, 'read', return_value=b'<html>Llama Chat</html>') as read:
                out = client.http_controls(api)
            self.assertTrue(out['ui_http'])
            read.assert_any_call('/', headers={'Accept-Encoding': 'gzip', 'Origin': f'http://{host}:{port}'})
            read.assert_any_call('/health', headers={'Origin': 'https://not-the-local-origin.invalid'}, status=403)
            self.assertEqual(any('Host' in call.kwargs.get('headers', {}) for call in read.call_args_list), host == client.LOOP)
            self.assertEqual('host_origin_rejected' in out, host == client.LOOP)

    def test_paired_smoke_requires_two_live_slots_and_two_complete_streams(self):
        for active in (1, 2):
            done = Event()
            api = mock.Mock()
            def metrics(*_args, **_kwargs):
                done.set()
                return f'llamacpp:requests_processing {active}\n'.encode()
            def chat(*_args, **_kwargs):
                self.assertTrue(done.wait(2))
                return {'finish': 'length', 'usage': {'completion_tokens': 128},
                        'timings': {'predicted_n': 128, 'cache_n': 0}}
            api.read.side_effect, api.chat.side_effect = metrics, chat
            if active == 2:
                self.assertEqual(client.paired_smoke(api)['complete_sse'], 2)
            else:
                with self.assertRaisesRegex(RuntimeError, 'simultaneous'):
                    client.paired_smoke(api)


if __name__ == '__main__':
    unittest.main()
