"""CPU fixtures for fixed-slot admission and the two-client probe; no live requests."""
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import Mock, patch

from glimmer_dual_client import isolated_retrieval, occupancy, pair
from localllm.core.engine_safety import SafetyError
from localllm.hive import llama_supervisor as L
from localllm.models.glimmer import profile as G


class FixedSlots(unittest.TestCase):
    def test_geometry_matches_argv_and_bundle(self):
        self.assertEqual((G.CTX, G.SLOTS), (1048576, 2))
        for endpoint in (G.LAN, G.TRIAL):
            args = G.argv('q8-p7', endpoint)
            self.assertEqual(int(args[args.index('--ctx-size') + 1]), 2097152)
            self.assertEqual(int(args[args.index('--parallel') + 1]), 2)
            self.assertIn('--no-kv-unified', args)
            self.assertNotIn('--kv-unified', args)
            self.assertEqual(G.slot_context(endpoint), 1048576)
        hive = Path(__file__).resolve().parents[1] / 'hive-llm-miner'
        bundle = hive / 'profiles' / G.PROFILE
        self.assertIn('CONTEXT=1048576\nSLOTS=2\n', (bundle / 'llm-hosting.conf').read_text())
        self.assertIn('2 x 1M', (bundle / 'h-config.sh').read_text())
        self.assertIn('Glimmer 1.5 30B Uncensored - 2x1M', (hive / 'profile-menu.sh').read_text())

    def test_reject_half_windows_and_single_pool_even_with_correct_native_metadata(self):
        for slots, reported, effective in ((1, G.CTX, G.CTX), (2, G.CTX, G.CTX // 2),
                                           (2, G.CTX * 2, G.CTX), (2, G.CTX, G.CTX)):
            data = {'/health': {'status': 'ok'},
                    '/v1/models': {'data': [{'id': G.PROFILE, 'meta': {'n_ctx_train': G.CTX, 'n_ctx': reported}}]},
                    '/props': {'total_slots': slots, 'default_generation_settings': {'n_ctx': effective},
                               'modalities': {'vision': True}, 'endpoint_props': False, 'cors_proxy_enabled': False}}
            with self.subTest(slots=slots, effective=effective, reported=reported), patch.object(L, 'listener'), \
                 patch.object(L, 'http', side_effect=lambda ep, path: json.dumps(data[path])):
                if slots == 2 and reported == effective == G.CTX:
                    L.ready(G, {}, G.LAN)
                else:
                    with self.assertRaises(SafetyError):
                        L.ready(G, {}, G.LAN)


class Pairing(unittest.TestCase):
    def test_missing_or_duplicate_native_metrics_refuse(self):
        api = Mock()
        line = b'llamacpp:requests_processing 2\n'
        for raw in (line, line + line + b'llamacpp:requests_deferred 0\n'):
            api.read.return_value = raw
            with self.assertRaises(RuntimeError):
                occupancy(api)

    def run_pair(self, *, busy=2, cache=0, drafted=128, swap=False, retrieval=False):
        api = Mock()
        # Hold both mocked responses until the monitor has observed them together.
        gate = threading.Barrier(3, timeout=2)
        metrics = 0

        def read(*args, **kwargs):
            nonlocal metrics
            active = busy if metrics else 0
            metrics += 1
            if metrics == 2:
                gate.wait()
            return f'llamacpp:requests_processing {active}\nllamacpp:requests_deferred 0\n'.encode()

        def chat(prompt, **kw):
            gate.wait()
            n = 120 if retrieval else 256
            t = dict(prompt_n=5413, cache_n=cache, predicted_n=n, draft_n=drafted, draft_n_accepted=50,
                     predicted_per_second=47, prompt_per_second=1100)
            values = ['732618 519064 681357 908243', '346819 857201 294736 125384']
            return {'content': values[('346819' in prompt) ^ swap], 'reasoning': 'private',
                    'usage': {'prompt_tokens': 5413, 'completion_tokens': n}, 'timings': t,
                    'ttft_s': .00000001, 'wall_s': 3, 'finish': 'stop' if retrieval else 'length'}

        api.read.side_effect = read
        api.chat.side_effect = chat
        api.obj.return_value = {'tokens': [0] * 5261}
        if retrieval:
            return isolated_retrieval(api, 7, long=False)
        return pair(api, ('left', 'right'), slots=2, drafts=7, seed=528)

    def test_parallelism_requires_two_native_slots_and_valid_streams(self):
        self.assertEqual(self.run_pair()['peak_processing'], 2)
        for kwargs in ({'busy': 1}, {'cache': 1}, {'drafted': 0}):
            with self.subTest(**kwargs), self.assertRaises(RuntimeError):
                self.run_pair(**kwargs)

    def test_simultaneous_retrieval_validates_each_answer_without_logging_it(self):
        result = self.run_pair(retrieval=True)
        self.assertEqual([row['correct'] for row in result['rows']], [4, 4])
        self.assertNotIn('private', str(result))
        self.assertNotIn('732618', str(result))
        with self.assertRaisesRegex(RuntimeError, 'cross-stream'):
            self.run_pair(retrieval=True, swap=True)
