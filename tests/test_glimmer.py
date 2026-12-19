"""No real grant, miner, network or GPU operations."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch, Mock

from localllm.core.engine_safety import SafetyError
from localllm.hive import hive_profile_switch as S, hostllm_menu as M, llama_supervisor as L
from localllm.models.glimmer import profile as G
from localllm.models.nano95 import profile as N
from glimmer_live_client import GlimmerAPI, HOLDOUT, PROMPTS, retrieval, speed, timed_set


class Glimmer(unittest.TestCase):
    def test_recipe_geometry_precision_and_max_effort(self):
        for case, (quant, draft, sampling) in G.CASES.items():
            for ep in (G.TRIAL, G.LAN):
                args = G.argv(case, ep)
                expected = {'--host': ep[0], '--port': str(ep[1]), '--parallel': '2', '--ctx-size': '2097152',
                            '--cache-type-k': 'f16', '--cache-type-v': 'f16', '--ubatch-size': '512',
                            '--predict': '-1', '--reasoning-budget': '-1', '--temp': '1.0', '--top-k': '64',
                            '--top-p': '0.95', '--min-p': '0', '--mmproj': str(G.WEIGHTS / G.VISION),
                            '--spec-type': 'draft-dflash2' if draft else 'none', '--flash-attn': 'on',
                            '--chat-template-kwargs': '{"reasoning_effort":"xhigh"}'}
                if draft:
                    expected.update({'--spec-draft-model': str(G.WEIGHTS / G.DRAFT),
                                     '--spec-draft-n-max': str(draft), '--spec-draft-device': 'CUDA3',
                                     '--spec-draft-sampling': sampling})
                for key, value in expected.items():
                    self.assertEqual(args.count(key), 1)
                    self.assertEqual(args[args.index(key) + 1], value)
                for flag in ('--no-ui-mcp-proxy', '--no-slots', '--no-kv-unified', '--no-context-shift'):
                    self.assertIn(flag, args)
                for flag in ('--api-key', '--props', '--media-allow-private-urls', '--rope-scale', '--swa-full'):
                    self.assertNotIn(flag, args)
                self.assertIn(f'glimmer-{quant}.gguf', G.assets(case))
                self.assertEqual(G.DRAFT in G.assets(case), bool(draft))
                self.assertEqual('--spec-draft-model' in args, bool(draft))
        for size, sha in G.PINS.values():
            self.assertGreater(size, 0)
            self.assertRegex(sha, '^[0-9a-f]{64}$')
        self.assertEqual(G.environment(cpu=True)['CUDA_VISIBLE_DEVICES'], '')
        self.assertNotEqual(G.TOKEN_KEY, N.TOKEN_KEY)
        self.assertNotEqual(G.STATE, N.STATE)
        for case, ep in [(True, G.TRIAL), ('q4', ('0.0.0.0', 8080)), ('arbitrary', G.LAN)]:
            with self.assertRaises(SafetyError):
                G.argv(case, ep)

    def test_q8_tuning_changes_only_the_draft_policy(self):
        cases = {name for name in G.CASES if name.startswith('q8-')}
        self.assertEqual(cases, {'q8-p3', 'q8-p5', 'q8-p7', 'q8-p11', 'q8-p15', 'q8-d7', 'q8-d15'})
        for case in cases:
            self.assertEqual(G.assets(case), G.assets('q8-p15'))
            self.assertEqual(G.recipe(case), ('Q8_0', int(case[4:]), 'probabilistic' if case[3] == 'p' else 'greedy'))
            for ep in (G.TRIAL, G.LAN):
                args = G.argv(case, ep)
                self.assertEqual(args[args.index('-m') + 1], str(G.WEIGHTS / 'glimmer-Q8_0.gguf'))
                args[args.index('--spec-draft-n-max') + 1] = '15'
                args[args.index('--spec-draft-sampling') + 1] = 'probabilistic'
                self.assertEqual(args, G.argv('q8-p15', ep))
        for case in ('q8-p16', 'q8-d0', 'q8-p7 --temp 0'):
            with self.assertRaises(SafetyError):
                G.argv(case, G.LAN)

    def test_holdout_is_disjoint_cold_bounded_and_does_not_log_text(self):
        self.assertTrue(set(HOLDOUT).isdisjoint(PROMPTS))
        api = Mock()
        t = dict(predicted_n=256, cache_n=0, prompt_n=177, predicted_per_second=56, draft_n=700, draft_n_accepted=110)
        api.chat.return_value = dict(timings=t, usage=dict(completion_tokens=256, prompt_tokens=177), finish='length',
                                     wall_s=5, ttft_s=.3, content='private', reasoning='private')
        def run():
            return timed_set(api, 3, HOLDOUT, temperature=1, seed=19083)
        results = run()
        self.assertNotIn('private', str(results))
        self.assertEqual(len(results['rows']), 3)
        self.assertEqual(api.chat.call_args.kwargs, dict(cap=256, stream=True, temperature=1, seed=19083, ignore_eos=True))
        t['draft_n'] = 769
        with self.assertRaisesRegex(RuntimeError, 'speculative'):
            run()

    def test_distinct_boot_bound_loopback_and_exact_serving_grants(self):
        with tempfile.TemporaryDirectory() as folder:
            seal = Path(folder) / 'seal'
            seal.write_text('{}')
            with patch.object(G, 'SEAL', seal), patch.object(G, 'TRIAL_APPROVAL', Path(folder) / 'trial'), \
                    patch.object(G, 'APPROVAL', Path(folder) / 'lan'), patch.object(G, 'checked_json') as load:
                expires = int(time.monotonic()) + 120
                trial = G.contract('q4-d15', expires=expires)
                normal = G.contract('q4-d15')
                self.assertEqual(trial['argv'], G.argv('q4-d15', G.TRIAL))
                self.assertEqual(normal['argv'], G.argv('q4-d15', G.LAN))
                self.assertIn('localllm/hive/llama_supervisor.py', normal['policy_sha256'])
                G.TRIAL_APPROVAL.touch()
                load.return_value = trial
                self.assertEqual(G.authorize_activation(), trial)
                for bad in (normal, dict(trial, boot_sha256='stale'), dict(trial, argv=normal['argv']),
                            dict(trial, expires_monotonic=0), dict(trial, case='q4')):
                    load.return_value = bad
                    with self.assertRaises(SafetyError):
                        G.authorize_activation()
                G.APPROVAL.touch()
                with self.assertRaisesRegex(SafetyError, 'Conflicting'):
                    G.authorize_activation()
                G.TRIAL_APPROVAL.unlink()
                load.return_value = normal
                self.assertEqual(G.authorize_activation(), normal)
                for key, wrong in (('--parallel', '1'), ('--ctx-size', '1048576'),
                                   ('--no-kv-unified', '--kv-unified')):
                    changed = normal['argv'].copy()
                    changed[changed.index(key) + int(key != '--no-kv-unified')] = wrong
                    load.return_value = dict(normal, argv=changed)
                    with self.subTest(key=key), self.assertRaises(SafetyError):
                        G.authorize_activation()
                load.return_value = dict(normal, models={})
                with self.assertRaises(SafetyError):
                    G.authorize_activation()

    def test_menu_and_handoff_fail_closed(self):
        self.assertTrue(S.llama_handoff(G.PROFILE, 'profiles/' + M.QWEN4))
        self.assertTrue(S.llama_handoff(M.QWEN4, 'profiles/' + G.PROFILE))
        self.assertFalse(S.llama_handoff(M.QWEN4, 'other/' + G.PROFILE))
        self.assertEqual(S.prepared_profile_module(G.PROFILE), G)
        with patch.object(G, 'authorize_activation', side_effect=FileNotFoundError), \
                patch.object(S, 'inspect_owned_workload') as inspect, patch.object(S, 'run') as run:
            self.assertIsNone(M.glimmer_authorized())
            with self.assertRaises(FileNotFoundError):
                S.switch_profile(G.PROFILE)
            inspect.assert_not_called()
            run.assert_not_called()
        with patch.object(G, 'authorize_activation', return_value={'phase': 'hive-commissioning', 'case': 'q4'}):
            self.assertIsNone(M.glimmer_authorized())

    def test_live_llama_requires_matching_identity_and_idle_even_after_confirmation(self):
        identity = {'pid': 21}
        with patch('localllm.qwen4.qwen4_release_compare.stock_screen'), \
                patch.object(L, 'hive_identity', return_value=(identity, G.LAN)) as proof, \
                patch.object(L, 'ready') as ready, patch.object(L, 'gpu_owner') as gpu, \
                patch.object(L, 'idle', side_effect=SafetyError('busy')):
            with self.assertRaisesRegex(SafetyError, 'busy'):
                S.llama_owned_idle('profiles/' + G.PROFILE, {1: {}})
            proof.assert_called_once_with(G)
            ready.assert_called_once_with(G, identity, G.LAN)
            gpu.assert_called_once_with(identity, all_cards=True)
        wrong = {'identity': {}, 'parent': {}, 'case': 'q4', 'endpoint': list(G.LAN), 'profile': N.PROFILE}
        with self.assertRaisesRegex(SafetyError, 'Wrong'):
            L.prove_process(G, wrong, normal=True)

    def test_probe_rejects_effort_downgrade_or_reused_or_unmatched_output(self):
        api = GlimmerAPI(*G.TRIAL)
        with patch.object(api, 'model'), patch.object(api, 'obj', return_value={'prompt': 'Reasoning strength: 256.'}):
            with self.assertRaisesRegex(RuntimeError, 'effort'):
                api.defaults()
        fake = Mock()
        fake.obj.return_value = {'tokens': [1] * 41055}
        fake.chat.return_value = {'timings': {'predicted_n': 256, 'cache_n': 8, 'prompt_n': 41070},
                                  'usage': {'prompt_tokens': 41070, 'completion_tokens': 256}, 'finish': 'length'}
        with self.assertRaisesRegex(RuntimeError, 'cold'):
            retrieval(fake, long=True)
        with self.assertRaisesRegex(RuntimeError, 'Unmatched'):
            speed(fake, 15)
        fake.chat.return_value['timings']['cache_n'] = 0
        with self.assertRaisesRegex(RuntimeError, 'speculative'):
            speed(fake, 15)
