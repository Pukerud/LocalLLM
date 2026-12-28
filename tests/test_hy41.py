"""Offline HY4 contract and menu checks. No service or network access."""
import copy
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from localllm.core.engine_safety import SafetyError
from localllm.hive import hive_profile_switch as S, hostllm_menu as M, switch_status as W
from localllm.models.hy41 import profile as P
from localllm.models.hy41 import assets as A


class Hy41(unittest.TestCase):
    def test_native_per_slot_not_half_the_trained_window(self):
        for ep in (P.LAN, P.TRIAL):
            args = P.argv(P.CASE, ep)
            for flag, value in [('--ctx-size', '2097152'), ('--kv-unified-per-slot', '1048576'),
                                ('--parallel', '2'), ('--host', ep[0]), ('--port', str(ep[1])),
                                ('--fit', 'off'), ('--cache-type-k', 'q8_0'), ('--cache-type-v', 'q8_0'),
                                ('-m', str(A.WEIGHTS / A.FIRST)), ('--ple', str(A.WEIGHTS / A.ENGRAM)),
                                ('--mmproj', str(A.WEIGHTS / A.VISION)), ('--alias', P.PROFILE)]:
                self.assertEqual(args.count(flag), 1)
                self.assertEqual(args[args.index(flag) + 1], value)
            for flag in ('--kv-unified', '--no-kv-unified-preempt', '--no-context-shift', '--no-slots',
                         '--no-ui-mcp-proxy', '--no-mmproj-offload', '--no-op-offload', '--metrics'):
                self.assertIn(flag, args)
            self.assertNotIn('*', args)
        self.assertEqual(P.LAN, ('192.168.1.69', 8080))
        self.assertEqual(P.TRIAL, ('127.0.0.1', 18080))
        self.assertEqual(P.SLOTS * P.CTX, 2097152)
        target = W.target(P.PROFILE)
        self.assertEqual((target.context, target.slots, target.endpoint), (1048576, 2, P.LAN))
        for case, ep in ((P.CASE, ('0.0.0.0', 8080)), ('single', P.LAN)):
            with self.assertRaises(SafetyError):
                P.argv(case, ep)

    def test_compact_q3_pack_and_balanced_expert_sets(self):
        self.assertEqual(P.PROFILE, 'hy4.1-flash-unbound-q3_k_m')
        self.assertEqual(sum(size for size, _ in A.PINS.values()), 115235265088)
        for i, name in enumerate((A.FIRST, A.SECOND), 1):
            self.assertTrue(name.endswith(f'-NKQ-Q3_K_M-{i:05d}-of-00002.gguf'))
        self.assertTrue(A.VISION.endswith('-BF16.gguf'))
        self.assertTrue(A.ENGRAM.endswith('-IQ4_NL.gguf'))
        args = P.argv(P.CASE, P.LAN)
        self.assertEqual(args[args.index('--tensor-split') + 1], '10,11,11,11')
        table, experts = args[args.index('--override-tensor') + 1].split(',')
        self.assertEqual(table, 'per_layer_token_embd=CPU')
        self.assertTrue(experts.endswith('=CPU'))
        for op in ('up', 'gate', 'down'):
            cpu = {i for i in range(1, 42) if re.search(experts[:-4], f'blk.{i}.ffn_{op}_exps.weight')}
            self.assertEqual(cpu, set(P.HOST_BLOCKS))
            cuts = (1, 10, 21, 32, 42)
            self.assertEqual([len(set(range(a, b)) - cpu) for a, b in zip(cuts, cuts[1:])], [4, 6, 5, 5])
        self.assertIsNone(re.search(experts[:-4], 'blk.14.ffn_down_shexp.weight'))
        self.assertIsNone(re.search(experts[:-4], 'blk.14.attn_output.weight'))

    def test_all_files_and_both_engine_sources_are_bound(self):
        self.assertEqual(set(A.PINS), {A.FIRST, A.SECOND, A.VISION, A.ENGRAM})
        for size, digest in A.PINS.values():
            self.assertGreater(size, 10**9)
            self.assertRegex(digest, r'^[0-9a-f]{64}$')
        self.assertEqual(P.digest(P.REPO / 'scripts/hy41-pool.patch'), P.PATCH)
        script = (P.REPO / 'scripts/build_hy41.sh').read_text()
        self.assertIn(P.COMMIT, script)
        self.assertIn(P.PATCH, script)
        with patch.object(P, 'SEAL', Path(__file__).resolve()):
            c = P.contract()
        self.assertEqual(set(c['models']), set(A.PINS))
        self.assertTrue(set(P.POLICIES).issubset(c['policy_sha256']))
        self.assertIn('localllm/hive/llama_supervisor.py', c['policy_sha256'])

    def test_no_approval_no_inspection_and_no_handoff(self):
        self.assertEqual(S.prepared_profile_module(P.PROFILE), P)
        self.assertTrue(S.llama_handoff(P.PROFILE, 'profiles/' + M.QWEN4))
        self.assertTrue(S.llama_handoff(M.GLIMMER, 'profiles/' + P.PROFILE))
        with patch.object(P, 'authorize_activation', side_effect=FileNotFoundError), \
                patch.object(S, 'inspect_owned_workload') as inspect, patch.object(S, 'run') as run:
            self.assertIsNone(M.llama_authorized(P))
            with self.assertRaises(FileNotFoundError):
                S.switch_profile(P.PROFILE)
            inspect.assert_not_called()
            run.assert_not_called()

    def test_exact_loopback_and_lan_grants(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(P, 'SEAL', Path(__file__).resolve()), \
                patch.object(P, 'TRIAL_APPROVAL', Path(tmp) / 'trial'), patch.object(P, 'APPROVAL', Path(tmp) / 'lan'), \
                patch.object(P, 'checked_json') as load:
            normal = P.contract()
            trial = P.contract(expires=int(time.monotonic()) + 180)
            P.TRIAL_APPROVAL.touch()
            load.return_value = trial
            self.assertEqual(P.authorize_activation(), trial)
            self.assertIsNone(M.llama_authorized(P))
            for wrong in (normal, dict(trial, boot_sha256='wrong'), dict(trial, expires_monotonic=0),
                          dict(trial, argv=normal['argv'])):
                load.return_value = wrong
                with self.assertRaises(SafetyError):
                    P.authorize_activation()
            P.APPROVAL.touch()
            with self.assertRaisesRegex(SafetyError, 'Conflicting'):
                P.authorize_activation()
            P.TRIAL_APPROVAL.unlink()
            load.return_value = normal
            self.assertEqual(M.llama_authorized(P), P.CASE)
            for key in ('--ctx-size', '--kv-unified-per-slot', '--parallel', '--mmproj', '--ple'):
                bad = copy.deepcopy(normal)
                bad['argv'][bad['argv'].index(key) + 1] = '1'
                load.return_value = bad
                with self.assertRaises(SafetyError):
                    P.authorize_activation()
            for key in ('models', 'policy_sha256', 'runtime_seal_sha256', 'case'):
                load.return_value = {**normal, key: None}
                with self.assertRaises(SafetyError):
                    P.authorize_activation()


if __name__ == '__main__':
    unittest.main()
