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
                                ('--fit', 'off'), ('--cache-type-k', 'q4_0'), ('--cache-type-v', 'q4_0'),
                                ('--chat-template-file', str(P.CHAT)), ('--reasoning-format', 'deepseek'),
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

    def test_engram_startup_memory_guard(self):
        limit = 112 * 1024**2
        P.check_start_ram(f'MemAvailable: {limit} kB\n')
        for text in ('', f'MemFree: {limit} kB', f'MemAvailable: {limit-1} kB', f'MemAvailable: {limit} kB\n' * 2):
            with self.assertRaises(SafetyError):
                P.check_start_ram(text)

    def test_gsq_derivative_and_all_routed_experts_on_gpu(self):
        self.assertEqual(P.PROFILE, 'hy4.1-flash-gsq-rco-q3_k_s-gcsa')
        for retired in ('hy4.1-flash-unbound-q8_0', 'hy4.1-flash-unbound-iq2_m'):
            self.assertNotIn(retired, S.PREPARED_PROFILES)
        self.assertEqual(sum(size for size, _ in A.PINS.values()), 198353767200)
        self.assertEqual(A.FIRST, 'Hy4.1-flash-GSQ-RCO-Q3_K_S-GCSA-F16.gguf')
        self.assertEqual(A.PINS[A.FIRST][1], '68417bea153634a0a72ab263adc0bd7eca0908f20c9bd49ebc281838b348bb50')
        self.assertTrue(A.VISION.endswith('-Q8_0.gguf'))
        self.assertTrue(A.ENGRAM.endswith('-BF16.gguf'))
        args = P.argv(P.CASE, P.LAN)
        self.assertEqual(args[args.index('--tensor-split') + 1], '12,11,10,10')
        self.assertEqual(args[args.index('--gpu-layers') + 1], 'all')
        self.assertEqual(args[args.index('--ubatch-size') + 1], '32')
        self.assertEqual(args[args.index('--spec-type') + 1], 'none')
        self.assertNotIn('--lora', args)
        self.assertEqual(args[args.index('--load-mode') + 1], 'mmap')
        self.assertEqual(args[args.index('--lazy-mode') + 1], 'auto')
        self.assertIn('--no-repack', args)
        self.assertEqual(args.count('--override-tensor'), 1)
        table, first, last = args[args.index('--override-tensor') + 1].split(',')
        self.assertEqual(table, 'per_layer_token_embd=CPU')
        for override, layer, gpu in [(first, 12, 'CUDA0'), (last, 32, 'CUDA3')]:
            pattern, device = override.split('=')
            self.assertEqual(device, gpu)
            moved = [(i, op) for i in range(1, 42) for op in ('up', 'gate', 'down')
                     if re.search(pattern, f'blk.{i}.ffn_{op}_exps.weight')]
            self.assertEqual(moved, [(layer, 'up'), (layer, 'gate')])
        self.assertNotIn('--cpu-moe', args)
        self.assertNotIn('--n-cpu-moe', args)

    def test_all_files_and_both_engine_sources_are_bound(self):
        self.assertEqual(set(A.PINS), {A.FIRST, A.VISION, A.ENGRAM})
        for size, digest in A.PINS.values():
            self.assertGreater(size, 700_000_000)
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

    def test_off_adapter_is_pinned_and_does_not_replace_original(self):
        import hashlib
        key = b'tokenizer.chat_template'
        source = b'original template'
        marker = len(key).to_bytes(8, 'little') + key + (8).to_bytes(4, 'little')
        header = b'GGUF' + marker + len(source).to_bytes(8, 'little') + source
        with self.assertRaises(SafetyError):
            P.template.derive(header)
        with patch.object(P.template, 'SOURCE_SHA256', hashlib.sha256(source).hexdigest()), \
                patch.object(P.template, 'SHA256', hashlib.sha256(P.template.PREFIX + source).hexdigest()):
            self.assertEqual(P.template.derive(header + b'other'), P.template.PREFIX + source)
            for malformed in (b'', header[:-1], header + marker, header[:-1] + b'x'):
                with self.assertRaises(SafetyError):
                    P.template.derive(malformed)
        with patch.object(P.files, 'checked_file', return_value=Path(__file__).stat()), \
                patch.object(P, 'digest', return_value='wrong'), patch.object(P.subprocess, 'run') as run:
            with self.assertRaisesRegex(SafetyError, 'template seal'):
                P.preflight(offline=True)
            run.assert_not_called()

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
            for key in ('--ctx-size', '--kv-unified-per-slot', '--parallel', '--mmproj', '--ple',
                        '--override-tensor', '--tensor-split', '--cache-type-k', '--cache-type-v', '--chat-template-file'):
                bad = copy.deepcopy(normal)
                bad['argv'][bad['argv'].index(key) + 1] = '1'
                load.return_value = bad
                with self.assertRaises(SafetyError):
                    P.authorize_activation()
            for key in ('models', 'policy_sha256', 'runtime_seal_sha256', 'chat_template_sha256',
                        'case', 'repository', 'revision', 'adapter', 'adapter_revision'):
                load.return_value = {**normal, key: None}
                with self.assertRaises(SafetyError):
                    P.authorize_activation()


if __name__ == '__main__':
    unittest.main()
