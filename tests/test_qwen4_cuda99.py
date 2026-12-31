"""Offline guard tests: no credentials, worker, GPU, stock command or real grant."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from localllm.core import hosting_lifecycle as H
from localllm.hive import switch_status as W
from localllm.qwen4 import qwen4_heretic_profile as P, release89_comparison as scoring
from localllm.strata import strata_launcher as L
from test_qwen4_tune89 import trial

V = P.C99


class Cuda99(unittest.TestCase):
    def test_fixed_loopback_only(self):
        ref = P.configuration(P.C74.OVERLAP, trial=True)
        cfg = P.configuration(V.CASE, trial=True)
        self.assertEqual({k for k in ref.keys() | cfg.keys() if ref.get(k) != cfg.get(k)},
                         {'cwd', 'lib_dirs', 'exe', 'env', 'draft_costs'})
        self.assertLessEqual(ref['env'].items(), cfg['env'].items())
        self.assertEqual(P.case_recipe(V.CASE), (4, 2, 2048, 32768, '8,20,32', 2, False, True))
        self.assertEqual((cfg['host'], cfg['port']), ('127.0.0.1', 18080))
        self.assertTrue(cfg['vision'] and not cfg['vision']['gpu'])
        self.assertNotIn('--mmap-experts', cfg['args'])
        self.assertEqual(P.case_runtime(V.CASE), (V.VERSION, V.SOURCE, V.ENGINE))
        env = P.serving_environment(P.case_state(V.CASE, True))
        self.assertEqual(env['STRATA_START_RETRIES'], '0')
        self.assertEqual(env['STRATA_EXTERNAL_LIFECYCLE'], '1')
        self.assertEqual(env['LD_LIBRARY_PATH'], str(V.PAYLOAD))
        self.assertEqual(env['STRATA_STATE_ROOT'], str(P.CUDA99_TRIAL_HOME))
        self.assertEqual(len(P.ALL_STATES), len(set(P.ALL_STATES)))
        for bad in (lambda: P.configuration(V.CASE), lambda: P.case_state(V.CASE, False),
                    lambda: P.contract(V.CASE), lambda: P.contract(V.CASE, trial=True),
                    lambda: V.configure(dict(ref, host='0.0.0.0')),
                    lambda: V.configure(dict(ref, drafting='mtp'))):
            with self.assertRaises(P.SafetyError):
                bad()

    def test_no_engine_or_controller_substitution(self):
        for name in V.PREIMAGES:
            with self.assertRaises(P.SafetyError):
                V.patched(name, b'changed')
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='0'):
            with self.assertRaises(P.SafetyError):
                V.cpu_probe({})
        record = dict(profile=P.PROFILE, source_commit=V.SOURCE, recipe=V.CASE, runtime_version=V.VERSION,
                      hive_commissioning=True, port=18080,
                      allowed_executables=[str(P.PYTHON.resolve()), str(V.ENGINE), str(P.VISION)])
        self.assertTrue(L.qwen4_release_family(record))
        for key, value in [('port', 8080), ('hive_commissioning', False), ('source_commit', P.C74.SOURCE),
                           ('runtime_version', P.C89.VERSION), ('recipe', P.C89.NATIVE),
                           ('allowed_executables', ['py', str(P.C74.ENGINE), 'vision'])]:
            self.assertFalse(L.qwen4_release_family(dict(record, **{key: value})))

    def test_separate_finite_permission_requires_unchanged_reference(self):
        with patch.object(P.F, 'digest', return_value='f'*64):
            reference = P.contract(P.C74.OVERLAP)
            with patch.object(P, 'checked_json', return_value=reference):
                grant = P.commissioning_contract(V.CASE, 600, boot_id='test')
                self.assertEqual(grant['phase'], 'hive-commissioning')
                self.assertEqual(grant['configurations'], {V.CASE: P.configuration(V.CASE, trial=True)})
                self.assertIn('localllm/qwen4/qwen4_cuda99.py', grant['policy'])
                self.assertIn('localllm/qwen4/cuda99_telemetry.py', grant['policy'])
                self.assertNotIn('localllm/qwen4/cuda99_telemetry.py', reference['policy'])
                self.assertNotEqual(V.claim_path(grant), V.claim_path(dict(grant, boot='other')))
                with patch.object(P, 'authorize_activation', return_value=grant):
                    with self.assertRaises(P.SafetyError):
                        W.target(P.PROFILE)
                reference['phase'] = 'hive-commissioning'
                with self.assertRaises(P.SafetyError):
                    P.commissioning_contract(V.CASE, 600, boot_id='test')

    def test_attempt_exclusive_and_bound_to_run_and_token(self):
        grant = dict(case=V.CASE, phase='hive-commissioning')
        real = Path.lstat
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, claim = root/'run', root/'claim'
            run.touch(mode=0o600)
            def owned(path):
                info = real(path)
                if path not in (run, claim):
                    return info
                return type('Metadata', (), dict(st_uid=0, st_mode=info.st_mode, st_nlink=info.st_nlink,
                                                 st_ctime_ns=info.st_ctime_ns, st_ino=info.st_ino,
                                                 st_dev=info.st_dev, st_size=info.st_size))()
            with patch.object(H, 'RUN', run), patch.object(H, 'STOP', root/'stop'), \
                    patch.object(V, 'claim_path', return_value=claim), patch.object(Path, 'lstat', owned), \
                    patch.object(os, 'geteuid', return_value=0), patch.object(W, 'checkpoint', return_value=(1, 2)):
                V.attempt(grant, 'a'*64, create=True)
                V.attempt(grant, 'a'*64)
                with self.assertRaises(FileExistsError):
                    V.attempt(grant, 'a'*64, create=True)
                with self.assertRaises(P.SafetyError):
                    V.attempt(grant, 'b'*64)
                run.rename(root/'old')
                run.touch(mode=0o600)
                with self.assertRaises(P.SafetyError):
                    V.attempt(grant, 'a'*64)

    def test_identical_scoring_with_explicit_version(self):
        a, b = trial('baseline', 1), trial()
        previous = scoring.tuning_decision(a, b)
        b['version'] = b['high']['version'] = V.VERSION
        with self.assertRaises(ValueError):
            scoring.tuning_decision(a, b)
        self.assertEqual(previous, scoring.tuning_decision(a, b, version=V.VERSION))
        b['high']['scores'][1]['numeric'] = False
        self.assertFalse(scoring.tuning_decision(a, b, version=V.VERSION)['eligible'])
        b['rounds'][0]['short']['p'] += 1
        with self.assertRaises(ValueError):
            scoring.tuning_decision(a, b, version=V.VERSION)
