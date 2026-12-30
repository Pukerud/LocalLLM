"""No Docker, device, server, or worker access; synthetic container identity only."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from localllm.core import engine_safety as E, hosting_lifecycle as H
from localllm.hive import switch_status as W
from localllm.models.hy41 import assets, audio, profile

CID = 'a' * 64
PS = CID + '\n'
START = '2026-01-01T00:00:00Z'
INSTANCE = hashlib.sha256((CID + '\t' + START).encode()).hexdigest()


def inspect(cid=CID, start=START, **changes):
    fields = {**audio.EXPECTED, **changes}
    return '\t'.join([cid, start, *(json.dumps(v) for v in fields.values())]) + '\n'


class AudioRunner(unittest.TestCase):
    def setUp(self):
        pin = patch.object(audio, 'INSTANCE', INSTANCE)
        pin.start()
        self.addCleanup(pin.stop)

    def test_local_daemon_only_and_empty(self):
        for uid in (0, 1000):
            with patch.object(os, 'geteuid', return_value=uid), \
                    patch.object(E, 'command_output', side_effect=['', PS, inspect(), PS]) as run:
                audio.docker_clear()
                self.assertEqual(run.call_count, 1)
                audio.docker_clear()
                prefix = (['/usr/bin/sudo', '-n'] if uid else []) + ['/usr/bin/docker', '--host=unix:///var/run/docker.sock']
                self.assertEqual([call.args[0] for call in run.call_args_list], [
                    [*prefix, *audio.PS], [*prefix, *audio.PS],
                    [*prefix, 'inspect', '--type=container', '--format', audio.FORMAT, CID], [*prefix, *audio.PS]])

    def test_no_partial_names_replacement_restart_or_race(self):
        other = 'b' * 64
        for replies in ([E.SafetyError('unknown')], [' '], [CID[:12] + '\n'], [PS + PS],
                        [PS + other + '\n'], [PS, ''], [PS, inspect() + inspect()], [PS, E.SafetyError('unknown')],
                        [PS, inspect(other)], [other + '\n', inspect(other)], [PS, inspect(start=START + '1')],
                        [PS, inspect(), PS + other + '\n'], [PS, inspect(), ''], [PS, inspect(), E.SafetyError('unknown')]):
            with patch.object(E, 'command_output', side_effect=replies), self.assertRaises(E.SafetyError):
                audio.docker_clear()

    def test_inspect_is_exact_and_typed(self):
        for field, expected in audio.EXPECTED.items():
            bad = 0 if type(expected) is bool else False if expected == 0 else 'other'
            with self.subTest(field=field), patch.object(E, 'command_output', side_effect=[
                    PS, inspect(**{field: bad}), PS]), self.assertRaises(E.SafetyError):
                audio.docker_clear()

    def test_normal_hive_only_stop_and_admission_still_win(self):
        with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
            root = Path(d)
            (root / 'run').touch()
            (root / 'current').symlink_to('profiles/' + profile.PROFILE)
            for obj, key, name in ((H, 'RUN', 'run'), (H, 'STOP', 'stop'), (W, 'CURRENT', 'current'), (W, 'JOURNAL', 'journal')):
                stack.enter_context(patch.object(obj, key, root / name))
            stack.enter_context(patch.object(H, 'read_lease', return_value=None))
            admission = stack.enter_context(patch.object(H, 'service_state', return_value='active'))
            stack.enter_context(patch.object(E, 'docker_empty', side_effect=E.SafetyError('strict')))
            with self.assertRaisesRegex(E.SafetyError, 'strict'):
                W.checkpoint(profile.PROFILE)
            with self.assertRaises(E.SafetyError):
                W.checkpoint('other', hy41_normal=True)
            def check():
                with patch.object(E, 'command_output', side_effect=[PS, inspect(), PS]):
                    return W.checkpoint(profile.PROFILE, hy41_normal=True)
            self.assertTrue(check())
            admission.return_value = 'inactive'
            with self.assertRaises(E.SafetyError):
                check()
            admission.return_value = 'active'
            H.STOP.touch()
            self.assertIsNone(check())

    def test_normal_full_audit_still_checks_inputs_and_new_work(self):
        data = b'synthetic'
        with tempfile.TemporaryDirectory() as tmp, patch.object(assets, 'WEIGHTS', Path(tmp)), \
                patch.object(assets, 'PINS', {'model': (len(data), hashlib.sha256(data).hexdigest())}), \
                patch.object(assets.files, 'checked_file', side_effect=lambda p, *a, **kw: p.stat()), \
                patch.object(os, 'getuid', return_value=1000), patch.object(os, 'geteuid', return_value=1000), \
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=''), patch.object(audio, 'audit_gate') as gate, \
                patch.object(E, 'docker_empty', side_effect=E.SafetyError('strict')):
            path = Path(tmp) / 'model'
            path.write_bytes(data)
            with self.assertRaisesRegex(E.SafetyError, 'strict'):
                assets.verify(full=True)
            gate.assert_not_called()
            assets.verify(full=True, normal_strata=True)
            self.assertGreaterEqual(gate.call_count, 2)
            gate.side_effect = [None, E.SafetyError('rental')]
            with self.assertRaisesRegex(E.SafetyError, 'rental'):
                assets.verify(full=True, normal_strata=True)
            gate.side_effect = None
            path.write_bytes(data.upper())
            with self.assertRaisesRegex(E.SafetyError, 'pin failed'):
                assets.verify(full=True, normal_strata=True)

    def test_audit_rejects_gpu_jobs_even_with_reviewed_container(self):
        with patch.object(H, 'RUN') as run, patch.object(H, 'STOP') as stop, \
                patch.object(H, 'service_state', return_value='active'), patch.object(H, 'gpu_jobs', return_value=[]) as jobs, \
                patch.object(E, 'command_output', side_effect=[PS, inspect(), PS] * 3):
            stop.exists.return_value = stop.is_symlink.return_value = run.is_symlink.return_value = False
            run.is_file.return_value = True
            run.lstat.return_value.st_uid = 0
            audio.audit_gate()
            jobs.return_value = [object()]
            with self.assertRaises(E.SafetyError):
                audio.audit_gate()
            stop.exists.return_value = True
            jobs.return_value = []
            with self.assertRaises(E.SafetyError):
                audio.audit_gate()


if __name__ == '__main__':
    unittest.main()
