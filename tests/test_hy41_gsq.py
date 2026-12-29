"""Small, GPU-hidden integrity fixtures. No downloads, real weights or Hive service."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from localllm.models.hy41 import assets as A, profile as P
from localllm.core.engine_safety import SafetyError
from scripts import hy41_gsq_intake as intake


class Gsq(unittest.TestCase):
    def test_source_and_companion_isolation(self):
        self.assertEqual(A.WEIGHTS, intake.ROOT)
        self.assertEqual(intake.GSQ, f'{A.REPOSITORY}/resolve/{A.REVISION}')
        self.assertEqual(intake.GCSA, f'{A.ADAPTER}/resolve/{A.ADAPTER_REVISION}')
        self.assertEqual(A.PINS[A.FIRST][0], intake.DERIVED_BYTES)
        self.assertNotIn(A.FIRST, intake.PINS)
        self.assertEqual(set(A.PINS).intersection(intake.PINS), {intake.TABLE, intake.VISION})
        for name in (intake.TABLE, intake.VISION):
            self.assertEqual(intake.PINS[name], (intake.GSQ, *A.PINS[name]))
        for source in ('intake.py', 'merge.py', 'rows.cpp'):
            self.assertIn('scripts/hy41_gsq_' + source, P.POLICIES)
        self.assertGreater(intake.FLOOR - intake.DERIVED_BYTES, 128 << 30)

    def test_no_intake_for_wrong_operator(self):
        with patch.object(intake.os, 'getuid', return_value=0), patch.object(intake, 'gate') as gate:
            with self.assertRaises(ValueError):
                intake.main()
            gate.assert_not_called()
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES='0'), patch.object(A.files, 'check_assets') as check:
            with self.assertRaises(SafetyError):
                A.verify(full=False)
            check.assert_not_called()

    def test_hash_renter_and_identity_are_independent_gates(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(A, 'WEIGHTS', Path(tmp)), \
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=''), patch.object(os, 'getuid', return_value=1000), \
                patch.object(os, 'geteuid', return_value=1000), patch.object(A.safety, 'docker_empty') as idle, \
                patch.object(A.files, 'checked_file', side_effect=lambda p, *a, **kw: p.stat()):
            data = b'first'
            path = Path(tmp) / 'model'
            path.write_bytes(data)
            with patch.object(A, 'PINS', {'model': (len(data), hashlib.sha256(data).hexdigest())}):
                A.verify(full=False)
                idle.assert_not_called()
                A.verify(full=True)
                self.assertGreaterEqual(idle.call_count, 2)
                idle.side_effect = SafetyError('rental')
                with self.assertRaisesRegex(SafetyError, 'rental'):
                    A.verify(full=True)
                idle.side_effect = None
                path.write_bytes(b'other')
                with self.assertRaisesRegex(SafetyError, 'pin failed'):
                    A.verify(full=True)
                path.write_bytes(data)
                replacement = path.with_suffix('.new')
                replacement.write_bytes(data)
                def replace_once():
                    if replacement.exists():
                        replacement.replace(path)
                idle.side_effect = replace_once
                with self.assertRaisesRegex(SafetyError, 'changed during verification'):
                    A.verify(full=True)


if __name__ == '__main__':
    unittest.main()
