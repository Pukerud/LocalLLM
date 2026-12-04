"""CPU regression for the package layout and old Hive command paths."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from localllm import layout
from localllm.core import engine_safety
from localllm.qwen4 import qwen4_heretic_profile


class RepositoryLayout(unittest.TestCase):
    def test_installed_imports_share_the_real_module(self):
        import engine_safety as installed_safety
        import qwen4_heretic_profile as installed_qwen4

        self.assertIs(installed_safety, engine_safety)
        self.assertIs(installed_qwen4, qwen4_heretic_profile)
        self.assertEqual(qwen4_heretic_profile.REPO, layout.REPO)

    def test_compatibility_cli_and_menu_work_from_another_directory(self):
        calls = [('hosting_lifecycle.py', 'lease-path'),
                 ('qwen4_heretic_strata_launcher.py', '--help'),
                 ('scripts/run.py', 'menu', '--help')]
        with tempfile.TemporaryDirectory() as directory:
            for script, *args in calls:
                completed = subprocess.run([sys.executable, '-B', str(layout.REPO / script), *args],
                                           cwd=directory, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
                                           capture_output=True, text=True, timeout=10)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertTrue(completed.stdout)

    def test_binding_hashes_do_not_follow_renamed_or_substituted_sources(self):
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        hashes = layout.source_hashes(qwen4_heretic_profile.POLICIES, digest)
        for name in ('localllm/layout.py', 'qwen4_hive_supervisor.py',
                     'localllm/qwen4/qwen4_hive_supervisor.py'):
            self.assertEqual(hashes[name], digest(layout.REPO / name))
        with self.assertRaises(ValueError):
            layout.source_hashes(['../engine_safety.py'], digest)
        with self.assertRaises(ValueError):
            layout.source_hashes(['localllm/layout.py'], digest)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'localllm').mkdir()
            (root / 'localllm/__init__.py').write_text('pass\n')
            (root / 'localllm/layout.py').symlink_to(layout.REPO / 'localllm/layout.py')
            with self.assertRaises(ValueError):
                layout.source_hashes([], digest, repo=root)
