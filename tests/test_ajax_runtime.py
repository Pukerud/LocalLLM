"""Synthetic payloads and AF_UNIX socket pairs only; no worker, package or GPU access."""
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch

from localllm.hive import ajax_profile as profile
from scripts import ajax_runtime as r


class Runtime(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.src, self.dst = self.base / 'source', self.base / 'dest'
        self.src.mkdir()
        for name in r.TOP:
            (self.src / name).mkdir()
        (self.src / 'app/tool').write_bytes(b'example')
        (self.src / 'app/tool').chmod(0o700)
        (self.src / 'router/tool').symlink_to('../app/tool')
        (self.src / 'router/stub').write_bytes(b'test')
        self.engine = self.base / 'local'
        self.engine.mkdir()
        (self.engine / 'llama-server').write_bytes(b'local')
        self.raw = r.describe(self.src)
        self.plan = r.plan(self.raw, r.digest(self.raw))
        self.entries = r.with_engine(self.plan, {'llama-server': (5, r.digest(b'local'))})
        stream = io.BytesIO()
        r.serve(self.src, self.plan, stream)
        self.payload = stream.getvalue()

    def copy(self, payload):
        left, right = socket.socketpair()
        errors = []

        def data():
            with right:
                try:
                    r.receive(right, io.BytesIO(payload), self.entries, self.engine)
                except Exception as exc:
                    errors.append(exc)

        thread = threading.Thread(target=data)
        thread.start()
        try:
            with left:
                r.assemble(self.dst, self.entries, left, lambda: None)
        finally:
            thread.join(timeout=3)
            self.assertFalse(thread.is_alive())
        self.assertFalse(errors)

    def test_descriptor_copy_and_readback_use_the_ordinary_seal(self):
        self.copy(self.payload)
        self.assertEqual(self.payload, b'exampletest')  # No transport of the engine.
        self.assertEqual((self.dst / 'cuda/llama-server').read_bytes(), b'local')
        self.assertNotEqual((self.dst / 'cuda/llama-server').stat().st_ino, (self.engine / 'llama-server').stat().st_ino)
        for full in (False, True):
            measured = r.fingerprint(self.dst, self.entries, uid=os.getuid(), full=full, tick=lambda: None)
            self.assertEqual(measured, profile.tree(self.dst, owner=os.getuid()))
        with self.assertRaises(FileExistsError):
            self.copy(self.payload)

    def test_changed_bytes_links_extras_and_modes_refused(self):
        self.copy(self.payload)
        def refused():
            with self.assertRaises(ValueError):
                r.fingerprint(self.dst, self.entries, uid=os.getuid(), full=True, tick=lambda: None)
        stub = self.dst / 'router/stub'
        stub.chmod(0o644)
        refused()
        stub.write_bytes(b'fake')
        stub.chmod(0o444)
        refused()
        stub.chmod(0o600)
        stub.write_bytes(b'test')
        stub.chmod(0o444)
        alias = self.dst / 'router/tool'
        alias.unlink()
        alias.symlink_to('../..')
        refused()
        alias.unlink()
        alias.symlink_to('../app/tool')
        (self.dst / 'unexpected').touch()
        refused()

    def test_pin_checked_before_parsing_and_no_traversal(self):
        with patch.object(json, 'loads', side_effect=AssertionError('parsed unverified input')), self.assertRaises(ValueError):
            r.plan(self.raw, 'invalid')
        for row in (['../etc', 'dir', 0, ''], ['/tmp', 'dir', 0, ''], ['app', 'dir', 0, ''],
                    ['app/tool/escape', 'file', 1, 'a' * 64], ['router/tool/file', 'dir', 0, ''],
                    ['router/back', 'link', 5, '../..'], ['app/link', 'link', 4, '/etc'],
                    ['app/too', 'file', 1 << 40, 'a' * 64], ['app/cache.pyc', 'file', 1, 'a' * 64],
                    ['cuda/another', 'file', 1, 'a' * 64]):
            raw = json.dumps([*json.loads(self.raw), row]).encode()
            with self.subTest(row=row), self.assertRaises(ValueError):
                r.plan(raw, r.digest(raw))
        with self.assertRaises(ValueError):
            r.with_engine(self.plan, {'../../outside': (1, 'a' * 64)})

    def test_bad_late_hash_does_not_finish(self):
        with self.assertRaises(ValueError):
            self.copy(self.payload[:-1] + b'!')
        self.assertTrue(self.dst.exists())
        self.assertEqual(self.dst.stat().st_mode & 0o777, 0o700)

    def test_bad_local_source_aborts(self):
        (self.engine / 'llama-server').write_bytes(b'other')
        with self.assertRaises(ValueError):
            self.copy(self.payload)

    def test_extra_data_not_accepted(self):
        with self.assertRaises(ValueError):
            self.copy(self.payload + b'extra')

    def test_guard_while_writer_blocked(self):
        admin, child = socket.socketpair()
        with admin, child:
            def check():
                if (self.dst / 'app/tool').exists():
                    raise RuntimeError('client')
            with self.assertRaisesRegex(RuntimeError, 'client'):
                r.assemble(self.dst, self.entries, admin, check)
        self.assertTrue(self.dst.exists())
        self.assertFalse((self.dst / 'cuda').exists())

    def test_rate_and_disk_boundaries(self):
        with patch.object(r.time, 'monotonic', return_value=0), patch.object(r.time, 'sleep') as sleep:
            r.Throttle()(1 << 20)
            sleep.assert_called_once_with(1 / 64)
        with patch.object(r, 'MAX_BYTES', 10), self.assertRaises(ValueError):
            r.plan(self.raw, r.digest(self.raw))
