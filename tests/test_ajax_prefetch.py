"""Offline Ajax-only online intake. No root, worker, miner commands or publisher."""
from contextlib import contextmanager, nullcontext, redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import ajax_prefetch as fetch
from scripts.ajax_prefetch import A, admin, files, lib, op
from localllm.core.engine_safety import SafetyError


def idle():
    return {'time': 400, 'engine': {'model': op.QWEN, 'version': '0.1.74', 'max_context': 1048576},
            'totals': {'requests': 0}, 'requests': [], 'live': {'state': 'idle', 'parallel': 4, 'phase': None,
            'running': 0, 'queued': 0, 'admitting': 0, 'waiting': 0, 'outside_slots': 0,
            'slots': [{'slot': i, 'state': 'idle'} for i in range(4)]}}


class Gates(unittest.TestCase):
    def setUp(self):
        self.mock(fetch.stock, 'stock', side_effect=AssertionError('No miner operations'))
        self.mock(op.E, 'command_output', side_effect=AssertionError('Real worker access'))

    def mock(self, module, attr, **kwargs):
        p = patch.object(module, attr, **kwargs)
        self.addCleanup(p.stop)
        return p.start()

    def test_scope_and_disk(self):
        models = lib.catalog()
        model = models[-1]
        self.mock(lib, 'metadata', return_value=None)
        free = self.mock(lib, 'free_space', return_value=lib.FLOOR + 12860025577)
        item = fetch.inventory()
        self.assertEqual(item.model, model)
        self.assertEqual(item.remaining, 12860025577)
        free.return_value -= 1
        with self.assertRaises(SafetyError):
            fetch.inventory()
        free.return_value += 1
        source = self.mock(lib, 'catalog')
        for sub in (replace(model, number=25), replace(model, manual='OFFLINE'),
                    replace(model, assets=model.assets[:-1]), replace(model, assets=(
                    replace(model.assets[0], source='https://huggingface.co/wrong'), *model.assets[1:]))):
            source.return_value = [sub]
            with self.assertRaises(SafetyError):
                fetch.inventory()
        source.return_value = models[:-1]
        with self.assertRaises(ValueError):
            fetch.inventory()

    def test_strict_idle_freshness_and_accounting(self):
        v = idle()
        self.assertEqual(fetch.idle_count(json.dumps(v), 400), 0)
        v.update(requests=[{'time': 280}], totals={'requests': 1})
        self.assertEqual(fetch.idle_count(json.dumps(v), 400), 1)
        bad = [dict(v, requests=r) for r in ([], [{'time': 281}], [{'time': True}], [{'time': 10}] * 2)]
        bad.extend([dict(v, time=390), dict(v, engine=dict(v['engine'], version='0.1.99'))])
        for key in ('running', 'waiting', 'admitting', 'queued', 'outside_slots', 'phase'):
            bad.append(dict(v, live=dict(v['live'], **{key: 1})))
        for wrong in (False, 1, 4):
            slots = [{'state': 'idle', 'slot': wrong}, *v['live']['slots'][1:]]
            bad.append(dict(v, live=dict(v['live'], slots=slots)))
        for case in bad:
            with self.assertRaises(SafetyError):
                fetch.idle_count(json.dumps(case), 400)
        with self.assertRaises(SafetyError):
            fetch.idle_count('{"time":400,' + json.dumps(v)[1:], 400)

    def test_conflicting_state_or_background_terminal(self):
        check = self.mock(admin, 'absent', return_value=True)
        tty = self.mock(os, 'isatty', return_value=True)
        self.mock(os, 'tcgetpgrp', return_value=os.getpgrp())
        fetch.staging_only()
        for path in (A.COMMISSION, A.PENDING, A.ROOT, A.STATE, admin.package.ROOT / 'profiles' / A.PROFILE):
            check.side_effect = lambda p: p != path
            with self.assertRaises(SafetyError):
                fetch.staging_only()
        check.side_effect = None
        tty.return_value = False
        with self.assertRaises(SafetyError):
            fetch.staging_only()

    def test_owner_client_rental_request_and_lock_changes(self):
        watch = object.__new__(fetch.Watch)
        watch.deadline = time.monotonic() + 40
        watch.extra = ('owner', 'receipt', 0)
        watch.locks = ('locks',)
        watch.last_full = time.monotonic()
        job = {'exe': str(op.S.q4h.C74.ENGINE)}
        watch.family = {1: job}
        self.mock(fetch, 'staging_only')
        self.mock(fetch, 'lock_ids', return_value=watch.locks)
        self.mock(op.E, 'proc', return_value=job)
        self.mock(op.H, 'gpu_jobs', return_value=[job])
        self.mock(op.L, 'resources', return_value={'temp_c': [50] * 4})
        self.mock(op.H, 'RUN').lstat.return_value.st_ctime = 10
        self.mock(time, 'time', return_value=400)
        self.mock(admin, 'live_marker', return_value='owner')
        self.mock(op.H, 'active_api_connections', return_value='')
        self.mock(op.W, 'get', return_value=json.dumps(idle()))
        self.mock(lib, 'free_space', return_value=lib.FLOOR)
        watch.last_gpu = 0
        watch.check()
        next_request = dict(idle(), requests=[{'time': 260}], totals={'requests': 1})
        for fn, value in [(op.H.active_api_connections, 'client'), (op.H.gpu_jobs, [job, job]),
                          (admin.live_marker, 'replacement'), (op.E.proc, None), (fetch.lock_ids, ()),
                          (op.W.get, None), (op.W.get, json.dumps(next_request)), (lib.free_space, None)]:
            saved = fn.return_value
            fn.return_value = value
            watch.last_gpu = 0
            with self.assertRaises(SafetyError):
                watch.check()
            fn.return_value = saved
        admin.live_marker.side_effect = SafetyError('rental')
        with self.assertRaisesRegex(SafetyError, 'rental'):
            watch.check()

    def test_blocked_read_still_checks_and_refuses(self):
        watch = Mock()
        watch.check.side_effect = SafetyError('rental')
        a, b = socket.socketpair()
        with a, b, patch.object(fetch, 'POLL', .005), self.assertRaisesRegex(SafetyError, 'rental'):
            fetch.receive(a, watch, time.monotonic() + 2)
        watch.check.assert_called_once()

    @unittest.skipUnless(os.getuid() == 1000 and hasattr(os, 'pidfd_open'), 'unprivileged Linux fixture')
    def test_only_direct_child_stops_during_stalled_network_read(self):
        # Run a real disposable child which has no files or network operations.
        # We already run as UID1000; do not ask for a credential change in tests.
        launch = fetch.subprocess.Popen
        children = []
        def same_uid(argv, **kwargs):
            self.assertEqual(kwargs.pop('user'), 1000)
            self.assertEqual(kwargs.pop('group'), 1000)
            self.assertEqual(kwargs.pop('extra_groups'), [])
            self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
            self.assertEqual(kwargs['env']['NVIDIA_VISIBLE_DEVICES'], 'void')
            children.append(launch(argv, **kwargs))
            return children[-1]
        self.mock(fetch.subprocess, 'Popen', side_effect=same_uid)
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / 'child.py'
            entry.write_text('''import socket, sys, time
s = socket.socket(fileno=int(sys.argv[2]))
s.sendall(b'R')
if s.recv(1) != b'R': sys.exit(2)
time.sleep(12)
''')
            w = Mock()
            w.m.parent_link.return_value = None
            w.check.side_effect = [None, SafetyError('new client')]
            with patch.multiple(fetch, PYTHON=str(Path(sys.executable).resolve()), SIDE=Path(tmp), ENTRY=entry), \
                    self.assertRaisesRegex(SafetyError, 'new client'):
                fetch.run(w)
            self.assertEqual(len(children), 1)
            self.assertEqual(children[0].returncode, -fetch.signal.SIGTERM)

    def test_commit_rechecks_locked_and_rejects_client(self):
        w = object.__new__(fetch.Watch)
        w.locks = ('lifecycle', 'selector')
        seen = []
        @contextmanager
        def locked():
            seen.append('lock')
            try:
                yield w.locks
            finally:
                seen.append('release')
        w.check = Mock(side_effect=SafetyError('client'))
        self.mock(admin, 'reservation', side_effect=locked)
        self.mock(admin, 'unused', side_effect=lambda paths: seen.append(paths))
        a, b = socket.socketpair()
        with b:
            b.sendall(b'C')
            with a, self.assertRaisesRegex(SafetyError, 'client'):
                fetch.supervise(a, w)
            self.assertEqual(b.recv(1), b'')
        self.assertEqual(seen, ['lock', {A.DATA}, 'release'])
        w.check.assert_called_once_with(full=True)

    def test_lost_or_expired_commit_permission(self):
        a, b = socket.socketpair()
        with a, b:
            permit = fetch.Permit(a)
            with self.assertRaises(SafetyError):
                permit.live()
            permit.commit_until = time.monotonic() + 4
            permit.live()
            b.close()
            with self.assertRaises(SafetyError):
                permit.live()

    def test_lost_ack_or_duplicate_publication(self):
        for data in (b'C!', b'C.C', b'!'):
            w = Mock()
            w.publication.side_effect = nullcontext
            a, b = socket.socketpair()
            with a, b:
                b.sendall(data)
                with self.assertRaises((SafetyError, ValueError)):
                    fetch.supervise(a, w)
            self.assertLessEqual(w.publication.call_count, 1)


class Reply(io.BytesIO):
    def __init__(self, body, start=0):
        super().__init__(body[start:])
        self.status = 206 if start else 200
        self.headers = {'Content-Range': f'bytes {start}-{len(body) - 1}/{len(body)}'}


@unittest.skipUnless(os.getuid() == 1000, 'disposable UID1000 storage only')
class Data(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.body = b'tiny offline fixture'
        pins = {n: (len(self.body), hashlib.sha256(self.body).hexdigest()) for n in A.PINS}
        self.swap(lib, 'SHARE', root)
        self.swap(lib, 'FLOOR', 1024)
        self.swap(A, 'DATA', root / 'models')
        self.swap(A, 'PINS', pins)
        self.swap(files, 'BLOCK', 8)
        self.swap(files, 'check_owner', Mock())
        self.swap(files.request, 'build_opener', Mock(side_effect=AssertionError('No network')))
        self.get = Mock(side_effect=lambda asset, start: Reply(self.body, start))
        self.swap(files, 'response', self.get)
        self.model = lib.catalog()[-1]
        self.first = self.model.assets[0]
        self.swap(fetch, 'inventory', lambda: lib.scan(self.model))
        self.output = redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def swap(self, module, name, value):
        p = patch.object(module, name, value)
        p.start()
        self.addCleanup(p.stop)

    def transfer(self):
        events = []
        failed = []
        @contextmanager
        def publish():
            events.append('enter')
            self.assertTrue(all(a.part.exists() and not a.path.exists() for a in self.model.assets))
            yield
            self.assertTrue(all(a.path.exists() and not a.part.exists() for a in self.model.assets))
            events.append('exit')
        w = SimpleNamespace(publication=publish, check=lambda **kw: None)
        a, b = socket.socketpair()
        def review():
            try:
                with a:
                    fetch.supervise(a, w)
            except BaseException as exc:
                failed.append(exc)
        thread = threading.Thread(target=review, daemon=True)
        thread.start()
        with b:
            b.settimeout(5)
            fetch.fetch(fetch.Permit(b))
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(failed, [])
        return events

    def test_yield_preserve_and_manual_exact_range_resume_then_verify_only(self):
        guard = Mock()
        def check(**kw):
            if self.first.part.exists() and self.first.part.stat().st_size:
                raise SafetyError('client')
        guard.tick.side_effect = check
        with self.assertRaisesRegex(SafetyError, 'client'):
            fetch.fetch(guard)
        self.assertEqual(self.first.part.read_bytes(), self.body[:8])
        self.assertFalse(self.first.path.exists())
        guard.ask.assert_not_called()
        self.get.reset_mock()
        self.assertEqual(self.transfer(), ['enter', 'exit'])
        self.assertEqual(self.get.call_args_list[0].args, (self.first, 8))
        self.assertEqual(self.get.call_count, 19)
        self.assertEqual(len(fetch.profile.stamps()), 19)
        self.get.reset_mock()
        self.assertEqual(self.transfer(), [])
        self.get.assert_not_called()

    def test_bad_last_hash_never_publishes_first(self):
        self.get.side_effect = lambda a, start: Reply(self.body if a != self.model.assets[-1] else b'x' * len(self.body))
        guard = Mock()
        with self.assertRaisesRegex(SafetyError, 'SHA-256'):
            fetch.fetch(guard)
        guard.ask.assert_not_called()
        self.assertTrue(all(a.part.exists() and not a.path.exists() for a in self.model.assets))

    def test_readback_checks_bytes_not_size(self):
        self.transfer()
        self.first.path.write_bytes(b'x' * len(self.body))
        guard = Mock()
        with self.assertRaisesRegex(SafetyError, 'read-back'):
            fetch.fetch(guard)
        guard.ask.assert_not_called()

    def test_no_network_or_publication_with_existing_storage_lock(self):
        with files.directory(lib.SHARE) as fd:
            fetch.fcntl.flock(fd, fetch.fcntl.LOCK_EX | fetch.fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                fetch.fetch(Mock())
        self.get.assert_not_called()
        self.assertFalse(A.DATA.exists())
