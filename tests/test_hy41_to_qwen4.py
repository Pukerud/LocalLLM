"""Disposable switches only. No sudo, network, GPU discovery or miner commands."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from localllm.hive import hive_profile_switch as S, switch_status as W
from scripts import hy41_to_qwen4 as C


class Check(unittest.TestCase):
    def test_check_has_no_lifecycle_path(self):
        svc = Mock()
        svc.m.L.present.return_value = False
        with patch.object(C, 'source', return_value='owner') as source, patch.object(C, 'metadata') as metadata, \
                patch.object(C, 'transfer', side_effect=AssertionError('mutation')):
            C.run(svc, False)
            self.assertEqual(source.call_count, 2)
            metadata.assert_called_once_with(svc.m, verify_release=False)
            with patch.object(C.sys.stdin, 'isatty', return_value=False), self.assertRaisesRegex(C.Hold, 'foreground'):
                C.run(svc, True)
            self.assertEqual(source.call_count, 2)
            source.side_effect = ['old', 'new']
            with patch.object(C.sys.stdin, 'isatty', return_value=True), patch.object(C.sys.stdout, 'isatty', return_value=True), \
                    patch.object(C.os, 'tcgetpgrp', return_value=os.getpgrp()), self.assertRaisesRegex(C.Hold, 'approval changed'):
                C.run(svc, True)
            svc.m.L.present.return_value = True
            with self.assertRaises(C.Hold):
                C.run(svc, True)

    def test_controller_verified_before_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kit = root / 'scripts/hy41-strata'
            files = ('localllm/a.py', 'scripts/hy41-strata/hive_service.py', 'hive_profile_switch.py',
                     'HostLLM.sh', 'hive-llm-miner/profile-menu.sh')
            for name in files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'original')
                path.chmod(0o644)
            values = dict.fromkeys(files, hashlib.sha256(b'original').hexdigest())
            digest = hashlib.sha256(json.dumps(values, sort_keys=True, separators=(',', ':')).encode('ascii')).hexdigest()
            real = Path.lstat
            def owned(p):
                fields = list(real(p))
                fields[4] = 0  # substitute the trusted owner, never actually run as root
                return os.stat_result(fields)
            with patch.object(Path, 'lstat', owned), patch.object(C, 'CONTROLLER', digest):
                C.sources(root, kit)
                for name in files:
                    (root / name).write_bytes(b'replacement')
                    with self.assertRaisesRegex(C.Hold, 'controller or selector'):
                        C.sources(root, kit)
                    (root / name).write_bytes(b'original')
                (kit / 'unexpected.so').touch()
                with self.assertRaisesRegex(C.Hold, 'Unexpected controller'):
                    C.sources(root, kit)

    def test_stock_only_accepts_a_single_confirmed_stop_or_start(self):
        m = Mock()
        m.S.miner_command.return_value = ['fixture']
        with patch.object(C.subprocess, 'Popen') as launch:
            child = launch.return_value
            child.returncode = 0
            with self.assertRaises(C.Hold):
                C.stock(m, 'restart')
            launch.assert_not_called()
            child.communicate.return_value = b'Sending Ctrl+C to screen session', None
            C.stock(m, 'stop', '60')
            m.S.miner_command.assert_called_once_with('stop', '60', guarded=True)
            child.communicate.assert_called_once_with(timeout=10)
            child.communicate.return_value = b'Starting', None
            C.stock(m, 'start')
            child.communicate.return_value = b'Starting: already running', None
            with self.assertRaises(C.Hold):
                C.stock(m, 'start')
            self.assertEqual(launch.call_count, 3)

    def test_metadata_does_not_launch_a_strata_executable_or_use_caller_gpu_settings(self):
        m = Mock()
        m.S.q4h.cpu_environment.return_value = {'CUDA_VISIBLE_DEVICES': ''}
        with patch.object(C.subprocess, 'run') as run:
            run.return_value = C.subprocess.CompletedProcess([], 0, b'metadata ready\n', b'')
            C.metadata(m, verify_release=True)
            cmd = run.call_args.args[0]
            self.assertNotIn('strata', (Path(a).name for a in cmd))
            self.assertIn('p.case_ready', cmd[-3])
            self.assertIn('p.C74.checked_payload(full=True)', cmd[-3])
            self.assertEqual(cmd[-2:], [C.CASE, 'verify'])
            self.assertEqual(run.call_args.kwargs['user'], 1000)
            self.assertEqual(run.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
            run.return_value.returncode = 1
            with self.assertRaises(C.Hold):
                C.metadata(m, verify_release=False)

    def test_busy_scheduler_socket_and_stale_zeroes(self):
        svc = Mock()
        m = svc.m
        m.H.active_api_connections.return_value = ''
        m.llama.PROFILE = S.hy41.PROFILE
        m.W.counts = W.counts
        svc.verify_api.return_value = (0, 0, 0, 0)
        data = dict(engine=dict(model=m.llama.PROFILE, version='0.1.97', max_context=1048576),
                    live=dict(state='idle', parallel=2, running=0, queued=0, waiting=0, admitting=0, outside_slots=0,
                              slots=[dict(slot=i, state='idle') for i in range(2)]))
        m.W.get.return_value = json.dumps(data)
        C.idle(svc, 'front', 'native')
        for change in (dict(queued=True), dict(admitting=1), dict(slots=[]), dict(running=1)):
            m.W.get.return_value = json.dumps(dict(data, live={**data['live'], **change}))
            with self.assertRaises(C.Hold):
                C.idle(svc, 'front', 'native')
        m.W.get.return_value = json.dumps(data)
        m.H.active_api_connections.side_effect = ['', 'new client']
        with self.assertRaises(C.Hold):
            C.idle(svc, 'front', 'native')
        m.H.active_api_connections.side_effect = None
        svc.verify_api.return_value = (0, 0, 1, 0)
        with self.assertRaises(C.Hold):
            C.idle(svc, 'front', 'native')


class Handoff(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.root = root
        def mock(obj, key, *args, **kw):
            return stack.enter_context(patch.object(obj, key, *args, **kw))
        self.svc = Mock()
        m = self.m = self.svc.m
        m.S = S
        m.llama.PROFILE = S.hy41.PROFILE
        m.STATE, m.package.LOCK = root, root / 'selector'
        m.files.checked_file.side_effect = lambda p, uid: p.lstat()
        m.seal.stamp.side_effect = W.stamp
        m.L.present.side_effect = os.path.lexists
        for path, mode in [(m.package.LOCK, 0o600), (root / 'lifecycle.lock', 0o644)]:
            path.touch(); path.chmod(mode)
        mock(C, 'INTENT', root / 'pending')
        mock(S, 'CURRENT', root / 'current')
        mock(S, 'CUR_MINER', root / 'cur_miner')
        mock(S, 'JOURNAL', root / 'journal')
        mock(S, 'SCRIPT_ROOT', root)
        m.H = S.hosting
        mock(m.H, 'ROOT', root)
        mock(m.H, 'STOP', root / 'STOP')
        mock(m.H, 'RUN', root / 'RUN')
        mock(m.H, 'service_state', return_value='active')
        mock(m.H, 'active_api_connections', return_value='')
        mock(m.H, 'gpu_jobs', return_value=[])
        mock(m.H, 'wait_idle')
        mock(S, 'docker_empty')
        mock(S, 'inspect_owned_workload', return_value={})
        mock(S, 'owned_wrappers', return_value={})
        mock(S, 'llm_processes', return_value=[])
        mock(S, 'package_current', return_value=True)
        mock(S, 'preflight_profile', side_effect=lambda name: self.events.append('Qwen inactive preflight'))
        mock(S.q4h, 'authorize_activation')
        mock(S.hy41, 'authorize_activation', side_effect=AssertionError('not a llama.cpp service'))
        from localllm.strata import strata_v0213_activation
        from localllm.qwen4 import qwen4_release_compare
        mock(strata_v0213_activation, 'hardware')
        mock(qwen4_release_compare, 'stock_screen')
        # The synthetic markers belong to the unprivileged test runner, not root.
        def fixture_marker():
            s = m.H.STOP.lstat()
            self.assertEqual(s.st_uid, os.getuid())
            self.assertEqual(m.H.STOP.read_bytes(), b'1\n')
            return [s.st_dev, s.st_ino, s.st_mtime_ns, s.st_size]
        mock(S, 'llama_marker', side_effect=fixture_marker)
        mock(S, 'run', side_effect=self.selector)
        mock(C, 'stock', side_effect=self.stock)
        mock(C, 'sources')
        mock(C.os, 'pidfd_open', side_effect=lambda pid: os.open(os.devnull, os.O_RDONLY))
        mock(C.select, 'select', side_effect=lambda fds, *a: (fds[:1] if self.events else [], [], []))
        S.CURRENT.symlink_to('profiles/' + S.hy41.PROFILE)
        m.H.RUN.touch()
        claim = root / 'claim'
        claim.touch()
        mark = W.stamp(S.CURRENT.lstat()), W.stamp(m.H.RUN.lstat())
        m.W.stamp.side_effect = W.stamp
        m.W.checkpoint.return_value = mark
        self.before = dict(family=[dict(pid=i) for i in range(7)], dest='normal', claim=claim,
                           stamp=W.stamp(claim.lstat()), proof=dict(approval='normal', release='release',
                                                               retained='retained', model='model', mark=mark))
        self.source = mock(C, 'source', return_value=self.before)
        mock(C, 'target', return_value='normal')
        self.svc.permission.return_value = 'normal'
        m.policy_hashes.return_value = C.POLICY
        m.inventory.side_effect = lambda x: x
        m.seal.release_stamp.return_value = 'release'
        m.seal.retained_stamp.return_value = 'retained'
        m.seal.model_stamp.return_value = 'model'
        self.events = []
        self.race = ''

    def stock(self, m, *args):
        self.assertTrue(C.INTENT.exists())
        self.assertFalse(S.JOURNAL.exists() or m.H.STOP.exists())
        self.events.append(args[0])
        if args == ('stop', '60'):
            m.H.RUN.unlink()
            if self.race == 'external restart':
                m.H.RUN.touch()
            if self.race == 'rental':
                m.E.docker_empty.side_effect = C.Hold('rental')
            if self.race == 'changed grant':
                self.svc.permission.return_value = 'changed'
        else:
            self.assertEqual(args, ('start',))
            self.assertEqual(os.readlink(S.CURRENT), 'profiles/' + C.TARGET)
            m.H.RUN.touch()

    def selector(self, argv, timeout):
        self.assertEqual(argv, [str(self.root / 'HostLLM.sh'), '--apply-hive-profile', C.TARGET])
        self.assertFalse(self.m.H.RUN.exists())
        self.assertTrue(S.JOURNAL.exists() and self.m.H.STOP.exists())
        self.events.append('select')
        if self.race == 'selector failed':
            raise C.Hold('selector failed')
        S.CURRENT.unlink()
        S.CURRENT.symlink_to('profiles/' + C.TARGET)
        if self.race == 'new RUN':
            self.m.H.RUN.touch()

    def test_exact_inactive_switch_one_stop_one_start(self):
        C.transfer(self.svc, self.before)
        self.assertEqual(self.events, ['stop', 'Qwen inactive preflight', 'select', 'start'])
        self.assertFalse(C.INTENT.exists() or S.JOURNAL.exists() or self.m.H.STOP.exists())
        self.assertTrue(self.m.H.RUN.exists() and self.before['claim'].is_file())

    def test_before_stop_changed_identity_is_inert(self):
        self.source.return_value = dict(self.before, token='replaced')
        with self.assertRaises(C.Hold):
            C.transfer(self.svc, self.before)
        self.assertEqual(self.events, [])
        self.assertFalse(C.INTENT.exists() or S.JOURNAL.exists())

    def test_client_returns_right_before_stop(self):
        self.m.H.active_api_connections.side_effect = ['', 'client']
        with self.assertRaises(C.Hold):
            C.transfer(self.svc, self.before)
        self.assertEqual(self.events, [])
        self.assertTrue(self.m.H.RUN.exists())
        self.assertFalse(C.INTENT.exists() or S.JOURNAL.exists() or self.m.H.STOP.exists())

    def test_new_run_no_duplicate_start_or_selection(self):
        self.race = 'external restart'
        with self.assertRaises(C.Hold):
            C.transfer(self.svc, self.before)
        self.assertEqual(self.events, ['stop'])
        self.assertTrue(self.m.H.RUN.exists() and C.INTENT.exists())

    def test_new_run_after_selection_no_extra_start(self):
        self.race = 'new RUN'
        with self.assertRaises(C.Hold):
            C.transfer(self.svc, self.before)
        self.assertEqual(self.events, ['stop', 'Qwen inactive preflight', 'select'])
        self.assertTrue(self.m.H.RUN.exists() and C.INTENT.exists())

    def test_failed_selection_leaves_hold_not_retry(self):
        self.race = 'selector failed'
        with self.assertRaises(C.Hold):
            C.transfer(self.svc, self.before)
        self.assertEqual(self.events, ['stop', 'Qwen inactive preflight', 'select'])
        self.assertTrue(C.INTENT.exists())
        self.assertEqual(os.readlink(S.CURRENT), 'profiles/' + S.hy41.PROFILE)

    def test_renter_after_stop_no_selection_or_start(self):
        self.race = 'rental'
        with self.assertRaises(C.Hold):
            C.transfer(self.svc, self.before)
        self.assertEqual(self.events, ['stop'])

    def test_grant_changed_after_stop_no_selection_or_start(self):
        self.race = 'changed grant'
        with self.assertRaises(C.Hold):
            C.transfer(self.svc, self.before)
        self.assertEqual(self.events, ['stop'])
