"""Offline Hive bootstrap races, without contacting screen, a real miner or GPUs."""
from contextlib import ExitStack, nullcontext
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock, patch

from localllm.hive import llama_supervisor as L
from localllm.qwen4 import qwen4_release_compare as R


class HiveBootstrap(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        mock = lambda *a, **kw: stack.enter_context(patch.object(*a, **kw))
        screen = dict(pid=100, ppid=1, uid=0, sid=100, pgid=100, start_ticks=1000,
                      exe='/usr/bin/screen', cmd=['SCREEN', '-dm', '-c', '/hive/etc/screenrc.miner', 'bash'])
        self.shell = dict(screen, pid=101, ppid=100, sid=101, pgid=101, start_ticks=1001,
                          exe='/usr/bin/bash', cmd=['bash'])
        self.runner = dict(self.shell, pid=102, sid=102, pgid=102, start_ticks=1026,
                           cmd=['bash', '/hive/bin/miner-run', 'custom', '1'])
        sub = dict(self.runner, pid=103, ppid=102, start_ticks=1027)
        wrapper = dict(sub, pid=104, ppid=103, cmd=['bash', str(L.S.WRAPPER)])
        self.live = {p['pid']: p for p in (screen, self.shell, self.runner, sub, wrapper)}
        self.wraps = {104: wrapper}
        mock(L.E, 'proc', side_effect=self.live.get)
        mock(L.os, 'sysconf', return_value=100)
        self.boot = mock(L.time, 'clock_gettime', return_value=10.4)
        self.stop = mock(L, 'present', return_value=False)
        self.children = mock(Path, 'read_text', return_value='101 102 ')
        self.open = mock(os, 'pidfd_open', return_value=800)
        self.close = mock(os, 'close')
        self.poll = mock(L.select, 'poll').return_value.poll
        self.signal = mock(L.E, 'signal_identity', side_effect=AssertionError('no signal allowed'))
        self.screen = mock(L.subprocess, 'run', return_value=subprocess.CompletedProcess(
            [], 0, '100.miner  (Attached)\n', ''))

    def wait(self):
        L.wait_for_hive_bootstrap(self.wraps, lambda: False)

    def test_normal_window_closes_before_unmodified_stock_proof(self):
        def tick(_ms):
            del self.live[101]
            return [(800, L.select.POLLIN)]
        self.poll.side_effect = tick
        self.wait()
        self.screen.assert_not_called()
        self.open.assert_called_once_with(101)
        self.close.assert_called_once_with(800)
        self.signal.assert_not_called()
        with patch.object(Path, 'iterdir', return_value=[Path('/proc/102')]):
            self.children.return_value = '102 (bash) S 100 102 102'
            self.assertEqual(R.stock_screen(self.wraps), self.live[100])

    def test_duplicate_or_persistent_window_still_blocks_stock_command(self):
        self.children.return_value = '101 102 105'
        self.wait()
        self.open.assert_not_called()
        with patch.object(Path, 'iterdir', return_value=[Path('/proc/102'), Path('/proc/105')]):
            self.children.side_effect = ['102 (bash) S 100 102 102', '105 (other) S 100 105 105']
            with self.assertRaisesRegex(L.E.SafetyError, 'Unexpected stock'):
                R.stock_screen(self.wraps)

    def test_unknown_window_wrong_birth_or_uid_never_waited_on(self):
        for change in (dict(uid=1000), dict(cmd=['bash', '-i']), dict(exe='/usr/bin/python3'),
                       dict(start_ticks=1030), dict(ppid=3), dict(sid=102)):
            with self.subTest(change=change), self.assertRaises(L.E.SafetyError):
                self.live[101] = dict(self.shell, **change)
                self.wait()
        self.open.assert_not_called()

    def test_no_grace_period_for_a_running_screen_or_single_window(self):
        self.children.return_value = '102'
        self.wait()
        self.children.return_value = '101 102'
        self.boot.return_value = 300
        self.wait()
        self.open.assert_not_called()

    def test_cancellation_or_timeout_closes_pidfd_without_signalling(self):
        self.poll.return_value = []
        with self.assertRaisesRegex(L.E.SafetyError, 'cancelled'):
            L.wait_for_hive_bootstrap(self.wraps, lambda: True)
        self.stop.return_value = True
        with self.assertRaisesRegex(L.E.SafetyError, 'cancelled'):
            self.wait()
        self.stop.return_value = False
        with patch.object(L.time, 'monotonic', side_effect=[10, 14]), self.assertRaisesRegex(L.E.SafetyError, 'did not close'):
            self.wait()
        self.assertEqual(self.close.call_count, 3)
        self.signal.assert_not_called()

    def test_exit_race_is_not_adoption(self):
        self.open.side_effect = ProcessLookupError
        self.wait()
        self.close.assert_not_called()
        self.open.side_effect = lambda pid: self.live.update({101: dict(self.shell, start_ticks=1002)}) or 800
        with self.assertRaisesRegex(L.E.SafetyError, 'window changed'):
            self.wait()
        self.close.assert_called_once_with(800)
        self.poll.assert_not_called()

    def test_reparent_or_replacement_during_wait_refused(self):
        for change in (dict(ppid=1), dict(start_ticks=1031)):
            self.live[102] = self.runner
            self.poll.side_effect = lambda _ms: self.live.update({102: dict(self.runner, **change)}) or [(800, 1)]
            with self.assertRaisesRegex(L.E.SafetyError, 'ancestry changed'):
                self.wait()

    def test_hardware_or_renter_refusal_not_retried_after_wait(self):
        profile = Mock(STATE=Path('/unused'), LAN=('192.168.1.69', 8080))
        profile.need = L.need
        profile.authorize_activation.return_value = {'phase': 'normal-hive', 'case': 'test'}
        profile.RECIPE_KEY = 'case'
        self.stop.side_effect = lambda path: path == L.S.CUR_MINER
        with patch.object(L.os, 'geteuid', return_value=0), patch.object(L.signal, 'signal'), \
                patch.object(L.H, 'launch_reservation', return_value=nullcontext()), \
                patch.object(L.S, 'owned_wrappers', return_value=self.wraps), \
                patch.object(L, 'normal_gate', side_effect=L.E.SafetyError('rental')) as gate, \
                patch.object(L.Owned, 'start') as start, self.assertRaisesRegex(L.E.SafetyError, 'rental'):
            L.coordinate(profile)
        self.poll.assert_called_once()
        gate.assert_called_once_with(profile)
        profile.preflight.assert_not_called()
        start.assert_not_called()
