"""Synthetic readings only. No service, hardware query, or permission necessary."""
from contextlib import redirect_stdout
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import mock_open, patch

from localllm.core.engine_safety import SafetyError
from localllm.qwen4 import cuda99_telemetry as telemetry
from localllm.qwen4 import qualify_qwen4_heretic as Q
from localllm.qwen4 import qwen4_heretic_strata_launcher as launcher


class Resources(unittest.TestCase):
    def setUp(self):
        self.events = []

    def sample(self, *, ram=24576, free=4096, temp=78, disk=128):
        reading = dict(ram_available_mib=ram, gpu_free_mib=[6500, free, 8000, 6700],
                       temp_c=[50, 60, 55, temp], untrusted='not for logs')
        fs = SimpleNamespace(f_bavail=disk << 18, f_frsize=4096)
        with patch.object(Q, 'resource_snapshot', return_value=reading) as snapshot, \
                patch.object(telemetry.os, 'statvfs', return_value=fs) as statvfs:
            try:
                return telemetry.benchmark_sample(self.events.append)
            finally:
                snapshot.assert_called_once_with()
                statvfs.assert_called_once_with('/home/user')

    def test_margin_crossings_are_diagnostics_not_stops(self):
        self.assertEqual(self.sample()['warnings'], [])
        self.assertEqual(self.events, [])
        for fields, reason in [({'ram': 24575}, 'ram'), ({'free': 4095}, 'vram'), ({'temp': 79}, 'temperature')]:
            with self.subTest(reason=reason):
                row = self.sample(**fields)
                self.assertEqual(row['warnings'], [reason])
                self.assertEqual(row['stop'], [])
                self.assertEqual(self.events[-1], 'RESOURCE_WARNING ' + json.dumps(row, separators=(',', ':')))
        row = self.sample(ram=12288, free=768, temp=79)
        self.assertEqual(row['warnings'], ['ram', 'vram', 'temperature'])
        self.assertNotIn('untrusted', row)
        self.assertEqual(len(self.events), 4)

    def test_hard_stops_identify_exact_sample_and_every_reason(self):
        for fields, reason in [({'ram': 12287}, 'ram'), ({'free': 767}, 'vram'), ({'free': 24577}, 'vram'),
                               ({'temp': 0}, 'temperature'), ({'temp': 80}, 'temperature'), ({'disk': 127}, 'disk')]:
            with self.subTest(fields=fields), self.assertRaises(SafetyError):
                self.sample(**fields)
            self.assertEqual(json.loads(self.events[-1].split(' ', 1)[1])['stop'], [reason])
        with self.assertRaises(SafetyError):
            self.sample(ram=10000, free=111, temp=83, disk=127)
        name, raw = self.events[-1].split(' ', 1)
        self.assertEqual(name, 'RESOURCE_STOP')
        self.assertEqual(json.loads(raw), dict(ram_mib=10000, vram_free_mib=[6500, 111, 8000, 6700],
                         temp_c=[50, 60, 55, 83], disk_bytes=127 << 30, warnings=[],
                         stop=['ram', 'vram', 'temperature', 'disk']))

    def test_invalid_or_missing_inventory_is_not_a_warning(self):
        for row in ([5000]*3, [5000]*5, [5000, 5000, 'private', 5000], [5000, True, 5000, 5000]):
            with self.assertRaises(SafetyError):
                telemetry.runtime(30000, row, [56]*4, report=self.events.append)
        self.assertEqual(self.events, ['RESOURCE_STOP invalid four-GPU telemetry']*4)
        with patch.object(Q, 'resource_snapshot', side_effect=SafetyError('unavailable')), \
                self.assertRaisesRegex(SafetyError, 'unavailable'):
            telemetry.benchmark_sample(self.events.append)

    def launch_check(self, *, ram, free, temp, startup=False, trial=True):
        out = io.StringIO()
        with patch.object(launcher.E, 'command_output', return_value=f'{free}, {temp}\n'*4) as smi, \
                patch('builtins.open', mock_open(read_data=f'MemAvailable: {ram * 1024} kB\n')), redirect_stdout(out):
            launcher.capacity(startup, qualification=trial)
            smi.assert_called_once()
        return out.getvalue()

    def test_trial_and_normal_have_same_live_limits(self):
        for trial in (False, True):
            log = self.launch_check(ram=12288, free=768, temp=79, trial=trial)
            self.assertEqual('RESOURCE_WARNING' in log, trial)
            for vals in [(12287, 6500, 53), (25000, 767, 60), (25000, 6500, 80)]:
                with self.assertRaises(SafetyError):
                    self.launch_check(ram=vals[0], free=vals[1], temp=vals[2], trial=trial)

    def test_startup_is_not_a_measurement(self):
        self.launch_check(ram=112*1024, free=23700, temp=78, startup=True)
        for vals in [(112*1024-1, 23700, 78), (112*1024, 23699, 78), (112*1024, 23700, 79)]:
            with self.assertRaises(SafetyError):
                self.launch_check(ram=vals[0], free=vals[1], temp=vals[2], startup=True)
        self.launch_check(ram=96*1024, free=23700, temp=79, startup=True, trial=False)
