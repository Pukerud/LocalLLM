"""Synthetic commissioning failures; no leases, Hive, real releases or models."""
from contextlib import ExitStack, contextmanager, nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from localllm.core.engine_safety import SafetyError
from localllm.hive import model_storage as files
from scripts import ajax as op
from scripts.ajax import A, P, V, W


class Installation(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        root = Path(enter(TemporaryDirectory()))
        self.root = root
        for name in ('STATE', 'PENDING', 'APPROVAL', 'COMMISSION', 'SPENT'):
            enter(patch.object(A, name, root / name))
        A.STATE.mkdir()
        enter(patch.object(V, 'RECORD', A.STATE / 'receipt'))
        enter(patch.object(P, 'control_json', side_effect=lambda p, **kw: json.loads(p.read_bytes())))
        enter(patch.object(P, 'safe_dir'))
        enter(patch.object(P, 'package'))
        self.ready = None
        self.grant = {'phase': 'normal-hive', 'case': P.CASE}
        self.trial = {'phase': 'initial-hive', 'start': 10, 'contract': self.grant,
                      'boot': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
        self.clock = enter(patch.object(P.time, 'monotonic_ns', return_value=11))
        self.contract = enter(patch.object(P, 'contract', return_value=self.grant))
        issued = V.create(A.COMMISSION, self.trial)
        self.mark = ((1, 2, 3), (4, 5, issued[2]))
        self.cold = enter(patch.object(op, 'cold', return_value=('stock', self.mark[0], 'boot')))
        self.capacity = enter(patch.object(V, 'capacity'))
        self.docker = enter(patch.object(op.E, 'docker_empty'))
        enter(patch.object(op.E, 'command_output', side_effect=AssertionError('No host commands')))
        enter(patch.object(op.H, 'service_state', return_value='active'))
        enter(patch.object(op.H, 'RUN', root / 'RUN'))
        enter(patch.object(op.H, 'STOP', root / 'STOP'))
        enter(patch.object(op.S, 'CUR_MINER', root / 'miner'))
        for mod, attr in ((op.stock, 'stock'), (op, 'choose'), (op, 'quiet_stop'), (op, 'live'),
                          (op.P, 'preflight'), (op.S.q4h, 'preflight'), (op.E, 'signal_identity')):
            enter(patch.object(mod, attr, side_effect=AssertionError('Inspection only')))
        self.locks = []
        for name in ('lifecycle', 'selector'):
            path = root / name
            path.touch()
            self.locks.append((path, W.stamp(path.lstat())))
        enter(patch.object(op.guard, 'reservation', side_effect=lambda: nullcontext(self.locks)))
        self.check = V.launch_permission(self.mark, V.boot_claim(self.mark), lambda: self.ready)

    def expire(self):
        self.clock.return_value = self.trial['start'] + P.WINDOW_NS

    def test_idle_requires_mature_receipt_quiet_time_and_unchanged_authority(self):
        states = {r: {'parent': {'pid': 1}} for r in P.ROLES}
        record = V.create(V.RECORD, {'proof': self.mark, 'name': 'run-synthetic', 'roles': states})
        approval = V.create(A.APPROVAL, self.grant)
        counts = {'active': 0, 'last_work_ns': 0, 'agent_requests': 0, 'ajax-router': 0, 'ajax-think-router': 0}
        with ExitStack() as stack:
            enter = stack.enter_context
            enter(patch.object(V, 'owner', return_value=(self.mark, {}, {})))
            enter(patch.object(P, 'Service'))
            enter(patch.object(V.L, 'prove_process', return_value={}))
            enter(patch.object(op.S, 'belongs_to_wrapper', return_value=True))
            enter(patch.object(op.S, 'inspect_owned_workload', return_value={}))
            enter(patch.object(op.S, 'llm_processes', return_value=[{}]))
            enter(patch.object(V, 'checks', return_value=counts))
            enter(patch.object(W, 'drained', return_value=True))
            enter(patch.object(op.H, 'active_api_connections', return_value=False))
            status = enter(patch.object(V, 'local', return_value=counts.copy()))
            now = enter(patch.object(V.time, 'time_ns', return_value=record[2] + 120_000_000_000 - 1))
            with self.assertRaisesRegex(SafetyError, 'two minutes after'):
                V.idle_owner()
            now.return_value += 1
            self.assertEqual(V.idle_owner()[-1], (approval, W.stamp(V.claim_path(self.mark).lstat()), record))
            counts['agent_requests'] = 1
            for last in (0, 11):
                counts['last_work_ns'] = last
                status.return_value = counts.copy()
                with self.assertRaisesRegex(SafetyError, 'Close Agent'):
                    V.idle_owner()
            self.clock.return_value = 120_000_000_011
            V.idle_owner()
            status.return_value['active'] = 1
            with self.assertRaisesRegex(SafetyError, 'Close Agent'):
                V.idle_owner()

            def replace(*_):
                clone = self.root / 'replacement'
                V.create(clone, self.grant)
                clone.replace(A.APPROVAL)
                return counts.copy()
            status.side_effect = replace
            with self.assertRaisesRegex(SafetyError, 'owner changed'):
                V.idle_owner()

    def test_late_promotion_never_extends_expired_permit(self):
        self.assertEqual(self.check(), self.grant)
        self.ready = V.create(V.RECORD, {'proof': self.mark, 'roles': dict.fromkeys(P.ROLES)})
        V.create(A.APPROVAL, self.grant)
        self.expire()
        with self.assertRaisesRegex(SafetyError, 'window'):
            self.check()

    def test_cannot_promote_with_partial_roles(self):
        self.ready = V.create(V.RECORD, {'proof': self.mark, 'roles': {'model': {}, 'router': {}}})
        V.create(A.APPROVAL, self.grant)
        with self.assertRaisesRegex(SafetyError, 'partial'):
            self.check()

    def test_preexisting_run_cannot_consume_new_window(self):
        old = (self.mark[0], (7, 8, self.mark[1][2] - 1))
        with self.assertRaisesRegex(SafetyError, 'fresh Hive RUN'):
            V.launch_permission(old, V.boot_claim(old), lambda: None)

    def test_disk_only_receipt_cannot_promote(self):
        V.create(V.RECORD, {'proof': self.mark, 'roles': dict.fromkeys(P.ROLES)})
        V.create(A.APPROVAL, self.grant)
        with self.assertRaisesRegex(SafetyError, 'Unexpected Ajax server receipt'):
            self.check()

    def test_replaced_server_receipt_is_not_ours(self):
        record = {'proof': self.mark, 'roles': dict.fromkeys(P.ROLES)}
        self.ready = V.create(V.RECORD, record)
        replacement = self.root / 'new'
        V.create(replacement, record)
        replacement.replace(V.RECORD)
        V.create(A.APPROVAL, self.grant)
        with self.assertRaisesRegex(SafetyError, 'receipt changed'):
            self.check()

    def test_replaced_normal_grant_after_promotion(self):
        self.ready = V.create(V.RECORD, {'proof': self.mark, 'roles': dict.fromkeys(P.ROLES)})
        V.create(A.APPROVAL, self.grant)
        self.assertEqual(self.check(), self.grant)
        self.expire()
        replacement = self.root / 'new'
        V.create(replacement, self.grant)
        replacement.replace(A.APPROVAL)
        with self.assertRaisesRegex(SafetyError, 'authority changed'):
            self.check()

    def test_normal_run_refuses_a_new_commission_or_replaced_grant(self):
        window = self.root / 'held'
        A.COMMISSION.rename(window)
        V.create(A.APPROVAL, self.grant)
        mark = (self.mark[0], (7, 8, self.mark[1][2]))
        check = V.launch_permission(mark, V.boot_claim(mark), lambda: None)
        self.assertEqual(check(), self.grant)
        window.rename(A.COMMISSION)
        with self.assertRaisesRegex(SafetyError, 'Unexpected installation'):
            check()
        A.COMMISSION.rename(window)
        replacement = self.root / 'new'
        V.create(replacement, self.grant)
        replacement.replace(A.APPROVAL)
        with self.assertRaisesRegex(SafetyError, 'approval changed'):
            check()

    def test_replaced_window_same_contents(self):
        clone = self.root / 'window-copy'
        V.create(clone, self.trial)
        clone.replace(A.COMMISSION)
        with self.assertRaisesRegex(SafetyError, 'grant changed'):
            self.check()
        self.expire()
        with self.assertRaisesRegex(SafetyError, 'claim'):
            op.review_expired(None)

    def test_replaced_run_claim_same_contents(self):
        clone = self.root / 'claim-copy'
        V.create(clone, {'case': P.CASE})
        clone.replace(V.claim_path(self.mark))
        with self.assertRaisesRegex(SafetyError, 'claim changed'):
            self.check()
        self.expire()
        with self.assertRaisesRegex(SafetyError, 'claim'):
            op.review_expired(None)

    def test_expired_partial_start_review_never_changes_state(self):
        with self.assertRaisesRegex(SafetyError, 'still open'):
            op.review_expired(None)
        self.expire()
        def evidence():
            return {p: (W.stamp(p.lstat()), p.read_bytes()) for p in self.root.rglob('*') if p.is_file()}
        before = evidence()
        with patch('builtins.print') as message:
            op.review_expired(None)
        self.assertIn('No recovery', message.call_args.args[0])
        self.assertEqual(self.cold.call_count, 2)
        self.capacity.assert_called_with(startup=True, returning=True)
        self.assertEqual(before, evidence())
        with self.assertRaisesRegex(SafetyError, 'commissioning'):
            op.transaction(None, 'select', A.PROFILE, op.QWEN)

    def test_silent_api_is_not_cold_evidence(self):
        self.expire()
        self.cold.side_effect = SafetyError('leftover browser')
        with self.assertRaisesRegex(SafetyError, 'leftover'):
            op.review_expired(None)
        self.capacity.assert_not_called()

    def test_recovery_requires_drain_both_times(self):
        self.expire()
        self.cold.side_effect = [self.cold.return_value, SafetyError('another Hive run')]
        with self.assertRaisesRegex(SafetyError, 'another Hive'):
            op.review_expired(None)

    def test_torn_lock_or_renter_on_recheck(self):
        self.expire()
        self.docker.side_effect = [None, SafetyError('rental')]
        with self.assertRaisesRegex(SafetyError, 'rental'):
            op.review_expired(None)
        self.docker.side_effect = None
        replacement = self.root / 'new'
        replacement.touch()
        replacement.replace(self.locks[1][0])
        with self.assertRaisesRegex(SafetyError, 'lock changed'):
            op.review_expired(None)

    def test_never_ignore_other_runs_pending_or_serving_state(self):
        self.expire()
        for path in (A.PENDING, A.APPROVAL, V.RECORD, op.H.RUN, op.H.STOP, op.S.CUR_MINER):
            path.touch()
            with self.subTest(path=path.name), self.assertRaises(SafetyError):
                op.review_expired(None)
            path.unlink()
        V.boot_claim((self.mark[0], (7, 8, 9)))
        with self.assertRaisesRegex(SafetyError, 'claim'):
            op.review_expired(None)

    def test_wrong_boot_or_non_integral_start(self):
        for change in ({'boot': 'other'}, {'start': True}, {'start': -1}, {'extra': 1}):
            A.COMMISSION.write_text(json.dumps({**self.trial, **change}))
            with self.assertRaisesRegex(SafetyError, 'installation record'):
                P.installation_record()


class Admission(unittest.TestCase):
    def test_control_records_reject_ambiguous_metadata(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'test'
            path.touch(mode=0o600)
            original = P.F.checked_file
            def fixture(p, uid, **kwargs):
                self.assertEqual(uid, 0)
                return original(p, os.getuid(), **kwargs)
            with patch.object(P.F, 'checked_file', side_effect=fixture):
                path.write_text('{"claim":[1,2,"ok"]}')
                self.assertEqual(P.control_json(path, private=True), {'claim': [1, 2, 'ok']})
                for raw in ('{"x":{"a":0,"a":1}}', '{"x":[true]}', '{"y":2.0}', '{"x":NaN}',
                            '{"x":null}', '[]', ' ' * 65536):
                    path.write_text(raw)
                    with self.assertRaises(SafetyError):
                        P.control_json(path, private=True)

    def test_exact_installed_profile_stable_links_and_executable_modes(self):
        with TemporaryDirectory() as d, ExitStack() as stack:
            root = Path(d)
            dest = root / 'profiles' / A.PROFILE
            dest.mkdir(parents=True)
            bundle = root / 'operator'
            bundle.mkdir()
            for name in P.hive.FILES:
                for folder in (dest, bundle):
                    (folder / name).write_text(name)
                    (folder / name).chmod(0o755 if name.endswith('.sh') else 0o644)
                (root / name).symlink_to('current/' + name)
            selector = root / 'profile-menu-v2.sh'
            selector.touch(mode=0o755)
            (root / 'hive-llm-miner').mkdir()
            (root / 'hive-llm-miner/profile-menu.sh').touch()
            for obj, key, value in ((P.hive, 'ROOT', root), (P, 'MENU', root), (P, 'BUNDLE', bundle)):
                stack.enter_context(patch.object(obj, key, value))
            stack.enter_context(patch.object(P.hive, 'trusted_layout'))
            stack.enter_context(patch.object(P, 'safe_dir'))
            stack.enter_context(patch.object(op.S, 'flight_sheet_current', return_value=True))
            P.package()
            for path in (dest / 'h-run.sh', selector):
                path.chmod(0o644)
                with self.assertRaises(SafetyError):
                    P.package()
                path.chmod(0o755)
            link = root / 'h-run.sh'
            link.unlink()
            link.symlink_to('another/h-run.sh')
            with self.assertRaises(SafetyError):
                P.package()

    def test_unpinned_empty_adapter_directory_is_not_part_of_release(self):
        with TemporaryDirectory() as d, patch.object(A, 'DATA', Path(d)), patch.object(P, 'safe_dir'):
            for name in A.PINS:
                file = A.DATA / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            (A.DATA / 'router/extra').mkdir()
            with self.assertRaisesRegex(SafetyError, 'Unpinned'):
                P.stamps()

    def test_short_final_request_or_lost_terminal_refuses_cli(self):
        mark = ((1, 2, 3), (4, 5, 6))
        before = ('stock', ((mark, 'socket', 'grant'), 'token', 4), {})
        with patch.object(op, 'live', return_value=before), patch.object(W, 'checkpoint', return_value=mark), \
                patch.object(op.H, 'active_api_connections', return_value=False), patch.object(op.E, 'docker_empty'), \
                patch.object(op.L, 'present', return_value=False), patch.object(op, 'qwen_count', return_value=5) as count, \
                patch.object(os, 'isatty', return_value=False), patch.object(op.stock, 'stock') as cli:
            with self.assertRaisesRegex(SafetyError, 'New Qwen4 activity'):
                op.quiet_stop(None, op.QWEN, before, ())
            count.return_value = 4
            with self.assertRaisesRegex(SafetyError, 'operator terminal'):
                op.quiet_stop(None, op.QWEN, before, ())
            cli.assert_not_called()

    def test_ajax_final_browser_or_authority_change_refuses_stop(self):
        before = ('mark', {'active': 0, 'last_work_ns': 2, 'agent_requests': 0,
                           'ajax-router': 0, 'ajax-think-router': 0}, 'grant')
        with patch.object(P, 'control_json'), patch.object(V, 'receipt_dir', return_value=Path('dummy')), \
                patch.object(V, 'authority', return_value='grant') as authority, patch.object(V, 'local') as private, \
                patch.object(op.H, 'active_api_connections', return_value=False):
            private.return_value = before[1].copy()
            op.last_activity(A.PROFILE, before)
            for change in ({'active': 1}, {'last_work_ns': 3}):
                private.return_value = {**before[1], **change}
                with self.assertRaisesRegex(SafetyError, 'New Ajax activity'):
                    op.last_activity(A.PROFILE, before)
            for change in ({'active': False}, {'ajax-router': 0.0}, {'extra': 0}):
                private.return_value = {**before[1], **change}
                with self.assertRaisesRegex(SafetyError, 'activity unavailable'):
                    op.last_activity(A.PROFILE, before)
            private.return_value = before[1].copy()
            authority.return_value = 'another approval'
            with self.assertRaisesRegex(SafetyError, 'authority'):
                op.last_activity(A.PROFILE, before)

    def test_loading_uses_startup_margins_but_not_empty_card_requirement(self):
        values = {'ram_mib': 24576, 'temp_c': [78] * 4, 'vram_free_mib': [3072] * 4}
        disk = SimpleNamespace(free=(130 << 30) + 1)
        with patch.object(V.L, 'resources', return_value=values) as read, patch.object(V.shutil, 'disk_usage', return_value=disk):
            V.capacity(loading=True)
            read.assert_called_once_with(startup=False)
            for change in ({'temp_c': [79] * 4}, {'temp_c': [0] * 4}, {'ram_mib': 24575}):
                read.return_value = {**values, **change}
                with self.assertRaises(SafetyError):
                    V.capacity(loading=True)
            read.return_value = values
            disk.free -= 1
            with self.assertRaises(SafetyError):
                V.capacity(loading=True)
            V.capacity()
            disk.free = 128 << 30
            with self.assertRaises(SafetyError):
                V.capacity()
            disk.free = 131 << 30
            values['ram_mib'] = (112 << 10) - 1
            with self.assertRaises(SafetyError):
                V.capacity(startup=True, returning=True)
            values['ram_mib'] += 1
            V.capacity(startup=True, returning=True)

    def test_transfer_identity_pins_both_locks_before_preflight(self):
        with TemporaryDirectory() as d, patch.object(op, 'stock') as stock, patch.object(op.S, 'CURRENT') as current, \
                patch.object(op.L, 'present', return_value=False), patch.object(os, 'readlink', return_value='profiles/' + op.QWEN):
            current.lstat.return_value = SimpleNamespace(st_uid=0, st_dev=1, st_ino=2, st_ctime_ns=3)
            stock.target.return_value = 'reviewed'
            m = SimpleNamespace(STATE=Path(d), package=SimpleNamespace(LOCK=Path(d) / 'selector'), Q=Mock())
            locks = m.STATE / 'lifecycle.lock', m.package.LOCK
            for p in locks:
                p.touch()
            for p in locks:
                before = op.identity(m, op.QWEN)
                replacement = m.STATE / 'replacement'
                replacement.touch()
                replacement.replace(p)
                self.assertNotEqual(before, op.identity(m, op.QWEN))

    def test_raw_qwen_metrics_reject_duplicate_fields_and_young_run(self):
        with TemporaryDirectory() as d, patch.object(op.H, 'RUN', Path(d) / 'run'), patch.object(op, 'identity'), \
                patch.object(op.guard, 'online_owner', return_value=(None,) * 6), patch.object(op.time, 'time') as now, \
                patch.object(W, 'get', return_value='{"live":{"running":1,"running":0}}') as api:
            op.H.RUN.touch()
            now.return_value = op.H.RUN.stat().st_ctime + 119
            with self.assertRaisesRegex(SafetyError, 'newly started'):
                op.live(None, op.QWEN)
            now.return_value += 1
            with self.assertRaisesRegex(SafetyError, 'Ambiguous'):
                op.live(None, op.QWEN)
            api.assert_called_with(W.LOCAL, '/metrics')

    def test_reader_is_not_exempt_after_cold_verification(self):
        def verify(*, check, parent_link):
            check()
            return {}, []
        with TemporaryDirectory() as d, ExitStack() as stack:
            enter = stack.enter_context
            enter(patch.object(A, 'APPROVAL', Path(d) / 'grant'))
            A.APPROVAL.touch()
            enter(patch.object(A, 'COMMISSION', Path(d) / 'window'))
            enter(patch.object(A, 'PENDING', Path(d) / 'pending'))
            enter(patch.object(op.H, 'STOP', Path(d) / 'stop'))
            enter(patch.object(op.S, 'CUR_MINER', Path(d) / 'miner'))
            enter(patch.object(V, 'capacity'))
            enter(patch.object(op.guard, 'idle'))
            enter(patch.object(op, 'cold', return_value='cold'))
            enter(patch.object(op, 'identity', return_value='cold'))
            enter(patch.object(P, 'preflight', side_effect=verify))
            scan = enter(patch.object(op.guard, 'unused', side_effect=[None, SafetyError('reader')]))
            rollback = enter(patch.object(op.S.q4h, 'preflight'))
            with self.assertRaisesRegex(SafetyError, 'reader'):
                op.transaction(Mock(), 'select', op.QWEN, A.PROFILE)
            self.assertEqual(scan.call_count, 2)
            rollback.assert_not_called()
            self.assertFalse(A.PENDING.exists())

    def test_late_reader_during_rollback_audit_blocks_switch_before_intent(self):
        with TemporaryDirectory() as d, ExitStack() as stack:
            enter = stack.enter_context
            for name in ('APPROVAL', 'COMMISSION', 'PENDING'):
                enter(patch.object(A, name, Path(d) / name))
            A.APPROVAL.touch()
            enter(patch.object(op, 'live', return_value='old'))
            enter(patch.object(P, 'preflight'))
            enter(patch.object(op.S.q4h, 'preflight'))
            enter(patch.object(op.stock, 'sources'))
            enter(patch.object(op.stock, 'locked', side_effect=lambda *args: nullcontext(Mock())))
            enter(patch.object(op.guard, 'unused', side_effect=[None, None, SafetyError('new reader')]))
            stop = enter(patch.object(op, 'quiet_stop'))
            m = SimpleNamespace(STATE=Path(d), package=SimpleNamespace(LOCK=Path(d) / 'selector'), parent_link=None)
            with self.assertRaisesRegex(SafetyError, 'new reader'):
                op.transaction(m, 'switch', op.QWEN, A.PROFILE)
            stop.assert_not_called()
            self.assertFalse(A.PENDING.exists())

    def test_live_owner_change_during_verification_never_stops_or_selects(self):
        with TemporaryDirectory() as d, patch.object(A, 'APPROVAL', Path(d) / 'grant'), \
                patch.object(A, 'COMMISSION', Path(d) / 'window'), patch.object(A, 'PENDING', Path(d) / 'pending'), \
                patch.object(op, 'live', side_effect=['old', 'new']), patch.object(op, 'foreground'), \
                patch.object(op.guard, 'unused'), \
                patch.object(P, 'preflight', side_effect=lambda **kw: kw['check']()), patch.object(V, 'capacity'), \
                patch.object(op, 'quiet_stop') as stop, patch.object(op, 'choose') as choose, \
                patch.object(op.S.q4h, 'preflight') as rollback:
            A.APPROVAL.touch()
            with self.assertRaisesRegex(SafetyError, 'during Ajax verification'):
                op.transaction(Mock(), 'switch', op.QWEN, A.PROFILE)
            stop.assert_not_called()
            choose.assert_not_called()
            rollback.assert_not_called()
            self.assertFalse(A.PENDING.exists())


class Startup(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        root = Path(enter(TemporaryDirectory()))
        self.events = []
        self.controller = SimpleNamespace(parent_link=Mock())
        self.lock = root / 'lifecycle.lock'
        self.selector = root / 'selector.lock'
        self.lock.touch()
        self.selector.touch()
        self.entering = Mock()
        enter(patch.object(op.H, 'ROOT', root))
        enter(patch.object(op.guard.package, 'LOCK', self.selector))
        self.unused = enter(patch.object(op.guard, 'unused'))
        enter(patch.object(A, 'COMMISSION', root / 'commission'))
        enter(patch.object(A, 'SPENT', root / 'spent'))
        self.permission = Mock(return_value='fixture')
        self.handlers = {}
        enter(patch.object(signal, 'signal', side_effect=self.handlers.__setitem__))
        enter(patch.object(A, 'STATE', root))
        enter(patch.object(A, 'PENDING', root / 'pending'))
        enter(patch.object(V, 'RECORD', root / 'server.json'))
        enter(patch.object(op.S, 'CUR_MINER', root / 'miner'))
        enter(patch.object(op.H, 'RUN', root / 'run'))
        enter(patch.object(op.H, 'STOP', root / 'stop'))
        op.S.CUR_MINER.touch()
        op.H.RUN.touch()
        self.owner = enter(patch.object(V, 'owner', return_value=(((1, 2, 3), (4, 5, 6)), {}, {})))
        enter(patch.object(V, 'launch_permission', return_value=self.permission))
        enter(patch.object(V, 'capacity', return_value={'vram_free_mib': [4096] * 4}))
        enter(patch.object(V, 'gpu'))
        enter(patch.object(V, 'checks'))
        enter(patch.object(op.S, 'owned_wrappers', return_value={}))
        self.belongs = enter(patch.object(op.S, 'belongs_to_wrapper', return_value=True))
        enter(patch.object(op.S, 'llm_processes', return_value=[]))
        enter(patch.object(op.E, 'active_engine', return_value='none'))
        enter(patch.object(op.E, 'launch_gate'))
        enter(patch.object(op.E, 'command_output', side_effect=AssertionError('No host commands')))
        enter(patch.object(os, 'chown'))
        enter(patch.object(P, 'safe_dir'))
        enter(patch.object(P, 'stamps', return_value=[]))
        self.verify = enter(patch.object(P, 'preflight', return_value=('fixture', [])))
        events = self.events

        @contextmanager
        def reservation():
            events.append('lock')
            try:
                self.entering()
                yield [(p, W.stamp(p.lstat())) for p in (self.lock, self.selector)]
            finally:
                events.append('unlock')

        class Job:
            def __init__(self, service, *args):
                self.role = service.role
                self.state = {}
                self.child = SimpleNamespace(poll=lambda: 0)

            def start(self, log):
                events.append('start ' + self.role)

            def live(self):
                return self.state

            def stop(self):
                events.append('stop ' + self.role)

        enter(patch.object(op.guard, 'reservation', reservation))
        enter(patch.object(P, 'Service', side_effect=lambda role, run: SimpleNamespace(role=role, LAN=None)))
        enter(patch.object(V.L, 'Owned', Job))
        self.ready = enter(patch.object(V, 'wait_for', return_value=True))
        self.display = enter(patch('builtins.print'))
        enter(patch.object(V.time, 'sleep', side_effect=AssertionError('Unbounded fixture')))

    def test_run_changed_entering_reservation_is_not_claimed(self):
        self.owner.side_effect = [self.owner.return_value, (((1, 2, 3), (4, 5, 7)), {}, {})]
        with self.assertRaisesRegex(SafetyError, 'same live Hive child'):
            V.supervise(self.controller)
        self.assertFalse(list(A.STATE.glob('claim-*')))
        self.verify.assert_not_called()
        self.assertEqual(self.events, ['lock', 'unlock'])

    def test_lost_ancestry_despite_unchanged_run_cancels_verification(self):
        def verifying(*, check, **kwargs):
            check()
            self.belongs.return_value = False
            check()
        self.verify.side_effect = verifying
        with self.assertRaisesRegex(SafetyError, 'during Ajax verification'):
            V.supervise(self.controller)
        self.assertEqual(self.events, ['lock', 'unlock'])

    def test_cancellation_in_verification_never_reaches_model(self):
        def verifying(*, check, **kwargs):
            check()
            self.handlers[signal.SIGTERM]()
            check()
        self.verify.side_effect = verifying
        with self.assertRaisesRegex(SafetyError, 'during Ajax verification'):
            V.supervise(self.controller)
        self.assertEqual(self.events, ['lock', 'unlock'])
        self.assertFalse(V.RECORD.exists())

    def test_pending_or_lock_conflict_never_queues(self):
        with patch.object(op.guard, 'reservation', side_effect=BlockingIOError):
            with self.assertRaises(BlockingIOError):
                V.supervise(self.controller)
        self.assertEqual(self.events, [])
        A.PENDING.touch()
        with self.assertRaisesRegex(SafetyError, 'Unresolved'):
            V.supervise(self.controller)
        self.verify.assert_not_called()
        self.assertFalse(list(A.STATE.glob('claim-*')))

    def test_swapped_selector_while_entering_reservation_never_claims(self):
        replacement = self.selector.with_suffix('.replacement')
        replacement.touch()
        self.entering.side_effect = lambda: replacement.replace(self.selector)
        with self.assertRaisesRegex(SafetyError, 'lock changed'):
            V.supervise(self.controller)
        self.assertFalse(list(A.STATE.glob('claim-*')))
        self.verify.assert_not_called()
        self.assertEqual(self.events, ['lock', 'unlock'])

    def test_launch_lock_changed_during_verification(self):
        def verifying(*, check, **kwargs):
            check()
            replacement = self.lock.with_suffix('.replacement')
            replacement.touch()
            replacement.replace(self.lock)
            check()
        self.verify.side_effect = verifying
        with self.assertRaisesRegex(SafetyError, 'lock changed'):
            V.supervise(self.controller)
        self.assertEqual(self.events, ['lock', 'unlock'])

    def test_foreign_reader_before_spawn_after_verifier_exit(self):
        self.unused.side_effect = [None, SafetyError('foreign reader')]
        with self.assertRaisesRegex(SafetyError, 'foreign reader'):
            V.supervise(self.controller)
        self.assertEqual(self.events, ['lock', 'unlock'])
        self.assertEqual(self.unused.call_count, 2)

    def test_second_commission_leaves_original_records_alone(self):
        A.COMMISSION.touch()
        A.SPENT.write_bytes(b'original')
        with self.assertRaisesRegex(SafetyError, 'already attempted'):
            V.supervise(self.controller)
        self.verify.assert_not_called()
        self.assertFalse(list(A.STATE.glob('claim-*')))
        self.assertEqual(A.SPENT.read_bytes(), b'original')

    def test_healthy_but_late_first_role_does_not_expose_router(self):
        with patch.object(V.time, 'monotonic', side_effect=[1, 2, 182]), self.assertRaisesRegex(SafetyError, 'load deadline'):
            V.supervise(self.controller)
        self.assertEqual(self.events, ['lock', 'start model', 'stop model', 'unlock'])
        self.assertFalse(V.RECORD.exists())

    def test_cancel_while_agent_loads_unwinds_under_reservation(self):
        def ready(role, run, job):
            if role == 'agent':
                op.H.STOP.touch()
                return False
            return True
        self.ready.side_effect = ready
        with self.assertRaisesRegex(SafetyError, 'Hive run'):
            V.supervise(self.controller)
        self.assertEqual(self.events, ['lock', 'start model', 'start router', 'start agent',
                                       'stop agent', 'stop router', 'stop model', 'unlock'])
        self.assertFalse(V.RECORD.exists())

    def test_expiry_after_publication_unwinds_once_preserving_claim(self):
        def authorize():
            if V.RECORD.exists():
                raise SafetyError('expired')
            return 'fixture'
        self.permission.side_effect = authorize
        with self.assertRaisesRegex(SafetyError, 'expired'):
            V.supervise(self.controller)
        self.assertEqual(self.events, ['lock', *('start ' + r for r in P.ROLES), 'unlock',
                                       *('stop ' + r for r in reversed(P.ROLES))])
        self.assertFalse(V.RECORD.exists())
        self.assertEqual(len(list(A.STATE.glob('claim-*'))), 1)
        self.assertNotIn('Odysseus ready', str(self.display.call_args_list))


@unittest.skipUnless(os.getuid() == 1000 and hasattr(os, 'pidfd_open'), 'disposable UID1000 Linux child only')
class Verifier(unittest.TestCase):
    def watch(self, action, guard, *, mismatch=False, hello=b'R'):
        a, b = socket.socketpair()
        with a, b, patch.object(P, 'PYTHON', str(Path(sys.executable).resolve())):
            code = ('import socket,sys,time; s=socket.socket(fileno=int(sys.argv[1]));'
                    f's.sendall({hello!r});' + ('' if hello else 's.shutdown(socket.SHUT_WR);') +
                    'ready=s.recv(1);' + action)
            args = [sys.executable, '-ISB', '-c', code, str(b.fileno())]
            child = subprocess.Popen(args, start_new_session=True, pass_fds=(b.fileno(),), stdin=subprocess.DEVNULL,
                                     env={'CUDA_VISIBLE_DEVICES': '', 'NVIDIA_VISIBLE_DEVICES': 'void'})
            b.close()
            try:
                P.monitor_verifier(child, a, [] if mismatch else args, guard)
            finally:
                self.code = child.wait(timeout=4)

    def test_requires_both_confirmation_and_clean_exit(self):
        self.watch('s.sendall(b"V")', Mock())
        self.assertEqual(self.code, 0)
        for action in ('pass', 's.sendall(b"V");sys.exit(2)', 's.sendall(b"?")'):
            with self.assertRaisesRegex(SafetyError, 'Unconfirmed'):
                self.watch(action, Mock())

    def test_no_data_without_privileged_parent(self):
        a, b = socket.socketpair()
        with a, b, patch.object(P, 'stamps', side_effect=AssertionError('early inventory')):
            with self.assertRaisesRegex(SafetyError, 'supervised GPU-hidden'):
                P.verify_bytes(a)

    def test_invalid_or_premature_handshake(self):
        for hello in (b'', b'?', b'RV'):
            guard = Mock()
            with self.assertRaisesRegex(SafetyError, 'identify itself'):
                self.watch('sys.exit(1 if ready else 0)', guard, hello=hello)
            self.assertEqual(self.code, 0)
            guard.assert_not_called()

    def test_blocked_reader_deadline(self):
        with patch.object(P, 'VERIFY_SECONDS', 0.01), self.assertRaisesRegex(SafetyError, 'verification deadline'):
            self.watch('time.sleep(3)', Mock())
        self.assertEqual(self.code, -signal.SIGTERM)

    def test_blocked_reader_cancelled_only_with_owned_pidfd(self):
        check = Mock(side_effect=[None, SafetyError('cancelled')])
        with patch.object(signal, 'pidfd_send_signal', wraps=signal.pidfd_send_signal) as sent, \
                self.assertRaisesRegex(SafetyError, 'cancelled'):
            self.watch('time.sleep(3)', check)
        self.assertEqual(self.code, -signal.SIGTERM)
        self.assertEqual(sent.call_count, 1)

    def test_mismatch_closes_pipe_without_signal_or_read(self):
        with patch.object(signal, 'pidfd_send_signal', side_effect=AssertionError('unproved process')), \
                self.assertRaisesRegex(SafetyError, 'identity'):
            self.watch('sys.exit(1 if ready else 0)', Mock(), mismatch=True)
        self.assertEqual(self.code, 0)

    def test_digest_pins_descriptor_and_throttles(self):
        with TemporaryDirectory() as d, patch.object(files.lib, 'SHARE', Path(d)), \
                patch.object(A, 'DATA', Path(d) / 'private'), patch.object(files, 'BLOCK', 4), \
                patch.object(P.time, 'monotonic', return_value=10), patch.object(P.time, 'sleep') as sleep:
            A.DATA.mkdir(mode=0o700)
            path = A.DATA / 'test'
            path.write_bytes(b'123456789')
            path.chmod(0o600)
            self.assertEqual(P.checked_digest(path), hashlib.sha256(b'123456789').hexdigest())
            self.assertEqual(sleep.call_count, 3)
            self.assertEqual(sum(c.args[0] for c in sleep.call_args_list), 9 / (64 << 20))
            with path.open('rb') as held:
                fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    P.checked_digest(path)
            alias = A.DATA / 'alias'
            alias.symlink_to(path)
            with self.assertRaises(SafetyError):
                P.checked_digest(alias)
            clone = A.DATA / 'clone'
            clone.write_bytes(path.read_bytes())
            clone.chmod(0o600)
            sleep.side_effect = lambda _: clone.exists() and clone.replace(path)
            with self.assertRaisesRegex(SafetyError, 'changed during read'):
                P.checked_digest(path)
            sleep.side_effect = lambda _: path.write_bytes(b'1234')
            with self.assertRaises(SafetyError):
                P.checked_digest(path)
