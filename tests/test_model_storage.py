"""Offline, disposable real files. No worker, sudo, publisher, signals or services."""
from contextlib import contextmanager, nullcontext, redirect_stdout
from dataclasses import replace
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from localllm.core.engine_safety import SafetyError
from localllm.hive import model_library as lib, model_storage as files
from scripts import model_storage as ui, model_storage_guard as admin


class Catalog(unittest.TestCase):
    def test_sources_and_shared_file_policy(self):
        rows = lib.catalog()
        self.assertEqual([m.number for m in rows], [12, 18, 24, 25, 26, 27, 28, 29])
        self.assertEqual({m.key for m in rows}, set(lib.status.CHOICES))
        for m in rows:
            for a in m.assets:
                self.assertTrue(a.path.is_relative_to(lib.SHARE))
                self.assertNotIn('..', a.path.parts)
                self.assertRegex(a.sha256, '^[0-9a-f]{64}$')
                if m.manual:
                    self.assertFalse(a.source)  # no automatic restoration, independent of deletion
                else:
                    self.assertRegex(a.source, r'^https://huggingface\.co/[^/]+/[^/]+/resolve/[a-f0-9]{40}/')
        swift, sc, uq, qwen, nano, glimmer, hy, ajax = rows
        self.assertEqual(len(ajax.assets), 19)
        self.assertEqual(ajax.approvals, (lib.ajax.APPROVAL,))
        self.assertEqual({a.path.name for a in nano.assets if a.removable}, set(lib.switch.nano95.ASSETS))
        self.assertEqual([a.path.name for a in swift.assets if a.removable], [lib.status.swift.MODEL])
        self.assertEqual({a.path for a in sc.assets if a.removable},
                         {lib.sc.shard1_path(lib.STRATA), lib.sc.shard2_path(lib.STRATA)})
        self.assertFalse({a.path for a in sc.assets if a.removable}.intersection(uq.setup))
        self.assertIn(lib.ple.folder(lib.STRATA) / 'prepare.lock', sc.download_locks)
        self.assertIn(lib.STRATA / lib.unsloth.VISION_REL, uq.setup)
        self.assertEqual(len(uq.approvals), 3)
        self.assertEqual(len(qwen.assets), 3)
        self.assertIn(lib.switch.q4h.TRUNK, qwen.setup)
        self.assertEqual(sum(a.length for a in hy.assets if a.removable), 198353767200)
        self.assertEqual({a.path.name for a in hy.assets if a.removable}, set(lib.switch.hy41.A.PINS))
        self.assertIn(lib.status.hy41_guard.STRATA_APPROVAL, hy.approvals)
        self.assertIn(lib.status.hy41_guard.TRIAL_RECORD, hy.interlocks)
        self.assertIn(lib.switch.q4h.TRIAL_APPROVAL, qwen.interlocks)
        self.assertEqual([a.path.name for a in glimmer.assets if a.removable], ['glimmer-Q8_0.gguf'])
        for m in rows:
            shared = {p for other in rows if other != m for p in (*other.setup, *(a.path for a in other.assets))}
            self.assertFalse(shared.intersection(a.path for a in m.assets if a.removable))
        self.assertEqual({a.path.name for a in glimmer.assets}, set(lib.switch.glimmer.assets('q8-p7')))
        self.assertEqual({a.path.name for a in lib.catalog('q4')[5].assets}, set(lib.switch.glimmer.assets('q4')))

    def test_operator_storage_listing_with_qwen_selected(self):
        rows = []
        for model in lib.catalog():
            paths = {a.path: a for a in model.assets
                     if model.number in (24, 25, 28) or (model.number == 18 and not a.removable)}
            def meta(path):
                if path in paths:
                    return os.stat_result((0o100600, 2, 1, 1, 1000, 1000, paths[path].length, 1, 1, 1))
            with patch.object(lib, 'metadata', side_effect=meta):
                rows.append(lib.scan(model))
        with patch.object(lib, 'deletion_records', return_value=('receipt',)), redirect_stdout(io.StringIO()) as out:
            ui.summary(rows, ui.menu.QWEN4, 222 * lib.GIB)
            self.assertEqual(ui.delete_column(rows[6], None), 'review')
            self.assertEqual(ui.delete_column(rows[7], None), '-')
        listing = out.getvalue()
        for number, label in ((24, '137.9 GiB'), (25, 'selected'), (28, '184.7 GiB'), (12, '-'),
                              (18, 'shared'), (26, '-'), (27, '-')):
            line, = [line for line in listing.splitlines() if f'[{number}]' in line]
            self.assertTrue(line.endswith(label), line)
        self.assertNotIn('protected', listing)

    def test_missing_setup_is_not_a_second_download(self):
        for m in lib.catalog():
            pins = {a.path: a for a in m.assets}
            def meta(path):
                if path not in pins:
                    return None
                return os.stat_result((0o100600, 2, 1, 1, 1000, 1000, pins[path].length, 1, 1, 1))
            with patch.object(lib, 'metadata', side_effect=meta):
                row = lib.scan(m)
                self.assertEqual(row.group, 'ON DISK')
                self.assertEqual(row.remaining, 0)
                self.assertEqual(row.setup, m.setup)

    def test_redirects_stay_on_publisher_https(self):
        handler = files.HTTPSRedirect()
        req = files.request.Request('https://huggingface.co/a')
        for target in ('http://huggingface.co/blob', 'https://hf.co.evil.invalid/a', 'https://127.0.0.1/x',
                       'https://someone@cdn.hf.co/x', 'https://hf.co:3456/file'):
            with self.assertRaises(SafetyError):
                handler.redirect_request(req, None, 302, '', {}, target)
        result = handler.redirect_request(req, None, 302, '', {}, 'https://cas-bridge.xethub.hf.co/data')
        self.assertEqual(result.host, 'cas-bridge.xethub.hf.co')

    def test_route_never_switches_missing_damaged_unprepared_or_locked(self):
        model = lib.catalog()[3]
        ready = lib.Inventory(model, (), (), (), ())
        with patch.object(ui.menu, 'qwen4_authorized', return_value=None) as check:
            for row in (replace(ready, missing=((model.assets[0], None),)),
                        replace(ready, invalid=(model.assets[1].path,)), replace(ready, setup=model.setup)):
                self.assertEqual(ui.route(row, model.key, None), 'inspect')
            self.assertEqual(ui.route(ready, model.key, None), 'switch')
            check.assert_not_called()
            self.assertEqual(ui.route(ready, 'other', None), 'inspect')
            check.return_value = 'quad-4-cuda74-overlap'
            self.assertEqual(ui.route(ready, 'other', None), 'switch')

    def test_owner_check_not_bypassed_by_gpu_hiding(self):
        with patch.object(os, 'getuid', return_value=0), self.assertRaises(SafetyError):
            files.check_owner()


class Reply(io.BytesIO):
    def __init__(self, data, status=200, **headers):
        super().__init__(data)
        self.status = status
        self.headers = headers


@unittest.skipUnless(os.getuid() == 1000, 'real data permissions require an unprivileged UID1000 fixture')
class Operations(unittest.TestCase):
    payload = b'GGUF test fixture only'

    def start(self, p):
        result = p.start()
        self.addCleanup(p.stop)
        return result

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.start(patch.object(lib, 'SHARE', self.base))
        self.start(patch.object(lib, 'FLOOR', 1024))
        self.start(patch.object(ui.menu.H, 'RUN', self.base / 'RUN'))
        self.start(patch.object(files, 'check_owner'))
        self.guard = Mock()
        self.start(patch.object(files, 'worker_guard', side_effect=lambda *args: nullcontext(self.guard)))
        self.start(patch.object(files, 'response', side_effect=lambda *args: Reply(self.payload)))
        self.start(patch.object(files.request, 'build_opener', side_effect=AssertionError('Real network forbidden')))
        self.start(patch.object(subprocess, 'Popen', side_effect=AssertionError('Real process forbidden')))
        self.asset = lib.Asset(self.base / 'private' / 'weights.gguf', len(self.payload),
                               hashlib.sha256(self.payload).hexdigest(), 'https://huggingface.co/fixture', True)
        self.support = replace(self.asset, path=self.asset.path.with_name('vision.gguf'), removable=False)
        self.model = lib.Model(12, 'fixture', 'Test', (self.asset, self.support))
        self.selected = 'other'
        self.out = io.StringIO()
        self.redirect = redirect_stdout(self.out)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)

    def write(self, path, data=None):
        path.parent.mkdir(mode=0o700, exist_ok=True)
        path.write_bytes(self.payload if data is None else data)
        path.chmod(0o600)

    def scan(self):
        return lib.scan(self.model)

    def run_action(self, action='download', item=None):
        files.execute(item or self.scan(), action, self.selected, reviewed=() if action == 'delete' else None)

    def test_confirmed_download_and_delete_real_files_keep_shared_and_unrelated_data(self):
        other = self.asset.path.with_name('other.gguf')
        self.write(other)
        self.assertEqual(self.scan().group, 'NEEDS DOWNLOAD')
        with patch.object(sys.stdin, 'isatty', return_value=True), patch.object(sys.stdout, 'isatty', return_value=True), \
                patch('builtins.input', side_effect=['y', 'x', 'DELETE 12']):
            ui.choose(self.scan(), self.selected, 10000, manage=False)
            self.assertEqual(self.scan().group, 'ON DISK')
            self.assertFalse(self.asset.part.exists())
            self.assertEqual(self.asset.path.read_bytes(), self.payload)
            ui.choose(self.scan(), self.selected, 10000, manage=True)
        self.assertFalse(self.asset.path.exists())
        self.assertEqual(self.support.path.read_bytes(), self.payload)
        self.assertEqual(other.read_bytes(), self.payload)
        self.assertEqual(self.scan().remaining, len(self.payload))
        self.assertEqual(self.guard.ask.call_count, 2)
        self.assertIn('Deleted weights.gguf', self.out.getvalue())

    def test_picker_routes_missing_to_download_and_storage_number_to_delete(self):
        self.model = replace(self.model, key=lib.status.SWIFT)
        def run(*args, answers=()):
            with patch.object(sys, 'argv', ['model_storage.py', *args]), \
                    patch.object(lib, 'inventory', return_value={self.model.key: self.scan()}), \
                    patch.object(lib, 'free_space', return_value=20000), \
                    patch.object(ui.menu, 'glimmer_authorized', return_value=None), \
                    patch.object(ui.menu, 'selected_profile', return_value=ui.menu.QWEN4), \
                    redirect_stdout(io.StringIO()) as out, patch.object(sys.stdin, 'isatty', return_value=True), \
                    patch.object(out, 'isatty', return_value=True), patch('builtins.input', side_effect=answers) as prompt:
                ui.main()
                self.assertEqual(prompt.call_count, len(answers))
                return out.getvalue()
        self.assertEqual(run('--route', self.model.key), 'inspect\n')
        self.assertIn('TO FETCH', run('--list'))
        files.worker_guard.assert_not_called()
        self.assertIn('Hive selection unchanged', run('--get', self.model.key, answers=['y']))
        self.assertEqual(run('--route', self.model.key), 'switch\n')
        self.assertIn(str(self.asset.path), run('--manage', answers=['12', 'x', 'DELETE 12']))
        self.assertTrue(self.support.path.exists())
        self.assertEqual(run('--route', self.model.key), 'inspect\n')

    def test_missing_low_space_shows_shortfall_without_offering_to_switch_or_download(self):
        with patch('builtins.input', side_effect=AssertionError):
            ui.choose(self.scan(), self.selected, lib.FLOOR, manage=False)
        self.assertIn(f'Need {2 * len(self.payload)} B more free', self.out.getvalue())
        self.assertIn('[s] Storage / delete', self.out.getvalue())
        files.worker_guard.assert_not_called()

    def approved_model(self, number):
        source, = [m for m in lib.catalog() if m.number == number]
        assets = tuple(replace(self.asset, path=self.base / 'weights' / a.path.name, source=a.source,
                               removable=a.removable) for a in source.assets)
        receipts = tuple(self.base / f'approval{i}' for i in range(len(source.approvals)))
        self.model = replace(source, assets=assets, setup=(), approvals=receipts, interlocks=(self.base / 'trial',))
        for a in assets:
            self.write(a.path)
        for path in (receipts[-1:] if number == 28 else receipts):
            self.write(path, b'retained')
        real = Path.lstat
        def owner(path):
            info = real(path)
            if path not in receipts:
                return info
            fields = list(info)
            fields[4] = 0  # root receipt, unprivileged fixture files
            return os.stat_result(fields)
        self.start(patch.object(Path, 'lstat', owner))
        self.selected = ui.menu.QWEN4 if number != 25 else ui.menu.NATIVE66

    def choose(self, *answers, manage=True):
        with patch.object(sys.stdin, 'isatty', return_value=True), patch.object(self.out, 'isatty', return_value=True), \
                patch('builtins.input', side_effect=answers) as prompt:
            ui.choose(self.scan(), self.selected, 20000, manage=manage)
            return [call.args[0] for call in prompt.call_args_list]

    def test_hy41_explicit_removal_keeps_original_adapter_and_all_receipts(self):
        self.approved_model(28)
        extras = [self.base / 'weights' / name for name in ('original.gguf', 'adapter.safetensors', 'merge.json')]
        for path in extras:
            self.write(path)
        self.assertEqual(self.choose(manage=False), [])
        for answer in ('y', 'DELETE 25', 'delete 28', 'DELETE 28 '):
            self.choose('x', answer)
        files.worker_guard.assert_not_called()
        self.assertTrue(all(a.path.exists() for a in self.model.assets))
        prompts = self.choose('x', 'DELETE 28')
        self.assertIn('[x] Delete', prompts[0])
        self.assertNotIn('[g]', prompts[0])
        self.assertIn('DELETE 28', prompts[1])
        self.assertIn('cannot re-download', self.out.getvalue())
        self.assertIn('Approval records stay', self.out.getvalue())
        for a in self.model.assets:
            self.assertIn(str(a.path), self.out.getvalue())
            self.assertFalse(a.path.exists())
        self.assertEqual([p.read_bytes() for p in extras], [self.payload] * len(extras))
        self.assertFalse(self.model.approvals[0].exists())
        self.assertEqual(self.model.approvals[1].read_bytes(), b'retained')
        self.assertEqual(self.scan().group, 'NEEDS DOWNLOAD')
        self.assertIn('[28] NEEDS DOWNLOAD / OFFLINE BUILD', self.out.getvalue())
        self.assertEqual(ui.route(self.scan(), self.selected, None), 'inspect')
        self.assertEqual(self.choose(), [])
        with self.assertRaises(SafetyError):
            self.run_action('download')
        files.response.assert_not_called()

    def test_approved_unsloth_can_be_removed_without_revoking_other_releases(self):
        self.approved_model(24)
        with self.assertRaisesRegex(SafetyError, 'review changed'):
            self.run_action('delete')
        self.choose('x', 'DELETE 24')
        self.assertEqual(len(self.scan().missing), 5)
        self.assertTrue(all(p.read_bytes() == b'retained' for p in self.model.approvals))
        self.assertIn('.59 tuned', self.out.getvalue())
        files.response.assert_not_called()

    def test_online_qwen_delete_needs_exact_confirmation_and_rescans(self):
        self.approved_model(28)
        ui.menu.H.RUN.touch()
        with patch.object(files, 'online_stamp', return_value=('run', 'selection', 'grant')):
            for answer in ('y', '', 'DELETE 25', 'delete 28'):
                prompts = self.choose('x', answer)
                self.assertIn('Type DELETE 28', prompts[-1])
                self.assertTrue(all(a.path.exists() for a in self.model.assets))
            self.guard.ask.assert_not_called()
            self.choose('x', 'DELETE 28')
        self.assertEqual(files.worker_guard.call_count, 6)  # five reviews, one verified operation
        files.worker_guard.assert_called_with(self.model, 'delete-online', ui.menu.QWEN4)
        self.assertIn('[28] NEEDS DOWNLOAD / OFFLINE BUILD', self.out.getvalue())
        self.assertTrue(ui.menu.H.RUN.exists())
        self.assertTrue(self.model.approvals[1].exists())
        self.assertFalse(self.scan().present)

    def test_online_guard_refusal_or_new_run_never_deletes(self):
        self.approved_model(28)
        ui.menu.H.RUN.touch()
        with patch.object(files, 'review_online', side_effect=SafetyError('busy')):
            self.assertEqual(len(self.choose('x')), 1)
            self.assertIn('NOT DELETED. busy', self.out.getvalue())
        with patch.object(files, 'online_stamp', side_effect=[1, 1, 2]), self.assertRaisesRegex(SafetyError, 'Hive changed'):
            self.choose('x', 'DELETE 28')
        self.guard.ask.assert_not_called()
        self.assertTrue(all(a.path.exists() for a in self.model.assets))

    def test_online_run_never_allows_download(self):
        self.selected = ui.menu.QWEN4
        ui.menu.H.RUN.touch()
        self.assertEqual(self.choose(manage=False), [])
        self.assertIn('Preview download', self.choose('g')[0])
        files.worker_guard.assert_not_called()

    def test_other_live_worker_can_preview_but_never_confirm_or_queue(self):
        self.approved_model(28)
        self.selected = ui.menu.NATIVE66
        ui.menu.H.RUN.touch()
        prompts = self.choose('x')
        self.assertEqual(len(prompts), 1)
        self.assertIn('[x] Preview files (no deletion)', prompts[0])
        self.assertIn('[28] NOT DELETED', self.out.getvalue())
        self.assertIn('Nothing changed or queued', self.out.getvalue())
        self.assertNotIn('Completed.', self.out.getvalue())
        self.assertEqual(self.scan().group, 'ON DISK')
        self.assertIn(str(self.model.assets[0].path), self.out.getvalue())
        self.assertTrue(all(a.path.exists() for a in self.model.assets))
        files.worker_guard.assert_not_called()

    def test_delete_readback_catches_one_reappearing_file(self):
        self.approved_model(28)
        execute = files.execute
        def restore_one(*args, **kwargs):
            execute(*args, **kwargs)
            self.write(self.model.assets[-1].path)
        with patch.object(files, 'execute', side_effect=restore_one), self.assertRaisesRegex(SafetyError, 'Cannot confirm'):
            self.choose('x', 'DELETE 28')
        self.assertNotIn('Completed.', self.out.getvalue())
        self.assertEqual(len(self.scan().present), 1)
        self.assertEqual(self.scan().group, 'NEEDS DOWNLOAD')
        self.assertEqual(ui.route(self.scan(), self.selected, None), 'inspect')

    def test_approved_qwen_cannot_delete_selected_or_during_commissioning(self):
        self.approved_model(25)
        self.selected = self.model.key
        self.assertEqual(self.choose(), [])
        self.selected = ui.menu.NATIVE66
        self.write(self.model.interlocks[0])
        self.assertEqual(self.choose(), [])
        self.assertIn('Commissioning', self.out.getvalue())
        files.worker_guard.assert_not_called()
        self.model.interlocks[0].unlink()
        self.choose('x', 'DELETE 25')
        self.assertFalse(self.scan().present)
        self.assertTrue(self.model.approvals[0].is_file())

    def test_qwen_commissioning_at_ordinary_path_is_not_a_retained_receipt(self):
        self.approved_model(25)
        receipt, = self.model.approvals
        with patch.object(lib.switch.q4h, 'APPROVAL', receipt):
            for value in (b'[]', b'{', b'{"phase":"hive-commissioning"}',
                          b'{"phase":"qualification","phase":"normal-hive"}'):
                self.write(receipt, value)
                self.assertEqual(self.choose(), [])
            files.worker_guard.assert_not_called()
            self.write(receipt, b'{"phase":"normal-hive"}')
            self.assertEqual(ui.removal_block(self.scan(), self.selected), '')

    def test_hy41_conflicting_approvals_or_trial_refuse_deletion(self):
        self.approved_model(28)
        for other in (self.model.approvals[0], self.model.interlocks[0]):
            self.write(other)
            self.assertEqual(self.choose(), [])
            other.unlink()
        files.worker_guard.assert_not_called()
        self.assertTrue(all(a.path.exists() for a in self.model.assets))

    def test_receipt_changes_after_preview_or_at_commit_abort_deletion(self):
        self.approved_model(28)
        records = lib.deletion_records(self.model)
        self.model.approvals[1].unlink()
        with self.assertRaisesRegex(SafetyError, 'review changed'):
            files.execute(self.scan(), 'delete', self.selected, reviewed=records)
        files.worker_guard.assert_not_called()
        self.write(self.model.approvals[1], b'retained')
        self.guard.ask.side_effect = lambda *_: self.model.approvals[1].unlink()
        with self.assertRaisesRegex(SafetyError, 'Approval changed'):
            self.choose('x', 'DELETE 28')
        self.assertTrue(all(a.path.exists() for a in self.model.assets))

    def test_selected_protected_no_network_or_guard(self):
        self.write(self.asset.path)
        with self.assertRaises(SafetyError):
            files.execute(self.scan(), 'delete', self.model.key)
        files.worker_guard.assert_not_called()
        files.response.assert_not_called()

    def test_invalid_and_ambiguous_paths_are_not_missing(self):
        self.write(self.asset.path, b'truncated')
        self.assertEqual(self.scan().group, 'CHECK FILES')
        self.write(self.asset.path)
        self.write(self.asset.part)
        self.assertEqual(self.scan().group, 'CHECK FILES')
        self.assertIn(self.asset.part, self.scan().invalid)
        self.asset.part.unlink()
        os.link(self.asset.path, self.base / 'alias')
        self.assertEqual(self.scan().group, 'CHECK FILES')
        self.asset.path.unlink()
        self.asset.path.symlink_to(self.base / 'absent')
        self.assertEqual(self.scan().group, 'CHECK FILES')
        self.asset.path.unlink()
        self.asset.path.parent.rmdir()
        self.asset.path.parent.symlink_to(self.base)
        self.assertEqual(self.scan().group, 'CHECK FILES')
        with self.assertRaises(SafetyError):
            self.run_action()
        files.worker_guard.assert_not_called()

    def test_low_space_and_lost_admission_before_publication(self):
        with patch.object(lib, 'free_space', return_value=lib.FLOOR):
            with self.assertRaises(SafetyError):
                self.run_action()
        files.response.assert_not_called()
        self.guard.ask.side_effect = SafetyError('lost admission')
        with self.assertRaises(SafetyError):
            self.run_action()
        self.assertFalse(self.asset.path.exists())
        self.assertTrue(self.asset.part.exists())

    def test_download_resume_validates_entire_payload_and_range(self):
        self.write(self.support.path)
        self.write(self.asset.part, self.payload[:4])
        remaining = len(self.payload) - 4
        self.assertEqual(self.scan().remaining, remaining)
        self.assertEqual(self.scan().downloaded, len(self.payload) + 4)
        for s, headers in [(200, {}), (206, {'Content-Range': 'bytes 1-2/123'})]:
            files.response.side_effect = lambda *_: Reply(self.payload[4:], s, **headers)
            with self.assertRaises(SafetyError):
                self.run_action()
            self.assertEqual(self.asset.part.read_bytes(), self.payload[:4])
        headers = {'Content-Range': f'bytes 4-{len(self.payload)-1}/{len(self.payload)}'}
        files.response.side_effect = lambda *_: Reply(self.payload[4:], 206, **headers)
        self.run_action()
        self.assertEqual(self.asset.path.read_bytes(), self.payload)
        files.response.assert_called_with(self.asset, 4)

    def test_short_excess_wrong_hash_and_bad_existing_partial_fail_closed(self):
        for data in (b'short', self.payload + b'excess', b'!' * len(self.payload)):
            files.response.side_effect = lambda *_: Reply(data)
            with self.assertRaises(SafetyError):
                self.run_action()
            self.assertFalse(self.asset.path.exists())
            self.assertFalse(self.support.path.exists())
            self.asset.part.unlink()
        self.write(self.asset.part, b'?' * len(self.payload))
        files.response.reset_mock()
        with self.assertRaises(SafetyError):
            self.run_action()
        files.response.assert_not_called()

    def test_unexpected_final_never_replaced(self):
        self.guard.ask.side_effect = lambda *_: self.write(self.asset.path, b'other')
        with self.assertRaises(SafetyError):
            self.run_action()
        self.assertEqual(self.asset.path.read_bytes(), b'other')
        self.assertFalse(self.support.path.exists())

    def test_delete_checks_metadata_only_even_with_wrong_content_before_preview(self):
        self.model = replace(self.model, assets=(self.asset, replace(self.support, removable=True)))
        self.write(self.asset.path)
        self.write(self.support.path, b'x' * len(self.payload))
        with patch.object(files.hashlib, 'sha256', side_effect=AssertionError('delete hashed data')), \
                patch.object(files.os, 'fdopen', side_effect=AssertionError('delete opened a stream')), \
                patch.object(files.os, 'read', side_effect=AssertionError('delete read data')):
            self.run_action('delete')
        self.guard.ask.assert_called_once_with(b'C', b'COMMIT\n')
        self.assertNotIn('SHA-256', self.out.getvalue())
        self.assertFalse(self.scan().present)

    def test_online_three_file_delete_skips_download_verification(self):
        self.approved_model(28)
        ui.menu.H.RUN.touch()
        with patch.object(files, 'online_stamp', return_value=('run', 'selection', 'grant')), \
                patch.object(files, 'prepare_download', side_effect=AssertionError), \
                patch.object(files.hashlib, 'sha256', side_effect=AssertionError), \
                patch.object(files, 'progress', side_effect=AssertionError):
            self.choose('x', 'DELETE 28')
        self.guard.ask.assert_called_once_with(b'C', b'COMMIT\n')
        self.assertEqual(self.guard.live.call_count, 3)
        self.assertEqual(len(self.scan().missing), 3)
        files.response.assert_not_called()

    def test_locked_last_file_prevents_any_deletion(self):
        self.approved_model(28)
        with self.model.assets[-1].path.open('rb') as last:
            files.fcntl.flock(last, files.fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.choose('x', 'DELETE 28')
        self.assertTrue(all(a.path.exists() for a in self.model.assets))
        self.guard.live.assert_not_called()

    def test_changed_after_preview_or_at_commit_never_deleted(self):
        self.write(self.asset.path)
        original = self.scan()
        self.asset.path.unlink()
        self.write(self.asset.path)
        with self.assertRaises(SafetyError):
            self.run_action('delete', original)
        self.guard.ask.side_effect = lambda *_: self.asset.path.chmod(0o400)
        with self.assertRaises(SafetyError):
            self.run_action('delete')
        self.assertTrue(self.asset.path.exists())

    def test_concurrent_preparer_refuses_without_downloading(self):
        self.model = replace(self.model, download_locks=(self.base / 'fetch.lock',))
        with files.prepare_locks(self.model.download_locks), self.assertRaises(BlockingIOError):
            self.run_action()
        self.assertFalse(self.asset.path.exists())
        files.response.assert_not_called()

    def test_guard_disappears_at_commit(self):
        self.write(self.asset.path)
        self.guard.live.side_effect = SafetyError('guard lost')
        with self.assertRaises(SafetyError):
            self.run_action('delete')
        self.assertTrue(self.asset.path.exists())

    def test_unattended_declined_unapproved_or_inexact_confirmations(self):
        self.write(self.asset.path)
        for replies in (['x', 'y'], ['x', 'DELETE 18'], ['x', 'delete 12'], ['x', 'DELETE 12 '], [''], ['g', '']):
            with patch.object(sys.stdin, 'isatty', return_value=True), patch.object(sys.stdout, 'isatty', return_value=True), \
                    patch('builtins.input', side_effect=replies):
                ui.choose(self.scan(), self.selected, 10000, manage=True)
        with patch.object(sys.stdin, 'isatty', return_value=False), patch('builtins.input', side_effect=AssertionError):
            ui.choose(self.scan(), self.selected, 10000, manage=False)
        self.assertIn('Selected', ui.removal_block(self.scan(), self.model.key))
        approval = self.base / 'grant'
        approval.symlink_to(self.base / 'missing')
        self.model = replace(self.model, approvals=(approval,))
        self.assertIn('approval', ui.removal_block(self.scan(), self.selected))
        files.worker_guard.assert_not_called()
        self.assertTrue(self.asset.path.exists())


class Inspection(unittest.TestCase):
    def test_guard_supports_reviewed_offline_build_for_inactive_delete(self):
        hy = lib.catalog()[6]
        current = Mock()
        current.lstat.return_value.st_uid = 0
        selected = ui.menu.QWEN4
        with patch.object(admin.package, 'trusted_layout'), patch.object(admin.switch, 'CURRENT', current), \
                patch.object(admin.os, 'readlink', return_value='profiles/' + selected), \
                patch.object(admin, 'hardware'), patch.object(admin.switch, 'package_current', return_value=True), \
                patch.object(admin.package, 'active_snapshot', return_value={}), patch.object(admin, 'inactive_markers'), \
                patch.object(admin, 'idle') as idle, patch.object(lib, 'deletion_records', return_value=('approval',)):
            with self.assertRaises(SafetyError):
                admin.baseline(hy, 'download', selected)
            idle.assert_not_called()
            self.assertEqual(admin.baseline(hy, 'delete', selected)[-1], ('approval',))
            idle.side_effect = SafetyError('rental')
            with self.assertRaisesRegex(SafetyError, 'rental'):
                admin.baseline(hy, 'delete', selected)

    def test_online_guard_will_not_accept_selected_or_other_server(self):
        current = Mock()
        current.lstat.return_value.st_uid = 0
        with patch.object(admin.package, 'trusted_layout'), patch.object(admin.switch, 'CURRENT', current), \
                patch.object(admin, 'online_owner', side_effect=AssertionError), patch.object(lib, 'deletion_records', return_value=()):
            for chosen, item in ((ui.menu.QWEN4, lib.catalog()[3]), (ui.menu.NATIVE66, lib.catalog()[6])):
                with patch.object(admin.os, 'readlink', return_value='profiles/' + chosen), self.assertRaises(SafetyError):
                    admin.baseline(item, 'delete-online', chosen)

    def test_online_heartbeat_and_commit_require_same_owner_and_unused_files(self):
        hy = lib.catalog()[6]
        for changed, opened in ((False, False), (True, False), (False, True)):
            with self.subTest(changed=changed, opened=opened), patch.object(admin, 'request', side_effect=[b'?', b'C', b'.']), \
                    patch.object(admin, 'baseline', return_value=({}, 'selection', 'owner', None, ())), \
                    patch.object(admin, 'online_owner', side_effect=['owner', 'other' if changed else 'owner']), \
                    patch.object(admin.switch, 'CURRENT'), patch.object(admin.status, 'stamp', return_value='selection'), \
                    patch.object(admin, 'reservation', return_value=nullcontext([])), patch.object(admin, 'unchanged'), \
                    patch.object(admin, 'unused', side_effect=[None, None, SafetyError('in use') if opened else None]) as check, \
                    patch.object(lib, 'deletion_records', return_value=()), redirect_stdout(io.StringIO()) as out:
                with self.assertRaises(SafetyError) if (changed or opened) else nullcontext():
                    admin.serve(hy, 'delete-online', ui.menu.QWEN4)
                self.assertEqual('COMMIT' in out.getvalue(), not (changed or opened))
                check.assert_called_with({a.path.parent for a in hy.assets if a.removable})

    def test_online_review_only_or_rental_no_commit(self):
        with patch.object(admin, 'request', return_value=b'.'), patch.object(admin, 'baseline'), \
                patch.object(admin, 'reservation', side_effect=AssertionError), patch.object(admin, 'unused'), \
                redirect_stdout(io.StringIO()) as out:
            admin.serve(lib.catalog()[6], 'delete-online', ui.menu.QWEN4)
            self.assertEqual(out.getvalue(), 'OK\n')
        with patch.object(admin.safety, 'docker_empty', side_effect=SafetyError('rental')), self.assertRaisesRegex(SafetyError, 'rental'):
            admin.online_owner()

    def test_selection_and_unknown_profiles_block_before_expensive_checks(self):
        model = lib.catalog()[0]
        current = Mock()
        current.lstat.return_value.st_uid = 0
        with patch.object(admin.package, 'trusted_layout'), patch.object(admin.switch, 'CURRENT', current), \
                patch.object(admin.os, 'readlink', return_value='profiles/' + model.key), \
                patch.object(admin, 'idle', side_effect=AssertionError):
            with self.assertRaises(SafetyError):
                admin.baseline(model, 'delete', model.key)
            with self.assertRaises(SafetyError):
                admin.baseline(model, 'delete', 'unknown')
            with self.assertRaises(SafetyError):
                admin.baseline(replace(model, key='other', approvals=(Path(__file__),)), 'delete', model.key)

    def test_guard_revalidates_before_commit_and_holds_only_for_commit(self):
        events = []
        @contextmanager
        def reservation():
            events.append('lock')
            yield []
            events.append('unlock')
        def inspect(*_):
            events.append('inspect')
            return 'baseline'
        with patch.object(admin, 'request', side_effect=[b'C', b'.']), patch.object(admin, 'baseline', side_effect=inspect), \
                patch.object(admin, 'reservation', reservation), patch.object(admin, 'unused', side_effect=lambda *_: events.append('unused')), \
                patch.object(admin, 'idle', side_effect=lambda: events.append('idle')), redirect_stdout(io.StringIO()) as out:
            admin.serve(lib.catalog()[0], 'delete', 'other')
        self.assertEqual(out.getvalue(), 'OK\nCOMMIT\n')
        self.assertEqual(events, ['inspect', 'lock', 'inspect', 'unused', 'idle', 'unlock'])

    def test_live_run_or_untrusted_stop_blocks_maintenance(self):
        with tempfile.TemporaryDirectory() as d, patch.object(admin.lifecycle, 'RUN', Path(d) / 'run'), \
                patch.object(admin.lifecycle, 'STOP', Path(d) / 'stop'):
            self.assertIsNone(admin.inactive_markers())
            admin.lifecycle.RUN.touch()
            with self.assertRaises(SafetyError):
                admin.inactive_markers()
            admin.lifecycle.RUN.unlink()
            admin.lifecycle.STOP.symlink_to(Path(d) / 'missing')
            with self.assertRaises(SafetyError):
                admin.inactive_markers()

    def test_pending_model_handoff_blocks_storage_even_without_run(self):
        with patch.object(admin.safety, 'docker_empty'), patch.object(admin.lifecycle, 'service_state', return_value='active'), \
                patch.object(admin, 'absent', side_effect=lambda p: p.name != 'hostllm-hy41-to-qwen4.pending'), \
                patch.object(admin.lifecycle, 'gpu_jobs', side_effect=AssertionError):
            with self.assertRaisesRegex(SafetyError, 'switch in progress'):
                admin.idle()

    def test_changed_lock_blocks_commit(self):
        locked = Path(__file__)
        with patch.object(admin, 'request', side_effect=[b'C']), patch.object(admin, 'baseline', return_value=1), \
                patch.object(admin, 'reservation', return_value=nullcontext([(locked, (1, 2, 3))])), \
                patch.object(admin, 'idle'), redirect_stdout(io.StringIO()) as out:
            with self.assertRaisesRegex(SafetyError, 'Lock changed'):
                admin.serve(lib.catalog()[0], 'download', 'other')
        self.assertEqual(out.getvalue(), 'OK\n')

    def test_changed_baseline_no_commit(self):
        with patch.object(admin, 'request', return_value=b'C'), patch.object(admin, 'baseline', side_effect=[1, 2]), \
                patch.object(admin, 'reservation', return_value=nullcontext()), redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SafetyError):
                admin.serve(lib.catalog()[0], 'delete', 'other')
        self.assertEqual(out.getvalue(), 'OK\n')

    def test_foreground_guard_pipe_roundtrip_no_privileges_or_live_checks(self):
        # Exercise both production ends of the pipe; substitute only the machine probes and sudo.
        program = '''
from contextlib import nullcontext
import sys
sys.path.insert(0, sys.argv[1])
from scripts import model_storage_guard as guard
guard.idle = lambda: None
guard.reservation = lambda: nullcontext([])
guard.baseline = lambda *a: (None, 'selection')
guard.switch.CURRENT = type('Pointer', (), {'lstat': lambda self: None})()
guard.status.stamp = lambda st: 'selection'
guard.serve(guard.library.catalog()[0], 'download', 'other')
'''
        popen = subprocess.Popen
        def child(command, **kwargs):
            self.assertEqual(command[-3:], [lib.status.SWIFT, 'download', 'other'])
            return popen([sys.executable, '-ISB', '-c', program, str(files.REPO)], **kwargs)
        with patch.object(files.subprocess, 'Popen', side_effect=child):
            with files.worker_guard(lib.catalog()[0], 'download', 'other') as gate:
                gate.tick(force=True)
                gate.ask(b'C', b'COMMIT\n')
                gate.live()
            self.assertEqual(gate.process.returncode, 0)

    def test_renter_stops_checks_immediately(self):
        with patch.object(admin.safety, 'docker_empty', side_effect=SafetyError('rental')), \
                patch.object(admin.lifecycle, 'service_state', side_effect=AssertionError):
            with self.assertRaisesRegex(SafetyError, 'rental'):
                admin.idle()


if __name__ == '__main__':
    unittest.main()
