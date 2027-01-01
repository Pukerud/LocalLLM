"""Offline UI regressions; no real lifecycle operation or model generation."""
from contextlib import redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from localllm.hive import hostllm_menu as M
from menu_render_fixture import DATA, fixture_inventory


class Menu(unittest.TestCase):
    def test_unique_process_not_one_line_per_gpu(self):
        raw = '\n'.join(['110987, /some/private/runtime/strata'] * 4)
        self.assertEqual(M.compute_summary(raw), '1 process (strata)')
        self.assertNotIn('110987', M.compute_summary(raw))
        self.assertNotIn('/some/private', M.compute_summary(raw))
        self.assertEqual(M.compute_summary(None), 'UNKNOWN')
        self.assertEqual(M.compute_summary(''), 'idle')

    def test_two_processes_stay_two(self):
        self.assertEqual(M.compute_summary('1, /bin/strata\n1, /bin/strata\n2, /bin/renderer'), '2 processes (renderer, strata)')

    def test_terminal_escape_from_process_name_cannot_inject_colour(self):
        self.assertNotIn('\x1b', M.compute_summary('1, /bin/evil\x1b[31m'))

    def test_modern_and_plain_layouts_have_exact_width(self):
        for width in (42, 54, 64, 80, 92):
            for color in (False, True):
                for unicode in (False, True):
                    with self.subTest(width=width, color=color, unicode=unicode):
                        text = M.render_menu(DATA, width=width, color=color, unicode=unicode)
                        self.assertTrue(all(M.cells(line) == width for line in text.splitlines()))
                        self.assertIn('HIVE MODELS', text)
                        for removed in ('LOCAL HOSTING', 'manual session', '[1]', '[7]'):
                            self.assertNotIn(removed, text)
                        if not color:
                            self.assertNotIn('\x1b', text)

    def test_all_stable_ids_and_clear_lock_are_visible(self):
        for width in (54, 80, 92):
            text = M.render_menu(DATA, width=width, color=False, unicode=False)
            for n in (9, 10, 11, 12, 18, 24, 25, 26, 27, 28, 29):
                self.assertEqual(text.count(f'[{n}]'), 1)
            for n in (21,22,23):
                self.assertNotIn(f'[{n}]', text)
            self.assertIn('LOCKED', text)
            self.assertIn('SELECTED', text)
            self.assertNotIn('0.1.46/source/engine', text)

    def test_details_list_only_hive_profiles(self):
        with patch.object(M, 'qwen4_authorized', return_value=None), \
                patch.object(M, 'llama_authorized', return_value=None), redirect_stdout(io.StringIO()) as out:
            M.details()
        text = out.getvalue()
        self.assertIn('[12] Swift', text)
        self.assertIn('[18] SC117', text)
        self.assertNotIn('[1]', text)
        self.assertNotIn('[7]', text)

    def test_selected_is_hive_selection_not_claim_about_running_model(self):
        d = copy.deepcopy(DATA)
        d['selected'] = 'swift15u-q8'
        text = M.render_menu(d, color=False, unicode=False)
        selected = next(line for line in text.splitlines() if 'SELECTED' in line)
        self.assertIn('[12]', selected)
        self.assertIn(DATA['running'], text)

    def test_busy_and_unknown_states_are_not_hidden(self):
        for state in ('BUSY', 'UNKNOWN'):
            d = {**DATA, 'docker': state, 'admission': 'unknown', 'gpus': None}
            text = M.render_menu(d, color=False, unicode=False)
            self.assertIn(state, text)
            self.assertIn('VRAM    UNKNOWN', text)

    def test_api_activity_is_visible_even_without_renters(self):
        metrics = 'llamacpp:requests_processing 1\nllamacpp:requests_deferred 0'
        with patch.object(M.status, 'get', return_value=metrics) as get, \
                patch.object(M, 'query', return_value='one socket\nanother socket') as q:
            api = M.api_activity(True)
        self.assertEqual(api, {'requests': (1, 0), 'connections': 2})
        get.assert_called_once_with(M.Nano95.LAN, '/metrics')
        self.assertEqual(q.call_args.args[0][0], 'ss')
        d = {**DATA, 'docker': 'clear', 'admission': 'active', 'api': api}
        text = M.render_menu(d, width=92, color=False, unicode=False)
        self.assertIn('Docker clear', text)
        self.assertIn('2 open TCP / 1 running / 0 queued', text)
        self.assertIn('Let requests finish', text)

    def test_idle_keepalive_and_failed_api_probe_are_not_called_idle(self):
        metrics = 'llamacpp:requests_processing 0\nllamacpp:requests_deferred 0'
        with patch.object(M.status, 'get', return_value=metrics), patch.object(M, 'query', return_value='one socket'):
            api = M.api_activity(True)
        text = M.render_menu({**DATA, 'api': api}, width=92, color=False)
        self.assertIn('1 open TCP / 0 running / 0 queued', text)
        self.assertIn('close idle clients', text)
        for raw in (metrics+'\n'+metrics, None):
            with patch.object(M.status, 'get', return_value=raw), patch.object(M, 'query', return_value=None):
                self.assertEqual(M.api_activity(True), {'requests': None, 'connections': None})
        with patch.object(M, 'query', return_value='') as q:
            self.assertEqual(M.api_activity(False), {'requests': None, 'connections': 0})
            self.assertEqual(q.call_count, 1)

    def test_glimmer_selected_with_exact_approval_does_not_hide_nano95(self):
        data = {**DATA, 'selected': M.GLIMMER, 'glimmer_case': 'q4-p15', 'nano95_drafts': 0}
        text = M.render_menu(data, width=92, color=False, unicode=False)
        nano, glimmer = text.split('[26]', 1)[1].split('[27]', 1)
        self.assertIn('NemoChonk', nano)
        self.assertIn('MTP off', nano)
        self.assertNotIn('SELECTED', nano)
        self.assertIn('Muse Glimmer', glimmer)
        self.assertIn('SELECTED  2x1M / q4-p15', glimmer)
        self.assertIn('Uncensored Q4_K_M', glimmer)
        data['glimmer_case'] = 'q8-p7'
        text = M.render_menu(data, width=80, color=False, unicode=False).split('[27]', 1)[1]
        self.assertIn('Uncensored Q8_0', text)
        self.assertIn('SELECTED  2x1M / q8-p7', text)
        self.assertNotIn('Q4', text)

    def snapshot(self, active, selected, *, ready=True, metrics=None, docker=''):
        with patch.object(M, 'query', side_effect=[docker, 'active', 'one socket', '', '']), \
                patch.object(M, 'selected_profile', return_value=selected), \
                patch.object(M.library, 'inventory', return_value=DATA['inventory']), \
                patch.object(M.library, 'free_space', return_value=DATA['free']), \
                patch.object(M, 'native66_authorized', return_value=False), \
                patch.object(M, 'glimmer_authorized', return_value=None), \
                patch.object(M, 'nano95_authorized', return_value=0), \
                patch.object(M.Qwen4, 'authorize_activation', return_value={'case': 'quad-4-cuda74-overlap', 'phase': 'normal-hive'}), \
                patch.object(M.status, 'ready', return_value=ready) as probe, \
                patch.object(M.status, 'get', return_value=metrics):
            data = M.snapshot(active)
            if docker:
                probe.assert_not_called()
            return data

    def test_llama_api_badge_is_display_only_and_requires_matching_live_metrics(self):
        for profile in (M.GLIMMER, M.NANO95, M.HY41):
            data = self.snapshot('unmanaged', profile, metrics='llamacpp:requests_processing 0\nllamacpp:requests_deferred 0')
            text = M.render_menu(data, color=False, unicode=False)
            self.assertIn('API LIVE', text)
            self.assertIn('close idle clients', text)
            self.assertEqual(data['active'], 'unmanaged')
            self.assertEqual(self.snapshot('unmanaged', profile)['api_state'], 'CHECK')
            self.assertEqual(self.snapshot('unmanaged', profile, docker='renter')['api_state'], 'CHECK')

    def test_disk_first_stable_numbers_missing_last_even_when_selected_or_approved(self):
        d = {**DATA, 'inventory': fixture_inventory({24, 25, 28}), 'selected': M.status.SWIFT}
        for width in (32, 42, 54, 64, 80, 92):
            text = M.render_menu(d, width=width, unicode=False)
            self.assertTrue(all(M.cells(line) == width for line in text.splitlines()))
            expected = ['ON DISK (3)', '[24]', '[25]', '[28]', 'NEEDS DOWNLOAD (3)', '[12]',
                        'SELECTED', 'DOWNLOAD', '[18]', 'LOW SPACE', '[29]', 'UNAVAILABLE', '[26]', '[27]']
            positions = [text.index(word, text.index('[12]') if word == 'DOWNLOAD' else 0) for word in expected]
            self.assertEqual(positions, sorted(positions))
            for label in ('[s] Storage / delete', '[r] Refresh', '[11] Exit', '30.2 GiB', 'RETIRED'):
                self.assertIn(label, text)
        self.assertIn('92.0 GiB for downloads', text)
        self.assertIn('enter number to download', text)
        self.assertNotIn('LOW SPACE', M.render_menu({**d, 'free': 300 * M.library.GIB}))

    def test_setup_check_resume_and_verify_remain_separate(self):
        from dataclasses import replace
        inventory = fixture_inventory({24, 25, 28})
        for key in (M.status.SWIFT, M.SC117.HIVE_PROFILE):
            row = inventory[key]
            missing = tuple((a, (1, i, a.length if key == M.status.SWIFT else a.length // 2))
                            for i, (a, _) in enumerate(row.missing))
            inventory[key] = replace(row, missing=missing)
        inventory[M.NATIVE66] = replace(inventory[M.NATIVE66], setup=('pack',))
        inventory[M.QWEN4] = replace(inventory[M.QWEN4], invalid=('link',))
        text = M.render_menu(dict(DATA, inventory=inventory), width=92)
        self.assertRegex(text, r'NEEDS SETUP +137\.9 GiB')
        self.assertIn('CHECK FILES (1)', text)
        self.assertLess(text.index('CHECK FILES (1)'), text.index('NEEDS DOWNLOAD'))
        self.assertRegex(text, r'\[12\].*VERIFY +0\.0 GiB')
        self.assertRegex(text, r'\[18\].*RESUME +65\.6 GiB')

    def test_compact_ssh_screen_keeps_selection_sizes_controls_and_status(self):
        for selected in (M.NATIVE66, M.HY41, M.status.SWIFT):
            data = dict(DATA, api={'connections': 0, 'requests': (0, 0)}, selected=selected,
                        inventory=fixture_inventory({24, 25, 28}), hy41_strata=True)
            text = M.render_menu(data, width=80, height=24, unicode=False)
            self.assertLessEqual(len(text.splitlines()), 23)  # reserve a prompt line
            self.assertNotIn('~', text)
            for label in ('SELECTED', 'Docker clear', 'OctaSpace active', '0 queued', '1 process', 'G3',
                          '184.7 GiB', '[s] Storage / delete', '[11] Exit / q'):
                self.assertIn(label, text)

    def test_approvals_cannot_hide_missing_and_no_fake_download_for_a_merged_model(self):
        text = M.render_menu({**DATA, 'inventory': fixture_inventory(set()), 'hy41_case': M.Hy41.CASE})
        self.assertNotIn('ON DISK', text)
        self.assertIn('NEEDS DOWNLOAD (6)', text)
        self.assertIn('MISSING / OFFLINE BUILD', text)
        self.assertNotIn('Q4 KV', text)

    def test_missing_hy41_changes_section_despite_retained_strata_approval(self):
        data = dict(DATA, inventory=fixture_inventory({24, 25}), selected=M.QWEN4,
                    qwen4_case='quad-4-cuda74-overlap', hy41_strata=True)
        for width, height in ((80, 24), (92, 32)):
            text = M.render_menu(data, width=width, height=height, unicode=False)
            disk, missing = text.split('NEEDS DOWNLOAD (4)')
            missing, retired = missing.split('UNAVAILABLE (2)')
            self.assertIn('ON DISK (2)', disk)
            self.assertNotIn('[28]', disk)
            self.assertNotIn('2x1M / Strata', text)
            self.assertIn('enter number for options', missing)
            self.assertRegex(missing, r'\[28\].*MISSING / OFFLINE BUILD')
            self.assertIn('[26]', retired)
            self.assertIn('[27]', retired)
            self.assertNotIn('[28]', retired)

    def test_strata_route_is_not_the_legacy_llama_permission(self):
        metrics = json.dumps({'engine': {'model': M.HY41}, 'live': {'running': 1, 'queued': 0}})
        with patch.object(M, 'hy41_strata', return_value=True):
            data = self.snapshot('none', M.HY41, metrics=metrics)
        text = M.render_menu(data)
        self.assertIn('2x1M / Strata', text)
        self.assertIn('1 running / 0 queued', text)
        self.assertNotIn('llama.cpp', text)

    def test_hy41_selected_locked_and_active_are_separate(self):
        data = {**DATA, 'selected': M.HY41, 'hy41_case': None}
        for width in (32, 42, 80):
            row = M.render_menu(data, width=width).split('[28]', 1)[1]
            self.assertIn('SELECTED', row)
            self.assertIn('LOCKED', row)
        data['hy41_case'] = M.Hy41.CASE
        row = M.render_menu(data).split('[28]', 1)[1]
        self.assertIn('Hy4.1-Flash 220B GSQ-RCO Q3_K_S + GCSA', row)
        self.assertIn('SELECTED  2x1M / Q4 KV', row)
        self.assertNotIn('LOCKED', row)
        live = self.snapshot('unmanaged', M.HY41, metrics='llamacpp:requests_processing 0\nllamacpp:requests_deferred 0')
        self.assertEqual(live['running'], 'Hy4.1-Flash GSQ-RCO + GCSA / llama.cpp')

    def test_qwen_versioned_and_legacy_state_require_the_actual_process(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(M, 'BASE', Path(tmp)):
            identity = M.proc(os.getpid())
            state = {'profile': M.QWEN4, 'identity': identity}
            path = Path(tmp) / M.Qwen4.CUDA74_HOME.name / 'server.json'
            path.parent.mkdir()
            path.write_text(json.dumps(state))
            self.assertIn('0.1.74', M.running_label('strata'))
            metrics = json.dumps({'engine': {'model': M.QWEN4}, 'live': {'running': 1, 'queued': 2}})
            data = self.snapshot('strata', M.QWEN4, metrics=metrics)
            self.assertIn('API LIVE', M.render_menu(data))
            self.assertIn('1 running / 2 queued', M.render_menu(data))
            self.assertEqual(self.snapshot('strata', M.QWEN4, ready=False)['api_state'], 'NOT READY')
            identity['start_ticks'] += 1
            path.write_text(json.dumps(state))
            self.assertIn('unverified', M.running_label('strata'))
            self.assertEqual(self.snapshot('strata', M.QWEN4)['api_state'], 'CHECK')
            identity['start_ticks'] -= 1
            legacy = Path(tmp) / M.QWEN4 / 'server.json'
            legacy.parent.mkdir()
            legacy.write_text(json.dumps(state))
            self.assertIn('Qwen4', M.running_label('strata'))
            self.assertNotIn('0.1.74', M.running_label('strata'))
            path.unlink()
            path.symlink_to(legacy)
            self.assertNotIn('0.1.74', M.running_label('strata'))
            legacy.write_text(json.dumps(dict(state, profile='different')))
            self.assertIn('unverified', M.running_label('strata'))

    def test_historical_profiles_recognized_but_not_selectable(self):
        for key in (M.CANDIDATE, M.TUNED, 'unsloth-v31-iq4xs-q8-cvec-2slot-v0146'):
            self.assertIn(key, M.PROFILES)
            text = M.render_menu({**DATA,'selected':key}, width=92, color=False, unicode=False)
            self.assertNotIn('SELECTED',text)

    def test_native66_and_qwen4_approvals_are_independent(self):
        data={**DATA,'selected':M.NATIVE66,'native66_authorized':True,'qwen4_case':None}
        text=M.render_menu(data,width=92,color=False,unicode=False)
        current,candidate=text.split('[24]',1)[1].split('[25]',1)
        self.assertIn('512K YaRN2 / TRIAL',current)
        self.assertIn('SELECTED',current)
        self.assertIn('LOCKED',candidate)
        text=M.render_menu({**data,'native66_authorized':False,'qwen4_case':'pair','selected':M.QWEN4},width=92,color=False,unicode=False)
        current,candidate=text.split('[24]',1)[1].split('[25]',1)
        self.assertIn('LOCKED',current)
        self.assertIn('VERIFIED',candidate)
        self.assertIn('SELECTED',candidate)

    def test_render_is_pure_no_external_command_or_live_state(self):
        with patch.object(M, 'query', side_effect=AssertionError('No real command')), patch.object(M, 'selected_profile', side_effect=AssertionError('No real state')):
            M.render_menu(DATA)

    def test_colour_clipping_preserves_width_and_resets(self):
        text = '\x1b[31m' + 'A' * 100 + '\x1b[0m'
        result = M.clip(text, 10)
        self.assertEqual(M.cells(result), 10)
        self.assertTrue(result.endswith('\x1b[0m'))


if __name__ == '__main__':
    unittest.main()
