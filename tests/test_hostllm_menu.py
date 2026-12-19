"""Offline UI regressions; no real lifecycle operation or model generation."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from localllm.hive import hostllm_menu as M
from menu_render_fixture import DATA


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
                        if not color:
                            self.assertNotIn('\x1b', text)

    def test_all_stable_ids_and_clear_lock_are_visible(self):
        for width in (54, 80, 92):
            text = M.render_menu(DATA, width=width, color=False, unicode=False)
            for n in (1, 7, 9, 10, 11, 12, 18, 24, 25, 26, 27):
                self.assertIn(f'[{n}]', text)
            for n in (21,22,23):
                self.assertNotIn(f'[{n}]', text)
            self.assertIn('LOCKED', text)
            self.assertIn('SELECTED', text)
            self.assertNotIn('0.1.46/source/engine', text)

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
        with patch.object(M, 'query', side_effect=[metrics, 'one socket\nanother socket']) as q:
            api = M.api_activity(True)
        self.assertEqual(api, {'requests': (1, 0), 'connections': 2})
        self.assertIn('/metrics', q.call_args_list[0].args[0][-1])
        self.assertEqual(q.call_args_list[1].args[0][0], 'ss')
        d = {**DATA, 'docker': 'clear', 'admission': 'active', 'api': api}
        text = M.render_menu(d, width=92, color=False, unicode=False)
        self.assertIn('Docker clear', text)
        self.assertIn('2 open TCP / 1 running / 0 queued', text)
        self.assertIn('Let requests finish', text)

    def test_idle_keepalive_and_failed_api_probe_are_not_called_idle(self):
        metrics = 'llamacpp:requests_processing 0\nllamacpp:requests_deferred 0'
        with patch.object(M, 'query', side_effect=[metrics, 'one socket']):
            api = M.api_activity(True)
        text = M.render_menu({**DATA, 'api': api}, width=92, color=False)
        self.assertIn('1 open TCP / 0 running / 0 queued', text)
        self.assertIn('close idle clients', text)
        for raw in (metrics+'\n'+metrics, None):
            with patch.object(M, 'query', side_effect=[raw, None]):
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
        self.assertIn('SELECTED / 2x1M / vision / xhigh / q4-p15', glimmer)
        self.assertIn('Uncensored Q4_K_M', glimmer)
        data['glimmer_case'] = 'q8-p7'
        text = M.render_menu(data, width=80, color=False, unicode=False).split('[27]', 1)[1]
        self.assertIn('Uncensored Q8_0', text)
        self.assertIn('SELECTED / 2x1M / vision / xhigh / q8-p7', text)
        self.assertNotIn('Q4', text)

    def test_llama_api_badge_is_display_only_and_requires_matching_live_metrics(self):
        for profile in (M.GLIMMER, M.NANO95):
            data = {**DATA, 'selected': profile, 'active': 'unmanaged',
                    'api': {'connections': 1, 'requests': (0, 0)}}
            text = M.render_menu(data, color=False, unicode=False)
            self.assertIn('API LIVE', text)
            self.assertIn('close idle clients', text)
            self.assertEqual(data['active'], 'unmanaged')
            data['api']['requests'] = None
            self.assertIn('CHECK', M.render_menu(data, color=False, unicode=False))

    def test_historical_profiles_recognized_but_not_selectable(self):
        for key in (M.CANDIDATE, M.TUNED, 'unsloth-v31-iq4xs-q8-cvec-2slot-v0146'):
            self.assertIn(key, M.PROFILES)
            text = M.render_menu({**DATA,'selected':key}, width=92, color=False, unicode=False)
            self.assertNotIn('SELECTED',text)

    def test_native66_and_qwen4_approvals_are_independent(self):
        data={**DATA,'selected':M.NATIVE66,'native66_authorized':True,'qwen4_case':None}
        text=M.render_menu(data,width=92,color=False,unicode=False)
        current,candidate=text.split('[24]',1)[1].split('[25]',1)
        self.assertIn('TRIAL AUTHORIZED',current)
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
