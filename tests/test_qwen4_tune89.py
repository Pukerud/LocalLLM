import copy
import unittest
from unittest.mock import patch

from localllm.qwen4 import qwen4_heretic_profile as P, release89_comparison as B
from localllm.strata import strata_launcher as launcher
from test_qwen4_cuda89 import arm

V = P.C89


class TuningMatrix(unittest.TestCase):
    def test_reviewed_configs_on_both_endpoints(self):
        for isolated in (True, False):
            base = P.configuration(V.NATIVE, trial=isolated)
            for case, (cuts, cap, ratio, batch, width) in V.TUNING.items():
                with self.subTest(case=case, isolated=isolated):
                    config = P.configuration(case, trial=isolated)
                    self.assertEqual(P.case_recipe(case), (4,2,cap,32768,cuts,2,False,True))
                    self.assertEqual(P.case_state(case, isolated), P.case_state(V.NATIVE, isolated))
                    self.assertEqual(P.case_runtime(case), (V.VERSION, V.SOURCE, V.ENGINE))
                    self.assertNotEqual(P.case_state(case, isolated), P.case_state(case, not isolated))
                    expected = copy.deepcopy(base)
                    expected['args'][expected['args'].index('--prefill')+1] = str(cap)
                    if width:
                        expected['args'] += ['--lookup-max-t', '6']
                    expected['layer_split'] = cuts
                    expected['env'].update(STRATA_QFUSE='1', STRATA_PLE_COMPACT='1', STRATA_PLE_COPY_STREAM='1',
                                           STRATA_PREFILL_PIPE=str(ratio))
                    if case == V.COMPAT:
                        expected['env'].update(STRATA_KQP_CUDA='0', STRATA_HC_BF16TC='0', STRATA_K256_CPASYNC='0',
                                               STRATA_DQ_FAST='0', STRATA_Q8_V70='0', STRATA_MMVQ_IL_86Q='0',
                                               STRATA_ATTN_PF='0', STRATA_UC_SWZ='0')
                    if batch:
                        expected['env'].update(STRATA_BATCH_QSA_STREAM_OPT='1', STRATA_BATCH_SIDE_MIXER='1',
                                               STRATA_BATCH_SLOT_RUNS='1')
                    self.assertEqual(config, expected)
                    self.assertEqual(config['vision'], P.configuration(P.C74.OVERLAP)['vision'])
                    self.assertEqual(P.configuration(V.NATIVE, trial=isolated), base)
        self.assertEqual({r[1] for r in V.TUNING.values()}, {1024,2048,3072})
        self.assertEqual({r[0] for r in V.TUNING.values()}, {'8,20,32','9,20,31','10,20,30'})
        self.assertEqual(sum(bool(r[4]) for r in V.TUNING.values()), 1)

    def test_compat_changes_only_new_ampere_defaults(self):
        for isolated in (False, True):
            before = P.configuration(V.BALANCED, trial=isolated)
            after = P.configuration(V.COMPAT, trial=isolated)
            changes = {'STRATA_'+key:'0' for key in V.AMPERE_ADDITIONS}
            self.assertFalse(before['env'].keys() & changes.keys())
            self.assertEqual(after, dict(before, env={**before['env'], **changes}))
            self.assertEqual(after['env']['STRATA_RTX30_Q4_EXACT'], '1')
            self.assertEqual(P.configuration(V.BALANCED, trial=isolated), before)

    def test_exact_permissions_and_recipe_family(self):
        with patch.object(P.F, 'digest', return_value='f'*64):
            for case in V.TUNING:
                grant = P.commissioning_contract(case, 1500, boot_id='mock')
                self.assertEqual(grant['control_tree_sha256'], V.RETAINED_CONTROL)
                self.assertEqual(grant['configurations'], {case:P.configuration(case, trial=True)})
                self.assertNotEqual(grant, P.contract(case))
                with self.assertRaises(P.SafetyError):
                    P.contract(case, trial=True)
                state = dict(recipe=case, profile=P.PROFILE, runtime_version=V.VERSION, source_commit=V.SOURCE,
                             allowed_executables=['python',str(V.ENGINE),'vision'])
                self.assertTrue(launcher.qwen4_release_family(state))
                self.assertFalse(launcher.qwen4_release_family(dict(state, recipe=case+'-unknown')))
                self.assertFalse(launcher.qwen4_release_family(dict(state, source_commit=P.C74.SOURCE)))
        with self.assertRaises(P.SafetyError):
            V.recipe(P.case_recipe(V.NATIVE),'arbitrary')


def trial(mode='candidate', speed=1.025):
    r = arm(mode, speed)
    for row in r['rounds']:
        for k in ('short','long'):
            row[k]['tg'] = 100*speed
    warm = r['warm_round'] = copy.deepcopy(r['rounds'][0])
    for k in B.WORK:
        for stream in warm[k].get('rows', [warm[k]]):
            stream['body_sha256'] += '-warm'
    r['join'].update(writers_input=[3506]*3, writers_output=[384]*3, reader_input=28578)
    r['high'] = dict(version=r['version'], scores=[dict(request=str(i),input=87,parsed=True,correct=True,
                      numeric=True,final_sha256='abc') for i in range(8)])
    r['copies'] = [dict(body_sha256=str(i), p=256, n=200, cache=0, correct=True) for i in range(3)]
    return r


class TuneDecision(unittest.TestCase):
    def setUp(self):
        self.base = trial('baseline',1)

    def test_reference_and_candidate_endpoints(self):
        from qwen4_tune89_client import endpoint
        for mode, loopback, version in (('baseline-loopback', True, P.C74.VERSION),
                                        ('baseline', False, P.C74.VERSION),
                                        ('candidate', True, V.VERSION), ('lan', False, V.VERSION)):
            c = endpoint(mode)
            self.assertEqual((c.host, c.port), ('127.0.0.1', P.BENCH_PORT) if loopback else ('192.168.1.69', 8080))
            self.assertEqual((c.version, c.slots), (version, 4))

    def test_short_question_match_does_not_require_identical_answers(self):
        candidate = trial()
        work = [dict(request=str(i), input=60, output=2, finish='stop') for i in range(20)]
        self.base['quality']['holdout_work'] = work
        with self.assertRaisesRegex(ValueError, 'short question'):
            B.tuning_decision(self.base, candidate)
        other = candidate['quality']['holdout_work'] = copy.deepcopy(work)
        other[6]['output'] = 3
        self.assertTrue(B.tuning_decision(self.base, candidate)['eligible'])
        for k, v in [('input', 59), ('request', 'different')]:
            other[6] = dict(work[6], **{k:v})
            with self.assertRaisesRegex(ValueError, 'short question'):
                B.tuning_decision(self.base, candidate)

    def test_bounded_gain(self):
        for mode in ('candidate','lan'):
            r = trial(mode)
            self.assertTrue(B.tuning_decision(self.base,r,lan=mode=='lan')['eligible'])
            r['high']['scores'][5]['numeric'] = False
            self.assertFalse(B.tuning_decision(self.base,r,lan=mode=='lan')['eligible'])

    def test_no_decode_or_copy_trade(self):
        for key in ('short','long'):
            fast = trial()
            for r in fast['rounds']:
                r[key]['tg'] = 97
            self.assertFalse(B.tuning_decision(self.base,fast)['eligible'])
        fast = trial()
        fast['copies'][0]['correct'] = False
        self.assertEqual(B.tuning_decision(self.base,fast)['lost_copies'],[1])
        fast['copies'][0]['cache'] = 1
        with self.assertRaises(ValueError):
            B.tuning_decision(self.base,fast)

    def test_require_net_time_gain_and_two_lan_wins(self):
        fast = trial()
        fast['rounds'][-1]['mixed']['wall_s'] *= 2
        self.assertTrue(B.compare(self.base,fast)['eligible'])
        self.assertFalse(B.tuning_decision(self.base,fast)['eligible'])
        lan = trial('lan')
        lan['rounds'][0] = self.base['rounds'][0]
        self.assertFalse(B.tuning_decision(self.base,lan,lan=True)['eligible'])

    def test_wrong_work(self):
        for section,key,value in [('lookup','input',49135),('join','reader_input',28579),('join','writers_output',[384]*2)]:
            r = trial()
            r[section][key] = value
            with self.assertRaises(ValueError):
                B.tuning_decision(self.base,r)
