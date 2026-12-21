import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from localllm.qwen4 import qwen4_heretic_profile as P, qwen4_heretic_strata_launcher as L
from localllm.qwen4 import release89_comparison as bench
from localllm.strata import strata_launcher as common
from localllm.hive import hostllm_menu as menu, switch_status

V=P.C89


class PinnedRelease(unittest.TestCase):
    def test_exact_model_and_capacity(self):
        for trial in (True,False):
            a=P.configuration(P.C74.OVERLAP,trial=trial);b=P.configuration(V.OVERLAP,trial=trial)
            self.assertEqual({k for k in a.keys()|b.keys() if a.get(k)!=b.get(k)},
                             {'cwd','lib_dirs','exe','env','args','draft_costs'})
            self.assertEqual(b['args'],a['args']+['--mmap-experts'])
            self.assertEqual(b['vision'],a['vision']);self.assertFalse(b['vision']['gpu'])
            self.assertEqual(b['args'][b['args'].index('--max-context')+1],'1048576')
            self.assertEqual(b['env']['STRATA_RTX30_Q4_EXACT'],'1')
            self.assertEqual(b['env']['STRATA_ROUTE_TAIL_SKIP'],'0')
            self.assertEqual(a['env'].items() - b['env'].items(),set())
            self.assertEqual(P.case_recipe(V.OVERLAP),(4,2,2048,32768,'8,20,32',2,False,True))
            self.assertEqual(b['drafting'],'off')
            self.assertEqual((b['host'],b['port']),('127.0.0.1',18080) if trial else ('0.0.0.0',8080))
            self.assertNotEqual(P.case_state(V.OVERLAP,trial),P.case_state(P.C74.OVERLAP,trial))
            env=P.serving_environment(P.case_state(V.OVERLAP,trial))
            self.assertEqual(env['STRATA_START_RETRIES'],'0')
            self.assertEqual(env['STRATA_KEEP_LEFTOVERS'],'1')
            self.assertNotIn('STRATA_API_KEY',env)

    def test_engine_only_keeps_the_original_frontend_and_expert_arena(self):
        self.assertEqual(len(P.ALL_STATES),len(set(P.ALL_STATES)))
        for trial in (True,False):
            baseline=P.configuration(P.C74.OVERLAP,trial=trial)
            trial_cfg=P.configuration(V.NATIVE,trial=trial)
            self.assertEqual({k for k in baseline.keys()|trial_cfg.keys() if baseline.get(k)!=trial_cfg.get(k)},
                             {'env','exe'})
            self.assertEqual(trial_cfg['exe'],str(V.ENGINE))
            self.assertEqual(trial_cfg['cwd'],str(P.C74.FRONTEND))
            self.assertNotIn('--mmap-experts',trial_cfg['args'])
            self.assertEqual(trial_cfg['env']['STRATA_PIPED_CONCURRENT'],'1')
            self.assertEqual(trial_cfg['env']['STRATA_RTX30_Q4_EXACT'],'1')
            self.assertTrue(baseline['env'].items()<=trial_cfg['env'].items())
            self.assertEqual(P.case_state(V.NATIVE,trial),P.ENGINE89_TRIAL_HOME if trial else P.ENGINE89_HOME)
        with patch.object(P.F,'digest',return_value='a'*64):
            self.assertEqual(V.RETAINED_CONTROL,P.contract(V.NATIVE)['control_tree_sha256'])
        with self.assertRaises(P.SafetyError):V.configure({},'unknown')
        with self.assertRaisesRegex(ValueError,'changed high effort question'):
            h=dict(version='0.1.74',scores=[dict(request=str(i),input=86,parsed=True,correct=True,
                numeric=True,final_sha256='same') for i in range(8)])
            k=copy.deepcopy(h);k['version']=V.VERSION;k['scores'][2]['input']-=1
            bench.reasoning(h,k)

    def test_no_legacy_or_wrong_grant(self):
        with patch.object(P.F,'digest',return_value='a'*64):
            approval=P.contract(V.OVERLAP);temporary=P.commissioning_contract(V.OVERLAP,700,boot_id='test')
            self.assertIn('localllm/qwen4/qwen4_cuda89.py',approval['policy'])
            self.assertEqual(approval['release_component_sha256'],V.MANIFEST_SHA256)
            self.assertEqual(approval['control_tree_sha256'],V.FRONTEND_TREE)
            self.assertNotEqual(P.contract(P.C74.OVERLAP)['scope'],approval['scope'])
            self.assertEqual(temporary['configurations'][V.OVERLAP]['host'],'127.0.0.1')
            self.assertEqual(temporary['phase'],'hive-commissioning')
            with self.assertRaises(P.SafetyError):P.contract(V.OVERLAP,trial=True)
            with patch.object(P,'authorize_activation',return_value=temporary):
                with self.assertRaises(P.SafetyError):switch_status.target(P.HIVE_PROFILE)
            with patch.object(P,'authorize_activation',return_value=approval):
                self.assertIn(V.VERSION,str(switch_status.target(P.HIVE_PROFILE)))
            self.assertIn(P.CUDA89_HOME.name,[name for name,_,_ in menu.STATES])

    def test_no_cross_version_child_or_state(self):
        s=dict(profile=P.PROFILE,runtime_version=V.VERSION,port=8080,identity={'uid':1000},source_commit=V.SOURCE,
               recipe=V.OVERLAP,allowed_executables=[str(P.PYTHON.resolve()),str(V.ENGINE),str(P.VISION)],
               hive_launch_id_sha256='1'*64,hive_commissioning=False)
        self.assertTrue(common.qwen4_release_family(s))
        for k,v in [('source_commit',P.C74.SOURCE),('recipe',P.C74.OVERLAP),('runtime_version',P.C74.VERSION),
                    ('allowed_executables',['python',str(P.C74.ENGINE),'vision'])]:
            self.assertFalse(common.qwen4_release_family({**s,k:v}))
        with patch.dict(L.os.environ,HIVE_STRATA_LAUNCH_ID='fixture'),patch.object(L.E,'strata_state',return_value=P.CUDA89_HOME):
            L.variant(s,False)
            with self.assertRaises(P.SafetyError):L.variant(s,False,True)
        with patch.object(L.E,'strata_state',return_value=P.CUDA74_HOME):
            with self.assertRaises(P.SafetyError):L.variant(s,False)

    def test_fail_closed_overlay(self):
        for name in V.PATCHES:
            with self.assertRaises(P.SafetyError):V.patched(name,b'changed')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'source').write_text('x');(p/'alias').symlink_to('source')
            with self.assertRaises(P.SafetyError):V.fingerprint(p)


def arm(mode, speed=1.):
    seq=iter(range(100))
    def sample(lines=180,cap=192):
        return dict(body_sha256=str(next(seq)),lines=lines,p=3508 if lines==180 else 28588,n=cap,cache=0,seconds=1/speed)
    def burst(mixed):
        return dict(peak_occupied=4,peak_queued=0,wall_s=3/speed,
                    rows=[sample(1500 if i==3 and mixed else 180,192 if mixed else 512) for i in range(4)])
    rows=[dict(short=sample(),long=sample(1500),four=burst(False),mixed=burst(True)) for _ in range(2 if mode=='lan' else 5)]
    return dict(mode=mode,version=P.C74.VERSION if mode=='baseline' else V.VERSION,complete=True,slots=4,context=P.CONTEXT,
                quality=dict(features=True,reasoning=True,ordered_vision=True,tool_and_json=True,ui_host_origin=True,text='63',
                             holdout=[True]*20,cached_input=3525,reused=3500),rounds=rows,lookup=dict(ordered=4,input=49150,cache=0),
                join=dict(emissions_during_prefill=[1,1,1],max_writer_gap_during_read_s=.1,reader_ttft_s=3.))


class Decision(unittest.TestCase):
    def test_repeatable_two_percent_wins(self):
        a=arm('baseline');b=arm('candidate',1.02)
        self.assertTrue(bench.compare(a,b)['eligible'])
        self.assertAlmostEqual(bench.compare(a,b)['median_speedup_pct'],2.)
        self.assertTrue(bench.compare(a,arm('lan',1.02),lan=True)['eligible'])
        for speed in (1,1.005,.98):self.assertFalse(bench.compare(a,arm('candidate',speed))['eligible'])
        b['rounds'][:2]=a['rounds'][:2]
        self.assertFalse(bench.compare(a,b)['eligible'])

    def test_quality_and_streaming_win_over_speed(self):
        a=arm('baseline');b=arm('candidate',1.3)
        for key,value in [('holdout',[True]*19+[False]),('reused',3300)]:
            row=copy.deepcopy(b);row['quality'][key]=value
            self.assertFalse(bench.compare(a,row)['eligible'])
        b['join']['emissions_during_prefill'][0]=0
        self.assertFalse(bench.compare(a,b)['eligible'])

    def test_warm_round_must_match_but_is_not_scored(self):
        a=arm('baseline');b=arm('candidate',1.02)
        r=copy.deepcopy(a['rounds'][0]);r['short']['seconds']=100
        for k in bench.WORK:
            for q in r[k].get('rows',[r[k]]):q['body_sha256']+='-warm'
        a['warm_round']=r
        with self.assertRaises(ValueError):bench.compare(a,b)
        b['warm_round']=copy.deepcopy(r);b['warm_round']['short']['seconds']=1
        self.assertAlmostEqual(bench.compare(a,b)['median_speedup_pct'],2.)
        b['warm_round']['short']['cache']=12
        with self.assertRaises(ValueError):bench.compare(a,b)

    def test_high_effort_answers_cannot_be_traded_for_speed(self):
        base=arm('baseline');candidate=arm('candidate',1.05)
        high=dict(version=P.C74.VERSION,scores=[dict(request=str(i),input=90,parsed=True,correct=False,
            numeric=True,final_sha256=str(i)) for i in range(8)])
        new=copy.deepcopy(high);new['version']=V.VERSION
        self.assertTrue(bench.decision(base,candidate,high,new)['eligible'])
        new['scores'][1].update(numeric=False,final_sha256='different')
        decision=bench.decision(base,candidate,high,new)
        self.assertFalse(decision['eligible']);self.assertEqual([2],decision['lost_numeric'])
        self.assertEqual(7,decision['same_final'])
        for key,value in [('request','different'),('input',94),('parsed',False)]:
            broken=copy.deepcopy(new);broken['scores'][0][key]=value
            with self.assertRaises(ValueError):bench.decision(base,candidate,high,broken)

    def test_mismatched_evidence_never_promotes(self):
        for key,value in [('cache',1),('body_sha256','changed'),('seconds',math.nan),('p',99),('n',8)]:
            b=arm('candidate',1.5);b['rounds'][2]['short'][key]=value
            with self.assertRaises(ValueError):bench.compare(arm('baseline'),b)
        for field,value in [('context',524288),('slots',2),('version','0.1.74'),('complete',False)]:
            b=arm('candidate',1.5);b[field]=value
            with self.assertRaises(ValueError):bench.compare(arm('baseline'),b)
