"""CPU-only decisions and ownership/refusal regression for staged Qwen4 .74."""
import contextlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from localllm.qwen4 import qwen4_release_compare as R
from localllm.qwen4 import qwen4_heretic_profile as P
from localllm.qwen4 import qwen4_heretic_strata_launcher as L
from qwen4_heretic_client import cache_reuse
from qwen4_release_client import WRITER_CAP, writer_join

V = R.V


def row(s, gap=1., *, reader=3., solo=2., features=True):
    return {'features':features,'four':[{'wall_s':s},{'wall_s':s}],
            'mixed':{'wall_s':s,'last_ttft_s':s/2},
            'solo':[{'lines':n,'seconds':solo} for n in (180,1500)],
            'join':{'max_writer_gap_during_read_s':gap,'longest_writer_gap_s':gap,
                    'reader_ttft_s':reader,'emissions_during_prefill':[4,4,4]}}


class Compare(unittest.TestCase):
    def test_arm_only_changes_named_engine_or_scheduling_option(self):
        o=P.configuration(V.BASE,trial=True)
        a=P.configuration(V.PLAIN,trial=True)
        b=P.configuration(V.OVERLAP,trial=True)
        m=P.configuration(V.MTP,trial=True)
        self.assertEqual(a,{**o,'exe':str(V.ENGINE),'cwd':str(V.FRONTEND),'env':{**o['env'],'STRATA_Q4_OPT':'1'}})
        self.assertEqual(b,{**a,'env':{**a['env'],'STRATA_PIPED_CONCURRENT':'1','STRATA_PIPED_CONCURRENT_MIN':'8192'}})
        self.assertEqual(m,{**a,'env':{**a['env'],'STRATA_PIPED_MTP':'1','STRATA_BATCH_SELF_COMMIT':'0'},'drafting':'mtp',
                            'args':a['args']+['--mtp',str(P.MTP),'--batch-mtp','--spec-min-p','0.5']})
        self.assertEqual(a['gpu'],[0,1,3,2]);self.assertEqual(a['port'],P.BENCH_PORT)
        self.assertEqual(a['layer_split'],'8,20,32')
        self.assertNotIn('api_key',a)
        self.assertNotEqual(P.case_state(V.PLAIN,False),P.STATE_HOME)
        self.assertNotEqual(P.case_state(V.PLAIN,True),P.TRIAL_HOME)
        self.assertNotEqual(P.case_state(V.PLAIN,True),P.case_state(V.PLAIN,False))
        with self.assertRaisesRegex(R.E.SafetyError,'ordinary Hive'):
            P.contract(V.PLAIN,trial=True,lease='x',boot_id='x')

    def test_release_grant_is_exact_expiring_and_loopback(self):
        real=P.contract(V.PLAIN)
        g=P.commissioning_contract(V.PLAIN,1100,boot_id='new')
        self.assertEqual(real['release_component_sha256'],V.MANIFEST_SHA256)
        self.assertEqual(g['configurations'][V.PLAIN]['host'],'127.0.0.1')
        self.assertEqual(g['phase'],'hive-commissioning')
        for fixture,clock,ok in ((g,100,True),(g,1100,False),({**g,'boot':'old'},100,False),
            ({**g,'release_component_sha256':'0'*64},100,False)):
            with patch.object(P,'boot',return_value='new'),patch.object(P.time,'monotonic',return_value=clock), \
                 patch.object(P,'checked_json',return_value=fixture):
                if ok:self.assertEqual(P.authorize_activation(),g)
                else:
                    with self.assertRaises(R.E.SafetyError):P.authorize_activation()

    def test_offline_readiness_does_not_use_live_approval_or_gpu(self):
        with patch.object(P,'ready') as old,patch.object(V,'checked_payload') as new, \
             patch.object(P.FO,'verify') as frontend,patch.object(P,'authorize_activation') as grant:
            P.case_ready(V.PLAIN,full=True)
            old.assert_called_once_with(full=True);new.assert_called_once_with(full=True)
            frontend.assert_called_once_with(P.SOURCE,V.FRONTEND);grant.assert_not_called()

    def test_version_and_state_exactness(self):
        st={'recipe':V.PLAIN,'runtime_version':V.VERSION,'profile':P.PROFILE,'source_commit':V.SOURCE,
            'port':P.BENCH_PORT,'identity':{'uid':1000},'hive_launch_id_sha256':'hash','hive_commissioning':True,
            'allowed_executables':[str(P.PYTHON.resolve()),str(V.ENGINE),str(P.VISION)]}
        with patch.object(L.E,'strata_state',return_value=P.CUDA74_TRIAL_HOME), \
             patch.dict(L.os.environ,{'HIVE_STRATA_LAUNCH_ID':'x'}):
            L.variant(st,False,True)
            for drift in ({'source_commit':'bad'}, {'runtime_version':P.VERSION}, {'port':8080},
                          {'allowed_executables':[str(P.ENGINE)]}, {'hive_commissioning':False}):
                with self.subTest(drift=drift),self.assertRaises(R.E.SafetyError):L.variant({**st,**drift},False,True)
        with patch.object(L.E,'strata_state',return_value=P.TRIAL_HOME),self.assertRaisesRegex(R.E.SafetyError,'Wrong'):
            L.variant(st,False,True)

    def test_chooser_requires_real_gain_without_solo_or_feature_loss(self):
        for r in (row(9.9),row(8,solo=2.3),row(8,features=False)):
            self.assertEqual(R.compare({V.BASE:row(10),V.PLAIN:r}),V.BASE)
        a={V.BASE:row(10),V.PLAIN:row(8)}
        self.assertEqual(R.compare(a),V.PLAIN)
        b={**a,V.OVERLAP:{**row(8.1,.3,reader=3.7),'observed_concurrent_native_rows':48}}
        self.assertEqual(R.compare(b),V.OVERLAP)
        self.assertEqual(R.compare({**a,V.OVERLAP:row(8.1,.3,reader=3.7)}),V.PLAIN)
        self.assertEqual(R.compare({**a,V.OVERLAP:{**row(8.1,.3,reader=4.2),'observed_concurrent_native_rows':48}}),V.PLAIN)
        self.assertEqual(R.compare({**b,V.MTP:row(7)}),V.MTP)

    def test_mtp_needs_a_win_on_actual_workloads_and_no_longer_stream_pause(self):
        plain=row(5.2,2.9)
        mtp={**row(5.05,2.8),'observed_verify_counters':[(40,30)]*8}
        for r in (mtp, {**mtp,'observed_verify_counters':[]}, {**mtp,'four':row(5.3)['four']},
                  {**mtp,'join':{**mtp['join'],'max_writer_gap_during_read_s':3.0}},
                  {**mtp,'mixed':{**mtp['mixed'],'wall_s':5.3}}, {**mtp,'features':False}):
            self.assertEqual(R.mtp_wins(plain,r),r is mtp)

    def test_four_stream_drafts_not_inferred_from_one_nonzero_counter(self):
        b={'peak_occupied':4,'rows':[{'draft_n':40,'draft_accepted':30} for _ in range(4)]}
        self.assertEqual(R.active_drafts([b,b]),[(40,30)]*8)
        self.assertEqual(R.active_drafts([b],repetitions=1),[(40,30)]*4)
        for one in ({**b,'peak_occupied':3}, {**b,'rows':b['rows'][:3]},
                    {**b,'rows':b['rows'][:3]+[{'draft_n':29,'draft_accepted':30}]},
                    {**b,'rows':b['rows'][:3]+[{'draft_n':40,'draft_accepted':0}]}):
            with self.subTest(one=one),self.assertRaises(R.E.SafetyError):R.active_drafts([b,one])

    def test_mtp_start_is_one_loopback_trial_and_rollback_is_plain_74(self):
        s=R.Session(Path('/unused'),fallback=V.PLAIN)
        ref=row(5.2,2.9); trial={**row(5.05,3.0),'observed_verify_counters':[(40,30)]*8}
        proof={'features':True,'occupied':4,'short_retrieval':{'ordered_codes':4}}
        grant={'case':V.PLAIN};calls=[]
        def start(case,port):
            calls.append((case,port));s.active=(case,port,{'fixture':True});s.stage='loaded'
        with patch.object(s,'gate'),patch.object(R.Q,'require_miner_environment'), \
             patch.object(R,'measured_plain_reference',return_value=ref), \
             patch.object(P,'authorize_activation',return_value=grant),patch.object(P,'contract',return_value=grant), \
             patch.object(R.Q,'state',return_value=None),patch.object(P,'preflight'), \
             patch.object(s,'verify',return_value=({},{})),patch.object(R,'placement'),patch.object(R,'idle'), \
             patch.object(R,'stock_screen'),patch.object(R.S,'inspect_owned_workload'),patch.object(R.subprocess,'run'), \
             patch.object(R,'resource_ok',return_value=True),patch.object(R.Q,'resource_snapshot'), \
             patch.object(s,'start',side_effect=start),patch.object(s,'sample',side_effect=[trial,proof]):
            self.assertEqual(s.run_mtp(),proof)
            self.assertEqual(calls,[(V.MTP,P.BENCH_PORT),(V.PLAIN,R.LAN)])
        s.lan_confirmed=False;s.stage='loaded';s.active=(V.MTP,P.BENCH_PORT,{})
        with patch.object(s,'start') as rewind:s.hold_or_restore();rewind.assert_called_once_with(V.PLAIN,R.LAN)

    def test_partial_start_and_changed_ownership_never_trigger_retry(self):
        s=R.Session(Path('/unused'));s.stage='loading';s.base={'phase':'normal-hive'}
        s.expected_load=(V.PLAIN,P.BENCH_PORT);s.grant={'phase':'hive-commissioning'}
        with patch.object(s,'start') as start,patch.object(R,'replace_grant') as replace, \
             patch.object(R.Q,'selector_reservation',side_effect=contextlib.nullcontext):
            s.hold_or_restore();start.assert_not_called()
            s.close();replace.assert_called_once_with({'phase':'hive-commissioning'},s.base)
        s.stage='loaded';s.expected_load=None;s.active=(V.PLAIN,P.BENCH_PORT,{'pid':1});s.grant=s.base
        with patch.object(s,'gate',side_effect=R.E.SafetyError('fault gate')), \
             patch.object(R.Q,'selector_reservation',side_effect=contextlib.nullcontext), \
             patch.object(R.S,'stop_owned_v31') as stop,patch.object(R.S,'run') as start:
            with self.assertRaisesRegex(R.E.SafetyError,'fault gate'):s.hold_or_restore()
            stop.assert_not_called();start.assert_not_called()

    def test_low_ram_reference_only_measured_after_fresh_owned_loopback(self):
        s=R.Session(Path('/unused'))
        pre={'gpu_free_mib':[6599]*4,'temp_c':[63]*4,'ram_available_mib':20370}
        sampled=[]
        started=[]
        def start(case,port):
            started.append((case,port));s.active=(case,port,{'fixture':True})
        def sample(mode):
            sampled.append((s.active[0],s.active[1],mode))
            return {'features':True,'occupied':4}
        with patch.object(s,'gate'), patch.object(R.Q,'require_miner_environment'), \
             patch.object(P,'authorize_activation',return_value={'case':V.BASE}), \
             patch.object(P,'contract',return_value={'case':V.BASE}), \
             patch.object(R.Q,'state',return_value=None),patch.object(P,'preflight'), \
             patch.object(s,'verify',return_value=({},{})),patch.object(R,'placement'),patch.object(R,'idle'), \
             patch.object(R.subprocess,'run'),patch.object(R.Q,'resource_snapshot',return_value=pre), \
             patch.object(R,'compare',return_value=V.PLAIN),patch.object(s,'start',side_effect=start), \
             patch.object(s,'sample',side_effect=sample):
            self.assertTrue(s.run(overlap=False,mtp=False)['features'])
            self.assertEqual(started,[(V.BASE,P.BENCH_PORT),(V.PLAIN,P.BENCH_PORT),(V.PLAIN,8080)])
            self.assertEqual(sampled[0],(V.BASE,P.BENCH_PORT,'baseline-loopback'))

    def test_extra_or_ambiguous_stock_screen_refuses_before_stock_command(self):
        import subprocess
        one='\t1234.miner\t(12/04/26 11:00:00)\t(Detached)\n'
        for text in (one+one.replace('1234','1235'),one+one.replace('.miner','.miner-queryA'),one):
            r=subprocess.CompletedProcess([],0,text,'')
            with patch.object(R.subprocess,'run',return_value=r),self.assertRaises(R.E.SafetyError):
                R.stock_screen({} if text==one else {1:{}})
        r=subprocess.CompletedProcess([],1,'No Sockets found in /run/screen/S-root.\n','')
        with patch.object(R.subprocess,'run',return_value=r):self.assertIsNone(R.stock_screen({}))

    def test_stock_screen_procfs_exit_race_still_requires_exact_live_child(self):
        import subprocess
        listing = subprocess.CompletedProcess([], 0, '1234.miner  (Detached)\n', '')
        screen = dict(pid=1234, uid=0, ppid=1, pgid=1234, sid=1234, start_ticks=100,
                      exe='/usr/bin/screen', cmd=['SCREEN', '-c', '/hive/etc/screenrc.miner'])
        child = dict(screen, pid=1235, ppid=1234, exe='/usr/bin/bash',
                     cmd=['bash', '/hive/bin/miner-run', 'custom', '1'])
        wrapper = dict(child, pid=1236, ppid=1235, cmd=['bash', 'h-run.sh'])
        live = {p['pid']: p for p in (screen, child, wrapper)}
        dirs = [Path('/proc/1235'), Path('/proc/9999')]
        stat = '1235 (bash) S 1234 0 0'
        with patch.object(R.subprocess, 'run', return_value=listing), \
             patch.object(R.E, 'proc', side_effect=live.get), patch.object(Path, 'iterdir', return_value=dirs):
            for gone in (FileNotFoundError, ProcessLookupError):
                with self.subTest(gone=gone), patch.object(Path, 'read_text', side_effect=[stat, gone()]):
                    self.assertEqual(R.stock_screen({1236: wrapper}), screen)
            for rows in ([ProcessLookupError(), '9999 (job) S 1 0 0'], [stat, '9999 (extra) S 1234 0 0']):
                with patch.object(Path, 'read_text', side_effect=rows), self.assertRaises(R.E.SafetyError):
                    R.stock_screen({1236: wrapper})
            with patch.object(Path, 'read_text', side_effect=[stat, PermissionError()]), self.assertRaises(PermissionError):
                R.stock_screen({1236: wrapper})

            def change_during_scan():
                yield stat
                live[1235] = dict(child, start_ticks=101)
                raise ProcessLookupError

            with patch.object(Path, 'read_text', side_effect=change_during_scan()), self.assertRaises(R.E.SafetyError):
                R.stock_screen({1236: wrapper})

    def test_headroom_is_not_inferred_from_cuda_slot_count(self):
        s={'gpu_free_mib':[6656]*4,'temp_c':[72]*4,'ram_available_mib':27000}
        self.assertTrue(R.resource_ok(s,for_mtp=True))
        self.assertTrue(R.resource_ok({**s,'gpu_free_mib':[4600]*4}))
        self.assertFalse(R.resource_ok({**s,'gpu_free_mib':[4600]*4},for_mtp=True))
        self.assertFalse(R.resource_ok({**s,'ram_available_mib':15000}))

    def test_join_distinguishes_during_read_from_full_decode(self):
        import threading
        import time
        registered=threading.Event(); reader_done=threading.Event()
        def result(p,n,content,finish,ttft):
            return {'p':p,'n':n,'content':content,'finish':finish,'ttft':ttft,'max_emit_gap_s':.02,
                    'timings':{'cache_n':0},'usage':{'prompt_tokens_details':{'cached_tokens':0}}}
        class Stub:
            def stream(self,m,cap,*,on_emit=None):
                if cap==WRITER_CAP:
                    on_emit(time.monotonic()); registered.wait(timeout=1)
                    on_emit(time.monotonic()); reader_done.wait(timeout=1)
                    on_emit(time.monotonic())
                    return result(3510,cap,'fixture','length',.01)
                registered.set(); time.sleep(.05);reader_done.set()
                return result(28590,1,'63','stop',.05)
        j=writer_join(Stub())
        self.assertTrue(all(n>=1 for n in j['emissions_during_prefill']))
        self.assertLessEqual(j['max_writer_gap_during_read_s'],.051)


if __name__=='__main__':unittest.main()
