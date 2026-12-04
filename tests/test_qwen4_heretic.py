"""No live service, GPU, model download, or real approval mutation."""
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from localllm.core import engine_safety as E
from localllm.hive import hive_profile_switch as S
from localllm.qwen4 import qwen4_heretic_profile as P
from localllm.qwen4 import qwen4_heretic_strata_launcher as L
from localllm.qwen4 import qualify_qwen4_heretic as Q
from qwen4_heretic_client import cache_reuse, RECOVERY_PREFIX_TARGETS, RECOVERY_LONG_TARGETS
from localllm.qwen4 import commission_qwen4_hive as C


class Heretic(unittest.TestCase):
    def test_geometry_and_assets_never_change_in_tuning(self):
        for case in P.CASES:
            with self.subTest(case=case):
                cfg=P.configuration(case)
                args=cfg['args']
                self.assertEqual(args[args.index('--max-context')+1],'1048576')
                self.assertEqual(args[args.index('--native')+1],str(P.TRUNK))
                self.assertEqual(args[args.index('--ple-gguf')+1],str(P.F.FOLDER/P.F.MODEL))
                self.assertEqual(cfg['vision']['mmproj'],str(P.F.FOLDER/P.F.VISION))
                self.assertFalse(cfg['vision']['gpu'])
                for x in ('--control-vector','--rope-scaling','--rope-scale'):
                    self.assertNotIn(x,args)
                self.assertNotIn('max_tokens',cfg['sampling'])
                self.assertNotIn('api_key',cfg)
                self.assertEqual(cfg['env']['STRATA_ROUTE_TAIL_SKIP'],'0')
                self.assertEqual(cfg['parallel'],P.CASES[case][0])
                self.assertEqual((cfg['host'],cfg['port']),('0.0.0.0',8080))
                isolated=P.configuration(case,trial=True)
                self.assertEqual((isolated['host'],isolated['port']),('127.0.0.1',P.BENCH_PORT))
                self.assertEqual({**isolated,'host':cfg['host'],'port':cfg['port']},cfg)

    def test_postboot_topology_chunk_and_ladder_change_without_requantization(self):
        for case in P.RECOVERY_CASES:
            cfg=P.configuration(case,trial=True);args=cfg['args']
            self.assertEqual(cfg['gpu'],[0,2]);self.assertEqual(cfg['layer_split'],'20')
            self.assertEqual(args[args.index('--prefill')+1],'1024')
            for k in ('STRATA_HANDOFF_PIPE','STRATA_PREFILL_PIPE','STRATA_P2P_HANDOFF','STRATA_PIPED_CONCURRENT'):
                self.assertEqual(cfg['env'][k],'0')
            self.assertIn('--no-prefill-borrow',args)
        self.assertNotIn('base',C.RECOVERY_MODES)
        steps=RECOVERY_PREFIX_TARGETS+RECOVERY_LONG_TARGETS
        self.assertEqual(tuple(sorted(set(steps))),steps)
        self.assertLess(131072,steps[3]);self.assertGreaterEqual(steps[-1],1_020_000)
        self.assertLess(steps[-1]+128,P.CONTEXT)
        self.assertTrue(C.progressive_headroom({'gpu_free_mib':[1600]*4,'temp_c':[70]*4,'ram_available_mib':25000}))
        self.assertFalse(C.progressive_headroom({'gpu_free_mib':[1500]*4,'temp_c':[70]*4,'ram_available_mib':25000}))

    def test_pinned_single_slot_idle_metrics_do_not_overlap_busy_or_batch(self):
        v={'state':'idle','phase':None,'queued':0}
        self.assertTrue(C.idle_metrics(v,1))
        self.assertFalse(C.idle_metrics(v,2))
        self.assertFalse(C.idle_metrics({**v,'state':'reading'},1))
        self.assertFalse(C.idle_metrics({**v,'queued':True},1))
        self.assertFalse(C.idle_metrics({**v,'parallel':1},1))
        self.assertFalse(C.idle_metrics({**v,'running':1},2))
        self.assertTrue(C.idle_metrics({**v,'running':0,'parallel':2},2))
        self.assertNotIn('recover-2gpu-pair',C.RECOVERY_MODES)
        self.assertEqual(dict(C.RECOVERY_MODES[P.RECOVERY_PAIR_RUN])['recovery-near1m'],1800)
        self.assertLess(900+sum(seconds for _,seconds in C.RECOVERY_MODES[P.RECOVERY_PAIR_RUN]),7200)
        base=P.configuration('recover-2gpu-pair',trial=True);candidate=P.configuration(P.RECOVERY_PAIR_RUN,trial=True)
        i=base['args'].index('--vram-reserve-mib')+1
        self.assertEqual((base['args'][i],candidate['args'][i]),('1536','4096'))
        base['args'][i]='4096'
        self.assertEqual(base,candidate)

    def test_retirement_keeps_owned_stop_outside_selectable_routes(self):
        for p in S.RETIRED_MENU_PROFILES:
            with patch.object(S,'inspect_owned_workload') as inspect,patch.object(S,'run') as run:
                with self.assertRaisesRegex(E.SafetyError,'retired'):
                    S.switch_profile(p)
                inspect.assert_not_called();run.assert_not_called()
        self.assertIn('--stop-owned-v3166',(P.REPO/'HostLLM.sh').read_text())

    def test_qwen4_locked_before_hive_or_health_changes(self):
        with patch.object(P,'authorize_activation',side_effect=E.SafetyError('locked')) as auth,patch.object(S,'inspect_owned_workload') as inspect,patch.object(S,'run') as run:
            with self.assertRaisesRegex(E.SafetyError,'locked'):
                S.switch_profile(P.PROFILE)
            auth.assert_called_once();inspect.assert_not_called();run.assert_not_called()

    def test_full_offline_verification_precedes_any_lock_or_hive_drain(self):
        with patch.object(Q,'require_miner_environment'),patch.object(Q,'health_gate'), \
                patch.object(P,'preflight',side_effect=E.SafetyError('missing bytes')) as verify, \
                patch.object(Q,'selector_reservation') as selector,patch.object(S,'stop_owned_v31') as stop:
            with self.assertRaisesRegex(E.SafetyError,'missing bytes'): Q.begin('fixture')
            verify.assert_called_once_with(offline=True,full=True)
            selector.assert_not_called();stop.assert_not_called()

    def test_stripped_miner_command_environment_refuses_before_mutation(self):
        with patch.dict(Q.os.environ,{'PATH':'/usr/bin:/bin'},clear=True), \
                patch.object(Q,'health_gate') as health,patch.object(S,'stop_owned_v31') as stop:
            with self.assertRaisesRegex(E.SafetyError,'miner command environment'):Q.begin('fixture')
            health.assert_not_called();stop.assert_not_called()

    def test_range_resume_uses_only_the_exact_missing_bytes(self):
        class Response(io.BytesIO):
            status=206
            headers={'Content-Range':'bytes 5-9/10'}
        with tempfile.TemporaryDirectory() as d:
            prefix=Path(d)/'candidate.partial';prefix.write_bytes(b'abc')
            chunk=prefix.with_name('candidate.partial.3-10');chunk.write_bytes(b'de')
            with patch.object(P.F,'require_file',side_effect=lambda p:p.stat()), \
                    patch.object(P.F,'urlopen',return_value=Response(b'fghij')) as get:
                P.F.range_fetch('https://example.invalid/exact',prefix,10,3)
                self.assertEqual(get.call_args.args[0].get_header('Range'),'bytes=5-9')
            self.assertEqual(prefix.read_bytes(),b'abcdefghij')
            self.assertFalse(chunk.exists())

    def test_range_refuses_a_full_response_instead_of_appending_it(self):
        class Response(io.BytesIO):
            status=200
            headers={}
        with tempfile.TemporaryDirectory() as d:
            prefix=Path(d)/'candidate.partial';prefix.write_bytes(b'abc')
            with patch.object(P.F,'urlopen',return_value=Response(b'abcdefghij')), \
                    self.assertRaisesRegex(RuntimeError,'exact pinned byte range'):
                P.F.range_fetch('https://example.invalid/exact',prefix,10,3)
            self.assertEqual(prefix.read_bytes(),b'abc')

    def test_cache_measurement_cannot_turn_missing_or_inconsistent_data_into_cold(self):
        good={'p':1000,'timings':{'cache_n':0},'usage':{'prompt_tokens_details':{'cached_tokens':0}}}
        self.assertEqual(cache_reuse(good),0)
        for d in ({'timings':{}},{'usage':{}},{'timings':{'cache_n':1}},{'timings':{'cache_n':False}}):
            with self.assertRaisesRegex(RuntimeError,'accounting'): cache_reuse({**good,**d})

    def test_two_slot_choice_uses_measured_pair_throughput_and_solo_slowdown(self):
        def r(wall,tps):
            return {'perf':{'samples':[{'fixture_lines':n,'seconds':wall} for n in (180,1500)]},
                    'concurrency':{f'pair-{i}':{'aggregate_output_tok_s':tps} for i in (0,1)}}
        self.assertEqual(Q.choose_pair({'pair':r(1,100),'pair64k':r(1,102),'pair-balanced':r(1.15,190)}),'pair')
        self.assertEqual(Q.choose_pair({'pair':r(1,100),'pair64k':r(1.04,110)}),'pair64k')

    def test_above_four_slot_headroom_uses_this_run_only(self):
        self.assertFalse(Q.four_slot_headroom([]))
        self.assertFalse(Q.four_slot_headroom([{'ram_available_mib':50000,'gpu_free_mib':[8000]*3}]))
        self.assertFalse(Q.four_slot_headroom([{'ram_available_mib':50000,'gpu_free_mib':[8000,8000,8000,4000]}]))
        self.assertTrue(Q.four_slot_headroom([{'ram_available_mib':50000,'gpu_free_mib':[8000]*4}]))

    def test_failed_hardware_restore_gate_holds_only_the_exact_current_lease(self):
        lease={'lease_id':'fixture'}
        with patch.object(Q.A,'hardware',side_effect=E.SafetyError('hardware refused')), \
                patch.object(Q,'exact_lease') as exact,patch.object(Q.H,'write_lease') as write:
            with self.assertRaisesRegex(E.SafetyError,'hardware refused'): Q.hold_on_hardware_gate(lease)
            exact.assert_called_once_with(lease)
            write.assert_called_once_with({**lease,'hardware_recovery_required':True})
        with patch.object(Q.A,'hardware',side_effect=E.SafetyError('hardware refused')), \
                patch.object(Q,'exact_lease',side_effect=E.SafetyError('lease changed')),patch.object(Q.H,'write_lease') as write:
            with self.assertRaisesRegex(E.SafetyError,'lease changed'): Q.hold_on_hardware_gate(lease)
            write.assert_not_called()

    def test_health_rejects_context_or_parallel_downgrade(self):
        status={'loaded':True,'model':P.PROFILE,'engine':P.VERSION,'context':{'max_positions':P.CONTEXT},'concurrency':{'serving':2}}
        with patch.object(L,'local_get',return_value=status):self.assertEqual(L.normalized_health(18080,2),status)
        for key,val in [('loaded',False),('model','old'),('engine','0.1.66'),('context',{'max_positions':524288}),('concurrency',{'serving':1})]:
            with self.subTest(key=key),patch.object(L,'local_get',return_value={**status,key:val}),self.assertRaises(E.SafetyError):
                L.normalized_health(18080,2)

    def test_stop_requires_exact_candidate_and_no_archive_identity(self):
        state={'profile':P.PROFILE,'runtime_version':P.VERSION,'source_commit':P.O.SOURCE_PIN,'port':8080,'identity':{'uid':1000}}
        with patch.dict(L.os.environ,{},clear=True),self.assertRaisesRegex(E.SafetyError,'token'):L.variant(state,False)
        with self.assertRaisesRegex(E.SafetyError,'Wrong'):L.variant({**state,'profile':S.v3166.HIVE_PROFILE},False)
        with self.assertRaisesRegex(E.SafetyError,'Wrong'):L.variant(state,True)

    def test_stale_or_unscoped_authorization_refused(self):
        with patch.object(P,'checked_json',return_value={'phase':'qualification','case':'base','boot':'old'}), patch.object(P,'boot',return_value='current'):
            with self.assertRaises(E.SafetyError):P.authorize_activation(trial=True,lease='b'*64)
        with patch.object(P,'checked_json',return_value={'phase':'qualification','case':'base'}),patch.object(P,'contract',return_value={'phase':'normal-hive','case':'base'}):
            with self.assertRaises(E.SafetyError):P.authorize_activation()

    def test_stock_hive_selection_waits_only_for_missing_metadata_then_checks_real_gate(self):
        selection=Mock();selection.is_symlink.return_value=False;selection.exists.side_effect=[False,True]
        stop=Mock();stop.exists.return_value=False;stop.is_symlink.return_value=False
        run=Mock();run.is_file.return_value=True;run.is_symlink.return_value=False
        with patch.object(L.H,'RUN',run),patch.object(L.H,'STOP',stop),patch.object(L.L,'HIVE_CUR_MINER',selection), \
                patch.object(L.L,'require_q4ks_candidate_authorization',return_value={'launch_id':'fixture'}) as gate, \
                patch.object(L.time,'sleep') as sleep:
            self.assertEqual(L.await_stock_hive_authorization(P.BENCH_PORT,cancelled=lambda:False),{'launch_id':'fixture'})
            sleep.assert_called_once();gate.assert_called_once_with(P.BENCH_PORT)
            gate.reset_mock()
            with self.assertRaisesRegex(E.SafetyError,'cancelled'):L.await_stock_hive_authorization(P.BENCH_PORT,cancelled=lambda:True)
            gate.assert_not_called()

    def test_commissioning_is_loopback_expiring_and_binds_current_boot(self):
        with patch.object(P,'contract',return_value={'case':'base'}):
            receipt=P.commissioning_contract('base',3100,boot_id='this-boot')
        self.assertEqual(receipt['configurations']['base'],P.configuration('base',trial=True))
        self.assertEqual(receipt['phase'],'hive-commissioning')
        for now,boot,want in [(1000,'this-boot',True),(3100,'this-boot',False),(1000,'other-boot',False)]:
            with self.subTest(now=now,boot=boot),patch.object(P,'checked_json',return_value=receipt), \
                    patch.object(P,'contract',return_value={'case':'base'}),patch.object(P,'boot',return_value=boot), \
                    patch.object(P.time,'monotonic',return_value=now):
                if want:self.assertEqual(P.authorize_activation(),receipt)
                else:
                    with self.assertRaises(E.SafetyError):P.authorize_activation()

    def test_no_reuse_of_flash_next_projection_or_existing_environs(self):
        env=P.serving_environment(P.STATE_HOME,'fixture')
        self.assertEqual(env['STRATA_EXTERNAL_LIFECYCLE'],'1')
        self.assertEqual(env['STRATA_START_RETRIES'],'0')
        self.assertEqual(env['STRATA_KEEP_LEFTOVERS'],'1')
        self.assertNotIn('STRATA_API_KEY',env)
        self.assertNotIn('STRATA_MODEL',env)
        self.assertEqual(set(P.CASES)&{'base','pair','four'},{'base','pair','four'})


if __name__=='__main__':unittest.main()
