"""CPU-only contracts for the four-card, short Qwen4 dispatch comparison."""
from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from legacy_sources import legacy_imports

with legacy_imports('commission_qwen4_hive', 'qualify_qwen4_heretic'):
    from archive.tools.qwen4 import sweep_qwen4_quick as T
import qwen4_quick_client as B


class Quick(unittest.TestCase):
    def test_four_card_layouts_change_split_order_and_native_groups_only(self):
        pair,grouped,wide=(T.P.configuration(case,trial=True) for case in T.ROUNDS)
        self.assertEqual(pair['gpu'],[0,1,2,3])
        self.assertEqual(pair['layer_split'],'10,20,30')
        self.assertEqual(grouped['gpu'],[0,1,3,2])
        self.assertEqual(grouped['layer_split'],'8,20,32')
        self.assertEqual(grouped['parallel'],wide['parallel'],4)
        flag=wide['args'].index('--batch-groups')+1
        self.assertEqual((grouped['args'][flag],wide['args'][flag]),('2','1'))
        wide['args'][flag]='2'
        self.assertEqual(grouped,wide)
        for cfg in (pair,grouped):
            self.assertEqual((cfg['host'],cfg['port']),('127.0.0.1',18080))
            self.assertEqual(cfg['args'][cfg['args'].index('--max-context')+1],'1048576')
            self.assertEqual(cfg['env']['STRATA_P2P_HANDOFF'],'0')
            self.assertEqual(cfg['drafting'],'off')
        self.assertLessEqual(B.RETRIEVAL_TARGET,50_000)

    def test_only_observed_native_overlap_counts(self):
        states=[{'slot':i,'state':'decoding'} for i in range(4)]
        self.assertEqual(B.occupancy({'slots':states,'running':4},4),4)
        self.assertEqual(B.occupancy({'slots':states[:3],'running':4},4),3)
        self.assertEqual(B.occupancy({'slots':states,'running':True},4),0)
        self.assertEqual(B.occupancy({'slots':[states[0]]*4,'running':4},4),1)
        self.assertEqual(B.occupancy({'state':'idle','phase':None},1),0)
        self.assertEqual(B.occupancy({'state':'generating','phase':'answering'},1),1)

    def test_agent_makespan_choice_with_slot_tie_break(self):
        def result(wall,tail=3):
            return {'four':[{'wall_s':wall}]*2,'mixed':{'wall_s':wall,'last_ttft_s':tail}}
        self.assertEqual(T.choose({'quad-2-pipe':result(10),'quad-4-pipe':result(10.2),'quad-4-wide':result(12)}),'quad-4-pipe')
        self.assertEqual(T.choose({'quad-2-pipe':result(8),'quad-4-pipe':result(10),'quad-4-wide':result(11)}),'quad-2-pipe')
        self.assertEqual(T.choose({'quad-4-pipe':result(10,5),'quad-4-wide':result(10.1,3)}),'quad-4-wide')

    def test_refresh_never_adopts_other_contract_changes(self):
        new={'case':T.BASE,'configurations':{'native':True},'policy':{T.POLICY:'now','engine':'fixed'}}
        old={**new,'policy':{T.POLICY:'old','engine':'fixed'}}
        with patch.object(T.P,'contract',return_value=new):
            self.assertEqual(T.refreshed_baseline(old),new)
            for altered in ({**old,'configurations':{'native':False}}, {**old,'policy':{**old['policy'],'engine':'changed'}}):
                with self.assertRaises(T.E.SafetyError):T.refreshed_baseline(altered)

    def test_live_session_refuses_before_any_miner_stop(self):
        sweep=object.__new__(T.Sweep);sweep.active=(T.BASE,8080,{'original':True})
        sweep.inspect=Mock(return_value=({},sweep.active[2]))
        with patch.object(T.Q,'selector_reservation',return_value=nullcontext()),patch.object(T,'idle',return_value=False), \
                patch.object(T.S,'stop_owned_v31') as stop,patch.object(T.S,'run') as start, \
                self.assertRaisesRegex(T.E.SafetyError,'live session'):
            sweep.change('quad-2-pipe',18080)
        stop.assert_not_called();start.assert_not_called()


if __name__=='__main__':unittest.main()
