"""CPU-only tests for post-reboot Qwen4 publication gates."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from legacy_sources import legacy_imports

with legacy_imports('commission_qwen4_hive', 'qualify_qwen4_heretic'):
    from archive.tools.qwen4 import verify_qwen4_normal_hive as V


RUN='hive-loopback-111111111111'
CONTRACT={'case':V.CASE,'phase':'normal-hive'}


class Qualification(unittest.TestCase):
    def evidence(self):
        return [
            {'run':RUN,'boot':'current','case':V.CASE,'normal_contract_sha256':V.contract_digest(CONTRACT)},
            {'case':V.CASE,'loopback_only':True,'error':None,'selection_restored':True,
             'completed_modes':[m for m,_ in V.C.RECOVERY_MODES[V.CASE]]},
            {'completed':True,'1021000':{'p':1020982,'finish':'stop','timings':{'cache_n':0},
                'followup':{'finish':'stop','timings':{'cache_n':1021012}}}},
            {'completed':True,'duration_s':1800.3,'cycles':[{'content':'63','finish':'stop'}]*88},
        ]

    def verify(self, evidence):
        with patch.object(V.P,'boot',return_value='current'), patch.object(V.P,'contract',return_value=CONTRACT), \
                patch.object(V.P,'checked_json',side_effect=evidence):
            return V.qualification(RUN)

    def test_retained_data_can_pass_only_the_exact_recipe_gate(self):
        self.assertEqual(self.verify(self.evidence()),CONTRACT)
        for i,key,value in ((0,'boot','old'),(0,'normal_contract_sha256','different'),(1,'selection_restored',False),
                            (1,'error','aborted'),(2,'completed',False),(3,'duration_s',1799.9),
                            (3,'cycles',[{'content':'63','finish':'stop'}]*59)):
            fixture=self.evidence();fixture[i][key]=value
            with self.subTest(key=key,value=type(value)),self.assertRaises(V.E.SafetyError):self.verify(fixture)

    def test_path_does_not_authorize_replay_of_other_files(self):
        with patch.object(V.P,'checked_json') as read,self.assertRaises(V.E.SafetyError):
            V.qualification('../historical-private-grant')
        read.assert_not_called()

    def test_failed_qualification_precedes_start_or_selection(self):
        with patch.object(V.Q,'require_miner_environment'),patch.object(V.C,'gate'), \
                patch.object(V,'qualification',side_effect=V.E.SafetyError('not qualified')), \
                patch.object(V.Q,'start_grant') as grant,patch.object(V.S,'switch_profile') as switch:
            with self.assertRaisesRegex(V.E.SafetyError,'not qualified'):V.run(RUN)
            grant.assert_not_called();switch.assert_not_called()


if __name__=='__main__':unittest.main()
