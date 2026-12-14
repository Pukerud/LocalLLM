"""Stale Qwen4 recovery is archival only and fails closed on any live ambiguity."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from localllm.core import engine_safety as E
from localllm.core import hosting_lifecycle as H
from localllm.qwen4 import qwen4_heretic_profile as P
from localllm.qwen4 import qwen4_heretic_strata_launcher as L


class StaleQwenRecovery(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.case=P.C74.OVERLAP
        self.port=8080
        self.version,self.source,self.engine=P.case_runtime(self.case)
        self.token='b'*48
        self.grant={'phase':'normal-hive','case':self.case,'policy':{'fixture':'exact'}}
        python=str(P.PYTHON.resolve())
        pid=900001
        parent_pid=900002
        self.identity={'pid':pid,'start_ticks':100,'exe':python,'ppid':parent_pid,'pgid':pid,'sid':pid,'uid':1000,
                       'cmd':[str(P.PYTHON),'-B','-m','serve.server','--engine','strata','--config',
                              str(self.root/'run-config.json'),'--host','0.0.0.0','--port','8080','--offline','--no-api-key']}
        self.parent={'pid':parent_pid,'start_ticks':101,'exe':python,'ppid':900003,'pgid':900003,'sid':900003,'uid':1000,
                     'cmd':['/usr/bin/python3','-B',str(P.REPO/'qwen4_heretic_strata_launcher.py'),'--start']}
        self.state={'identity':self.identity,'hive_launcher_identity':self.parent,'children':[],
                    'profile':P.PROFILE,'runtime_version':self.version,'source_commit':self.source,
                    'port':self.port,'recipe':self.case,'hive_commissioning':False,
                    'parallel':P.configuration(self.case)['parallel'],'batch_groups':P.case_recipe(self.case)[1],
                    'allowed_executables':[python,str(self.engine),str(P.VISION)],
                    'hive_launch_id_sha256':hashlib.sha256(('a'*48).encode()).hexdigest(),
                    'log':str(self.root/'frontend-123.log'),'config':str(self.root/'run-config.json')}
        self.path=self.root/'server.json'
        self.write_state()
        run=Mock();run.is_file.return_value=True;run.is_symlink.return_value=False
        stop=Mock();stop.exists.return_value=False;stop.is_symlink.return_value=False
        self.patches=[patch.object(P,'CUDA74_HOME',new=self.root),
                      patch.object(H,'RUN',run),patch.object(H,'STOP',stop),
                      patch.object(H,'read_lease',return_value=None),
                      patch.object(H,'active_api_connections',return_value=''),
                      patch.object(P,'authorize_activation',return_value=self.grant),
                      patch.object(L.L,'require_q4ks_candidate_authorization',return_value={'launch_id':self.token}),
                      patch.object(L,'_live_session_member',return_value=None),
                      patch.object(E,'proc',return_value=None),patch.object(E,'active_engine',return_value='none'),
                      patch.object(E,'launch_gate'),patch.object(E,'signal_identity')]
        for item in self.patches:item.start()
        self.addCleanup(self.stop_patches)

    def stop_patches(self):
        for item in reversed(self.patches):item.stop()

    def write_state(self):
        self.path.write_text(json.dumps(self.state))
        self.path.chmod(0o600)

    def recover(self):
        return L.quarantine_stale_hive_state(self.root,self.case,self.port,self.version,self.source,
                                               self.engine,self.grant,self.token)

    def test_exact_dead_frontend_is_archived_without_deleting_evidence_or_signalling(self):
        archived=self.recover()
        self.assertIsNotNone(archived)
        self.assertFalse(self.path.exists())
        self.assertEqual(json.loads(archived.read_text()),self.state)
        self.assertEqual(archived.stat().st_nlink,1)
        E.signal_identity.assert_not_called()

    def test_unmonitored_children_field_is_safe_only_when_frontend_session_is_empty(self):
        self.state.pop('children')
        self.write_state()
        archived=self.recover()
        self.assertFalse(self.path.exists())
        self.assertTrue(archived.exists())
        E.signal_identity.assert_not_called()

    def test_exact_live_process_is_never_archived(self):
        with patch.object(E,'proc',side_effect=lambda pid:self.identity if pid==self.identity['pid'] else None):
            with self.assertRaisesRegex(E.SafetyError,'still alive'):
                self.recover()
        self.assertTrue(self.path.exists())
        E.signal_identity.assert_not_called()

    def test_any_live_member_in_the_old_frontend_session_blocks_archive(self):
        with patch.object(L,'_live_session_member',return_value={'pid':123,'sid':self.identity['sid']}):
            with self.assertRaisesRegex(E.SafetyError,'remains in the recorded'):
                self.recover()
        self.assertTrue(self.path.exists())

    def test_reused_pid_in_another_session_is_not_signalled_and_is_safe_to_archive(self):
        replacement=dict(self.identity,start_ticks=999,sid=888,pgid=888,cmd=['unrelated'])
        with patch.object(E,'proc',side_effect=lambda pid:replacement if pid==self.identity['pid'] else None):
            archived=self.recover()
        self.assertFalse(self.path.exists())
        self.assertTrue(archived.exists())
        E.signal_identity.assert_not_called()

    def test_recipe_runtime_or_provenance_mismatch_is_not_archived(self):
        for field,value in (('recipe','other'),('runtime_version','0.1.73'),('hive_launch_id_sha256','bad')):
            with self.subTest(field=field):
                self.state[field]=value;self.write_state()
                with self.assertRaises(E.SafetyError):self.recover()
                self.assertTrue(self.path.exists())
                self.state[field]={'recipe':self.case,'runtime_version':self.version,
                                   'hive_launch_id_sha256':hashlib.sha256(('a'*48).encode()).hexdigest()}[field]
                self.write_state()

    def test_docker_gpu_port_client_or_host_lease_gate_refuses_without_mutation(self):
        with patch.object(E,'launch_gate',side_effect=E.SafetyError('workload')):
            with self.assertRaisesRegex(E.SafetyError,'workload'):self.recover()
        self.assertTrue(self.path.exists())
        with patch.object(H,'read_lease',return_value={'phase':'held'}):
            with self.assertRaisesRegex(E.SafetyError,'ownership, client, or authorization'):
                self.recover()
        self.assertTrue(self.path.exists())

    def test_changed_authorization_or_hive_stop_blocks_archive(self):
        with patch.object(P,'authorize_activation',return_value={'phase':'normal-hive','case':'changed'}):
            with self.assertRaisesRegex(E.SafetyError,'ownership, client, or authorization'):
                self.recover()
        self.assertTrue(self.path.exists())
        H.STOP.exists.return_value=True
        with self.assertRaisesRegex(E.SafetyError,'Hive stopped/changed'):
            self.recover()
        self.assertTrue(self.path.exists())

    def test_symlinked_state_is_refused(self):
        target=self.root/'target.json';target.write_text(json.dumps(self.state));target.chmod(0o600)
        self.path.unlink();self.path.symlink_to(target)
        with self.assertRaises(OSError):self.recover()
        self.assertTrue(self.path.is_symlink())


if __name__=='__main__':unittest.main()
