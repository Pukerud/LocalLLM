"""Offline tests only: no live files, grant writes, executable runs or network."""
from contextlib import ExitStack
import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from localllm.core import engine_safety as E, hosting_lifecycle as H
from localllm.hive import switch_status
from localllm.qwen4 import qwen4_heretic_profile as P, cuda74_pair_limits as limits
from localllm.strata import strata_launcher

M = P.Pair


class Contracts(unittest.TestCase):
    def test_only_the_executable_changes(self):
        self.assertEqual(len(set(P.ALL_STATES)),len(P.ALL_STATES))
        for case in M.CASES:
            original = P.configuration(P.C74.OVERLAP,trial=True)
            original['exe'] = str(M.engine(case))
            self.assertEqual(P.configuration(case,trial=True),original)
            self.assertEqual(P.case_recipe(case),P.case_recipe(P.C74.OVERLAP))
            self.assertEqual(P.case_runtime(case),(P.C74.VERSION,P.C74.SOURCE,M.engine(case)))
            self.assertNotIn(case,P.CASES)
            self.assertEqual(P.case_state(case,True),P.PAIR_STATES[case])
            for fun in (lambda:P.configuration(case),lambda:P.contract(case),lambda:P.contract(case,trial=True),
                        lambda:P.case_state(case,False),lambda:P.configuration(case,trial=1)):
                with self.assertRaises(E.SafetyError):
                    fun()

    def test_no_generic_executable_allowance(self):
        for case in M.CASES:
            names = [str(P.PYTHON.resolve()),str(M.engine(case)),str(P.VISION)]
            st = dict(profile=P.PROFILE, runtime_version=M.VERSION, recipe=case, hive_commissioning=True,
                      port=18080, source_commit=M.SOURCE, allowed_executables=names)
            self.assertTrue(strata_launcher.qwen4_release_family(st))
            for key,value in [('port',8080),('hive_commissioning',1),('recipe',P.C74.OVERLAP),
                              ('runtime_version','0.1.99'),('source_commit',''),('recipe','unknown')]:
                self.assertFalse(strata_launcher.qwen4_release_family({**st,key:value}))
            other, = set(M.CASES)-{case}
            self.assertFalse(strata_launcher.qwen4_release_family(dict(st,recipe=other)))
            for index in range(3):
                changed = names.copy()
                changed[index] = str(P.C74.ENGINE)
                self.assertFalse(strata_launcher.qwen4_release_family(dict(st,allowed_executables=changed)))

    def test_margins(self):
        fs = SimpleNamespace(f_bavail=128, f_frsize=1<<30)
        def check(ram=12288,free=768,temp=79,startup=False,count=4):
            return limits.check(ram,[(free,temp)]*count,pre_spawn=startup,report=log.append)
        log = []
        with patch.object(limits.os,'statvfs',return_value=fs):
            self.assertEqual(check()['warnings'],['ram','vram','temperature'])
            self.assertFalse(check(112*1024,23700,78,True)['stop'])
            for inputs in [(12287,), (12288,767), (12288,768,80), (12288,768,0), (12288, True),
                           (12288,768,70,False,3), (112*1024,23700,79,True), (112*1024,23699,78,True),
                           (112*1024-1,23700,78,True)]:
                with self.assertRaises(E.SafetyError):check(*inputs)
                self.assertTrue(json.loads(log[-1].split(' ',1)[1])['stop'])
            fs.f_bavail -= 1
            with self.assertRaises(E.SafetyError):check()

    def test_loader_path_and_setting_pins(self):
        case = M.EXPERIMENT
        cfg = P.configuration(case,trial=True)
        proc = dict(pid=123,uid=1000,exe=cfg['exe'])
        env = dict(P.serving_environment(P.case_state(case,True)),**cfg['env'])
        env.update(STRATA_OFFLINE='1',CUDA_VISIBLE_DEVICES='0,1,3,2',STRATA_BATCH_TELEMETRY='1')
        env['LD_LIBRARY_PATH'] += ':'+env['LD_LIBRARY_PATH']
        wire = [f'{k}={v}'.encode() for k,v in env.items()]
        with patch.object(E,'proc',return_value=proc),patch.object(Path,'samefile',return_value=True), \
                patch.object(M.stock,'digest',return_value=M.ENGINES[case][1]) as digest:
            M.verify_process(case,proc,wire,cfg)
            for inc in (b'STRATA_LOOKUP_MAX_T=2',b'STRATA_VERIFY_QDEDUP=1',b'LD_PRELOAD=x',
                        b'CUDA_VISIBLE_DEVICES=0,1,3,2',b'CUBLAS_WORKSPACE_CONFIG=:16:8'):
                with self.assertRaises(E.SafetyError):M.verify_process(case,proc,wire+[inc],cfg)
            digest.return_value = M.ENGINES[M.REFERENCE][1]
            with self.assertRaises(E.SafetyError):M.verify_process(case,proc,wire,cfg)


class Authorization(unittest.TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        self.dir = Path(ctx.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.approval = self.dir/'stock.json'
        self.permit = self.dir/'pair.json'
        self.manifest = self.dir/'fixture'
        self.manifest.write_bytes(b'fictional data')
        for obj,name,value in [(P,'MANIFEST',self.manifest),(P,'APPROVAL',self.approval),
                               (P,'TRIAL_APPROVAL',self.dir/'trial'),(M,'PENDING',self.dir/'pending'),
                               (M,'PERMISSION',self.permit),(M,'OTHER',self.dir/'other')]:
            ctx.enter_context(patch.object(obj,name,value))
        ctx.enter_context(patch.object(P,'boot',return_value='a'*64))
        ctx.enter_context(patch.object(M.time,'monotonic',return_value=100))
        ctx.enter_context(patch.object(P,'checked_json',side_effect=lambda p,u:json.loads(p.read_bytes())))
        self.normal = P.contract(P.C74.OVERLAP)
        self.normal['policy'].update(M.STOCK_POLICY)
        self.approval.write_bytes(M.canonical(self.normal))
        self.grant = P.commissioning_contract(M.REFERENCE,1900,boot_id=P.boot())
        self.permit.write_bytes(M.canonical(self.grant))

    def test_exact_contract(self):
        self.assertEqual(M.verify(self.grant),self.grant)
        self.assertEqual(self.grant['reference_sha256'],hashlib.sha256(self.approval.read_bytes()).hexdigest())
        for key,value in [('boot','b'*64), ('deadline_monotonic',1901),('deadline_monotonic',100),
                          ('deadline_monotonic',True),('phase','normal-hive'),('engine_sha256','f'*64),
                          ('lease_id','extra'),('case',M.EXPERIMENT),('case',P.C74.OVERLAP),('policy',{})]:
            bad = {**self.grant,key:value}
            self.permit.write_bytes(M.canonical(bad))
            with self.subTest(key=key),self.assertRaises(E.SafetyError):M.verify(bad)
        self.permit.write_bytes(M.canonical(self.grant)+b' ')
        with self.assertRaises(E.SafetyError):M.verify(self.grant)
        self.permit.write_bytes(M.canonical(self.grant))
        for path in (M.PENDING,M.OTHER,P.TRIAL_APPROVAL):
            path.symlink_to(self.dir/'missing')
            with self.assertRaises(E.SafetyError):M.verify(self.grant)
            path.unlink()

    def test_no_change_to_normal_permission(self):
        for key,value in [('scope','trial'), ('policy',{}), ('phase','hive-commissioning'),('owner_uid',0)]:
            self.approval.write_bytes(M.canonical(dict(self.normal,**{key:value})))
            with self.assertRaises(E.SafetyError):P.commissioning_contract(M.EXPERIMENT,1900,boot_id=P.boot())

    def test_spent_identity(self):
        x = P.commissioning_contract(M.EXPERIMENT,1900,boot_id=P.boot())
        self.assertNotEqual(M.claim_path(self.grant),M.claim_path(x))
        self.assertEqual(M.claim_path(x),M.claim_path(dict(x,deadline_monotonic=1500)))
        # Scope confined to this synthetic fixture; no /run marker, process, OSN or GPU access.
        claim,run = self.dir/'claim',self.dir/'run'
        run.write_bytes(b'fixture')
        original = Path.lstat
        def st(path):
            info = original(path)
            if path not in (claim,self.permit,run):return info
            return SimpleNamespace(st_uid=0,st_mode=stat.S_IFREG|0o644,st_nlink=info.st_nlink,
                                   st_dev=info.st_dev,st_ino=info.st_ino,st_ctime_ns=info.st_ctime_ns,st_size=info.st_size)
        def mark():return (1,2,3),switch_status.stamp(run.lstat())
        with patch.object(M,'claim_path',return_value=claim),patch.object(H,'RUN',run), \
                patch.object(switch_status,'checkpoint',side_effect=lambda profile:mark()), \
                patch.object(Path,'lstat',st),patch.object(os,'geteuid',return_value=0):
            M.attempt(self.grant,'c'*64,create=True)
            M.attempt(self.grant,'c'*64)
            before = claim.read_bytes()
            with self.assertRaises(FileExistsError):M.attempt(self.grant,'c'*64,create=True)
            with self.assertRaises(E.SafetyError):M.attempt(self.grant,'d'*64)
            run.write_bytes(b'replaced')
            with self.assertRaises(E.SafetyError):M.attempt(self.grant,'c'*64)
            self.assertEqual(claim.read_bytes(),before)


@unittest.skipUnless(os.getuid() == 1000, 'private fixture')
class Payload(unittest.TestCase):
    def test_closed_inventory(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(M,'ROOT',Path(tmp)):
            if any(p.lstat().st_mode & 0o022 for p in M.ROOT.parents):
                with self.assertRaisesRegex(E.SafetyError, 'unsafe package parent'):
                    M.checked_payload(full=True)
            original = Path.lstat
            def parent_stat(path):
                if path in M.ROOT.parents:
                    return SimpleNamespace(st_uid=0, st_mode=stat.S_IFDIR | 0o755)
                return original(path)
            fixture = patch.object(Path,'lstat',parent_stat)
            fixture.start()
            self.addCleanup(fixture.stop)
            # A changed/symlinked payload must be refused before any native invocation.
            with patch.object(M.subprocess,'run',side_effect=AssertionError('never run fixture bytes')):
                with self.assertRaises(E.SafetyError):M.checked_payload(full=True)
                for name in M.ARMS.values():(M.ROOT/name).mkdir()
                for name in M.NOTICES:(M.ROOT/name).touch()
                (M.ROOT/'pair.json').write_bytes(b' '*1175)
                with self.assertRaises(E.SafetyError):M.checked_payload(full=True)
                with patch.object(os,'environ',{'CUDA_VISIBLE_DEVICES':'0'}):
                    with self.assertRaises(E.SafetyError):M.cpu_probe(M.EXPERIMENT)
