"""CPU-only normal-route regression. No real grants, device queries, miner or listener."""
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

from hy41_strata_hive import m, fixed, b, refused, require, no, WORKER, SCREEN, RUN, identity
import hive_service as service
import lan_http as http


def review_boundary():
    other = {fixed.BASE, fixed.ASYNC, fixed.BASE.with_name(fixed.BASE.name + '-d412d005'),
             fixed.BASE.with_name(fixed.BASE.name + '-da6b2001')}
    require(len(set(fixed.OTHER_RECORDS)) == 8 and fixed.STRATA_APPROVAL.parent == m.seal.HOME and
            fixed.TRIAL_RECORD == m.seal.AUTH and {root for root, _ in m.seal.RETAINED} == other and
            set(fixed.OTHER_RECORDS) == {root / name for root in other for name in
                                         ('normal-hive.json', 'hive-commissioning.json')}, 'unexpected authority set')
    with patch.object(os, 'execve', side_effect=no), patch.object(fixed.socket, 'socket', side_effect=no):
        for path in (*fixed.OTHER_RECORDS, fixed.TRIAL_RECORD, m.llama.APPROVAL,
                     m.llama.TRIAL_APPROVAL, m.llama.STATE / 'server.json'):
            with patch.object(fixed, 'present', side_effect=lambda p: p == path), refused():
                fixed.dispatch()
        with patch.object(fixed, 'TRIAL_ONLY', True), patch.object(fixed, 'present', side_effect=lambda p: p == service.APPROVAL), \
                patch.object(os, 'getuid', return_value=0), patch.object(os, 'geteuid', return_value=0):
            with refused():
                fixed.dispatch()
            with refused():
                service.coordinate(dict(WORKER, cmd=fixed.SERVICE))
            with patch.object(m.L, 'present', side_effect=lambda p: p == service.APPROVAL), \
                    patch.object(m.H, 'ROOT', m.STATE), refused():
                b.exclusive(normal=True)
    with refused():
        m.Prepared(service.PIN, '0' * 64)
    print('HOST_REVIEW_BOUNDARY_OK: no inherited records, no standalone or LAN on trial controller')


def route():
    class Done(Exception):
        pass
    with patch.object(fixed, 'present', side_effect=lambda p: p == service.APPROVAL), \
            patch.object(os, 'getuid', return_value=0), patch.object(os, 'geteuid', return_value=0), \
            patch.object(os, 'execve', side_effect=Done) as run, patch.object(fixed.socket, 'socket', side_effect=no):
        try:
            fixed.dispatch()
        except Done:
            exe, argv, env = run.call_args.args
            require(exe == fixed.PYTHON and argv == fixed.SERVICE and env['CUDA_VISIBLE_DEVICES'] == '' and
                    env['NVIDIA_VISIBLE_DEVICES'] == 'void', 'wrong normal path')
        else:
            raise RuntimeError('fell through to llama.cpp')
    with patch.object(m.H, 'ROOT', m.STATE), patch.object(m.L, 'present', side_effect=lambda p: p == service.APPROVAL):
        b.exclusive(normal=True)
        with refused():
            b.exclusive()
        for conflict in (m.llama.APPROVAL, m.llama.TRIAL_APPROVAL, m.llama.STATE/'server.json', m.seal.AUTH,
                         *fixed.OTHER_RECORDS, m.H.STOP, m.S.JOURNAL, m.STATE/'pause.json'):
            with patch.object(m.L, 'present', side_effect=lambda p: p in (service.APPROVAL, conflict)), refused():
                b.exclusive(normal=True)
    require(http.LAN == service.LAN and http.LanServer.verify_request(None, None, ('192.168.1.5', 123)) and
            not http.LanServer.verify_request(None, None, ('10.0.0.1', 123)), 'wrong subnet')
    for src in ('file:///etc/hosts', 'https://invalid.invalid/image', 'data:text/plain;base64,YQ=='):
        try:
            http.inline_image(src)
        except ValueError:
            continue
        raise RuntimeError('non-inline or wrong image format')
    require(http.inline_image('data:image/png;base64,YQ==') == b'a', 'bad image decoding')


def normal_gates():
    with patch.object(m.Q.A, 'hardware') as hardware, patch.object(service.audio, 'docker_clear') as check, \
            patch.object(m.E, 'docker_empty', side_effect=m.E.SafetyError('strict')):
        b.normal_health()
        hardware.assert_called_once_with()
        check.assert_called_once_with()
        with refused():
            b.running()  # commissioning is still Docker-empty
        with patch.object(m.Q, 'STOP_REQUESTED', True), refused():
            b.normal_health()
        with patch.object(m.H, 'gpu_jobs', return_value=[object()]), patch.object(service.socket, 'socket', side_effect=no), refused():
            service.launch_gate(8080)
        with patch.object(m.H, 'gpu_jobs', return_value=[]), patch.object(service.socket, 'socket') as sock:
            check.side_effect = [None, m.E.SafetyError('new rental')]
            with refused():
                service.launch_gate(8080)
            sock.return_value.__enter__.return_value.bind.assert_called_once_with(('0.0.0.0', 8080))
    with patch.object(m.sp, 'run') as run, patch.object(m, 'parent_link'):
        for normal in (False, True):
            m.audit(service.PIN, normal=normal)
            argv, options = run.call_args.args[0], run.call_args.kwargs
            require(argv[-1] == ('normal' if normal else 'trial') and options['user'] == 1000 and
                    options['env']['CUDA_VISIBLE_DEVICES'] == '' and options['env']['NVIDIA_VISIBLE_DEVICES'] == 'void',
                    'wrong audit policy or identity')
    print('NORMAL_GUARDS_OK: separate trial, hardware, GPU job, rental during bind, hidden owner audit')


def continuity():
    """Use the actual pregrant phase, normal snapshot and permission comparisons."""
    sleeper = identity(80, 12, '/usr/bin/sleep', ['sleep', '3'])
    st = SimpleNamespace(st_dev=1, st_ino=3, st_ctime_ns=5, st_uid=0, st_mode=0o600)
    with ExitStack() as s:
        mock = lambda *a, **kw: s.enter_context(patch.object(*a, **kw))
        for obj, name in ((b, 'normal_health'), (m.package, 'trusted_layout'), (m, 'empty_port'),
                          (m, 'processes'), (m, 'resources'), (service.audio, 'docker_clear'), (m.seal, 'root_dir')):
            mock(obj, name, return_value=None)
        mock(m.H, 'ROOT', m.STATE)
        mock(m.H, 'RUN', SimpleNamespace(lstat=lambda: st))
        mock(m.W, 'checkpoint', return_value=((1, 2, 3), m.W.stamp(st)))
        mock(m.S, 'package_current', return_value=True)
        mock(m.S, 'owned_wrappers', return_value={})
        mock(m.S, 'CUR_MINER', SimpleNamespace(is_file=lambda: True, is_symlink=lambda: False, read_text=lambda: 'custom'))
        mock(b, 'TOOLS', {})
        mock(m.files, 'checked_file', return_value=st)
        mock(Path, 'stat', return_value=st)
        mock(Path, 'read_bytes', return_value=b'')
        mock(b, 'runner', return_value=(SCREEN, RUN))
        mock(b, 'children', return_value=[80])
        mock(m.E, 'proc', side_effect={11: SCREEN, 12: RUN, 80: sleeper}.get)
        mock(time, 'clock_gettime', return_value=sleeper['start_ticks'] / os.sysconf('SC_CLK_TCK') + .1)
        mock(m, 'coordination', return_value=[])
        mock(b.installed, 'stable', return_value={})
        mock(m.seal, 'model_stamp', return_value={})
        mock(m.seal, 'release_stamp', return_value={})
        mock(m, 'policy_hashes', return_value={})
        mock(b, 'chain', return_value=())
        retained = mock(m.seal, 'retained_stamp', return_value='d'*64)
        with patch.object(m.L, 'present', return_value=False):
            proof = b.snapshot(pregrant=True)
            service.check_unclaimed(proof)
            retained.return_value = '1'*64
            with refused():
                service.check_unclaimed(proof)
        retained.return_value = 'd'*64
        with patch.object(m.L, 'present', side_effect=lambda p: p == service.APPROVAL), \
                patch.object(m.files, 'checked_json', return_value=service.contract(proof)), \
                patch.object(m.seal, 'stamp', return_value=(1,)):
            record = SimpleNamespace(st_mode=0o644, st_size=1200)
            m.files.checked_file.side_effect = lambda p, uid: record if p == service.APPROVAL else st
            require(service.snapshot(WORKER)['retained'] == proof['retained'], 'normal proof differs')
            retained.return_value = '2'*64
            with refused():
                service.snapshot(WORKER)
    print('RETAINED_LIFETIME_OK: pregrant and normal snapshots both refused drift')


def authority(root):
    proof = dict(boot='a'*64, release='b'*64, policies='c'*64, model={'trunk': 1}, mark=((1,), (2,)))
    with refused():
        service.contract(proof)
    for bad in ('0'*63, 'G'*64, True, None, '0'*65):
        with refused():
            service.contract(dict(proof, retained=bad))
    proof['retained'] = 'd'*64
    for _, pin in m.seal.RETAINED:
        with patch.object(service, 'PIN', pin), refused():
            service.contract(proof)
    data = service.contract(proof)
    require(data['schema'] == 2 and data['inventory_sha256'] == m.seal.host_review.PIN and
            data['retained_sha256'] == proof['retained'] and data['phase'] == 'normal-hive' and
            data['endpoint'] == list(http.LAN) and
            data['chunk'] == 32 and data['context'] == [1048576]*2, 'wrong normal contract')
    def checked(p, uid, **kw):
        require(uid == 0 and p.parent == root, 'unexpected permission location')
        return p.lstat()
    approval = root / 'fixture.json'
    with patch.object(service, 'APPROVAL', approval), patch.object(m.files, 'checked_file', side_effect=checked):
        retired = dict(data, schema=1)
        del retired['retained_sha256']
        approval.write_text(json.dumps(retired)); approval.chmod(0o644)
        with refused():
            service.permission(data)
        approval.write_text(json.dumps(data))
        service.permission(data)
        with refused():
            service.permission(service.contract(dict(proof, retained='0'*64)))
        for key in data:
            with refused():
                service.permission(dict(data, **{key: None}))
        approval.chmod(0o666)
        with refused():
            service.permission(data)
        with patch.object(service, 'Path', return_value=root), patch.object(m.seal, 'root_dir'):
            path, first = service.claim(proof)
            require(path.name == 'localllm-gsq-attempt-' + m.inventory([proof['boot'], proof['mark'][1]]),
                    'RUN identity changed')
            for changed in (proof, dict(proof, policies='1'*64, release='2'*64, retained='3'*64)):
                try:
                    service.claim(changed)
                except FileExistsError:
                    require(m.seal.stamp(path.lstat()) == first, 'attempt record changed')
                else:
                    raise RuntimeError('same RUN replayed')
            service.claim(dict(proof, mark=((1,), (3,))))
    worker = dict(WORKER, cmd=fixed.SERVICE)
    with ExitStack() as s:
        mock = lambda *a, **kw: s.enter_context(patch.object(*a, **kw))
        mock(service, 'attempt_path', return_value=root / 'missing')
        mock(b, 'empty')
        phase = mock(b, 'phase')
        mock(Path, 'read_bytes', return_value=b'')
        service.check_unclaimed(proof)
        phase.assert_called_once_with(proof, pregrant=True)
        for checks in ([True], [False, True]):
            with patch.object(m.L, 'present', side_effect=checks), refused():
                service.check_unclaimed(proof)
        with patch.object(Path, 'read_bytes', return_value=fixed.ADDRESS), refused():
            service.check_unclaimed(proof)
    for fault in ('rental', 'replaced', 'retained'):
        with ExitStack() as s:
            mock = lambda *a, **kw: s.enter_context(patch.object(*a, **kw))
            mock(m.L, 'wait_for_hive_bootstrap', return_value=None)
            mock(m.S, 'owned_wrappers', return_value={})
            mock(m.Q, 'selector_reservation', side_effect=nullcontext)
            changed = {'rental': proof, 'replaced': {}, 'retained': dict(proof, retained='0'*64)}[fault]
            mock(service, 'snapshot', side_effect=[proof, changed])
            mock(m, 'processes', return_value=None); mock(m, 'empty_port', return_value=None)
            mock(m, 'resources', return_value=None); mock(m, 'audit', return_value=None)
            mock(service, 'claim', return_value=(approval, m.seal.stamp(approval.lstat())))
            mock(service.audio, 'docker_clear', side_effect=m.E.SafetyError('rental') if fault == 'rental' else no)
            mock(m.signal, 'signal', return_value=None)
            mock(m, 'spawn_owned', side_effect=no); mock(service, 'launch_gate', side_effect=no)
            with refused():
                service.coordinate(worker)
            m.audit.assert_called_once_with(service.PIN, normal=True)


if __name__ == '__main__':
    m.c.offline()
    review_boundary()
    require(fixed.TRIAL_ONLY is False, 'wrong review stage')
    route()
    normal_gates()
    continuity()
    with tempfile.TemporaryDirectory() as temp:
        authority(Path(temp))
    print('NORMAL_HIVE_OK: exclusive routing, sealed permission, admission, restart boundary and replay refusal')
