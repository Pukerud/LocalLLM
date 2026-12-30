"""CPU-only normal-route regression. No real grants, device queries, miner or listener."""
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from hy41_strata_hive import m, fixed, b, refused, require, no, WORKER
import hive_service as service
import lan_http as http


def review_boundary():
    require(len(set(fixed.OTHER_RECORDS)) == 6 and fixed.STRATA_APPROVAL.parent == m.seal.HOME and
            fixed.TRIAL_RECORD == m.seal.AUTH, 'unexpected authority set')
    with patch.object(os, 'execve', side_effect=no), patch.object(fixed.socket, 'socket', side_effect=no):
        for path in (*fixed.OTHER_RECORDS, fixed.TRIAL_RECORD):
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
                         m.seal.PREVIOUS_AUTH, m.H.STOP, m.S.JOURNAL, m.STATE/'pause.json'):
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


def authority(root):
    proof = dict(boot='a'*64, release='b'*64, policies='c'*64, model={'trunk': 1}, mark=((1,), (2,)))
    data = service.contract(proof)
    require(data['phase'] == 'normal-hive' and data['endpoint'] == list(http.LAN) and
            data['chunk'] == 32 and data['context'] == [1048576]*2, 'wrong normal contract')
    def checked(p, uid, **kw):
        require(uid == 0 and p.parent == root, 'unexpected permission location')
        return p.lstat()
    approval = root / 'fixture.json'
    with patch.object(service, 'APPROVAL', approval), patch.object(m.files, 'checked_file', side_effect=checked):
        approval.write_text(json.dumps(data)); approval.chmod(0o644)
        service.permission(data)
        for key in data:
            with refused():
                service.permission(dict(data, **{key: None}))
        approval.chmod(0o666)
        with refused():
            service.permission(data)
        with patch.object(service, 'Path', return_value=root), patch.object(m.seal, 'root_dir'):
            service.claim(proof)
            try:
                service.claim(proof)
            except FileExistsError:
                pass
            else:
                raise RuntimeError('same RUN replayed')
            service.claim(dict(proof, mark=((1,), (3,))))
    worker = dict(WORKER, cmd=fixed.SERVICE)
    for fault in ('rental', 'replaced'):
        with ExitStack() as s:
            mock = lambda *a, **kw: s.enter_context(patch.object(*a, **kw))
            mock(m.L, 'wait_for_hive_bootstrap', return_value=None)
            mock(m.S, 'owned_wrappers', return_value={})
            mock(m.Q, 'selector_reservation', side_effect=nullcontext)
            mock(service, 'snapshot', side_effect=[proof, proof if fault == 'rental' else {}])
            mock(m, 'processes', return_value=None); mock(m, 'empty_port', return_value=None)
            mock(m, 'resources', return_value=None); mock(m, 'audit', return_value=None)
            mock(service, 'claim', return_value=(approval, m.seal.stamp(approval.lstat())))
            mock(service.audio, 'docker_clear', side_effect=m.E.SafetyError('rental'))
            mock(m.signal, 'signal', return_value=None)
            mock(m, 'spawn_owned', side_effect=no); mock(service, 'launch_gate', side_effect=no)
            with refused():
                service.coordinate(worker)
            m.audit.assert_called_once_with(service.PIN, normal=True)


if __name__ == '__main__':
    m.c.offline()
    review_boundary()
    require(fixed.TRIAL_ONLY is True, 'wrong review stage')
    with refused():
        b.normal_health()
    with refused():
        b.running(pregrant=True)
    with refused():
        service.coordinate(dict(WORKER, cmd=fixed.SERVICE))
    # Keep testing the original normal protections under an explicit CPU-only fixture.
    with patch.object(fixed, 'TRIAL_ONLY', False):
        route()
        normal_gates()
        with tempfile.TemporaryDirectory() as temp:
            authority(Path(temp))
    print('NO_LAN_BEFORE_REVIEW_OK: trial-only, normal guard regressions simulated')
