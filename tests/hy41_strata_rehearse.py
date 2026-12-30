"""GPU-hidden CPython 3.10 rehearsal. Synthetic model, stock state and devices.

No root, TCP sockets, real CUDA engine, miner command, real grants or OS changes.
The frontend uses the actual packaged Python files and its actual control loop.
"""
from contextlib import ExitStack
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

from hy41_strata_dual import KIT, require, compile_mock
sys.path.insert(0, str(KIT))
import bundle
import commission as m
import dependencies as deps
import handoff as h
import host_review
import joint_review
import seal
import publish


def rejected(operation):
    try:
        operation()
    except (RuntimeError, OSError):
        return
    raise RuntimeError('negative fixture accepted')


def publication_gate(temp):
    # Exercise real RENAME_NOREPLACE, including an existing *empty* destination.
    old, source, target = (temp / n for n in ('previous', 'staging', 'new'))
    old.mkdir()
    before = old.lstat()
    source.mkdir()
    rejected(lambda: publish.no_replace(source, old))
    require(old.lstat() == before and source.is_dir(), 'publication replaced a previous release')
    publish.no_replace(source, target)
    require(target.is_dir() and not source.exists(), 'missing isolated publication')
    require(len({seal.PREVIOUS, seal.ASYNC, seal.TUNED, seal.HOME}) == 4 and
            seal.TUNED.name == seal.PREVIOUS.name + '-' + host_review.PIN[:8] and
            seal.HOME.name == seal.PREVIOUS.name + '-' + publish.PIN[:8] and
            seal.ASYNC.name == seal.PREVIOUS.name + '-' + host_review.CONTROL[:8],
            'wrong isolated destination')
    with ExitStack() as stack:
        mock = lambda *a, **kw: stack.enter_context(patch.object(*a, **kw))
        mock(publish.b, 'empty', return_value=None)
        proof = {'policies': 'test'}
        prev = dict.fromkeys(range(695))
        mock(publish.b, 'running', return_value=proof)
        mock(seal, 'previous_stamp', return_value=prev)
        prior = dict.fromkeys(range(695), 2)
        mock(seal, 'async_stamp', return_value=prior)
        tuned = dict.fromkeys(range(695), 3)
        mock(seal, 'tuned_stamp', return_value=tuned)
        mock(m.S, 'flight_sheet_current', return_value=True)
        mock(m.L, 'present', return_value=False)
        mock(Path, 'read_bytes', return_value=b'')
        disk = SimpleNamespace(f_bavail=129, f_frsize=1 << 30)
        mock(os, 'statvfs', return_value=disk)
        check = lambda: publish.stock_for_publication('test')
        require(check() == (proof, (prev, prior, tuned)), 'unexpected stock publication state')
        for obj, name, value in ((m.L, 'present', True), (m.S, 'flight_sheet_current', False),
                                 (seal, 'previous_stamp', {}), (seal, 'async_stamp', {}), (seal, 'tuned_stamp', {}),
                                 (publish.b, 'running', {'policies': 'stale'}),
                                 (Path, 'read_bytes', publish.b.entry.ADDRESS),
                                 (os, 'statvfs', SimpleNamespace(f_bavail=128, f_frsize=1 << 30))):
            with patch.object(obj, name, return_value=value):
                rejected(check)
        with patch.object(publish.b, 'empty', side_effect=[None, h.E.SafetyError('rental')]):
            rejected(check)
    print('MOCK_ADD_ONLY_OK: no replace, predecessor, authority, admission, disk and source guards')


def check_assets(a, temp):
    joint_review.inventory(a.digest, a.package, offline_copy=True)
    seal.check_payload(a.digest, a.package, a.deps, a.cuda)
    require(a.digest == publish.PIN and m.c.sha(a.archive) == publish.CARRIER and
            a.archive.stat().st_size == publish.BYTES, 'not the pinned transport')
    publication_gate(temp)
    copied = temp / 'admin-copy'
    copied.mkdir()
    publish.tree(a.archive, copied)
    require(all(p.stat().st_mode & 0o777 == 0o444 for p in copied.rglob('*') if p.is_file()),
            'unexpected executable or writable publication')
    seal.check_payload(a.digest, copied / 'runtime', copied / 'deps310', a.cuda)
    print('MOCK_PUBLICATION_OK: copy and byte verification only; no root or installation')
    copy = temp / 'review'
    shutil.copytree(a.package, copy)
    check = lambda: joint_review.inventory(a.digest, copy, offline_copy=True)
    for prior in ('0' * 64, host_review.CONTROL, host_review.PIN):
        rejected(lambda: joint_review.inventory(prior, copy))
    rejected(lambda: host_review.inventory(a.digest, copy))
    for pins in (joint_review.INPUTS, joint_review.TOOLS):
        for name in pins:
            with patch.dict(pins, {name: '0' * 64}):
                rejected(check)
    for name in ('TREE', 'NATIVE', 'ROUTER', 'TUNED_NATIVE', 'SIZE'):
        with patch.object(joint_review, name, '1' * 64):
            rejected(check)
    rejected(lambda: bundle.verify(copy, a.digest))  # ordinary builder cannot certify the combined binary
    for name in host_review.INPUTS:
        with patch.dict(host_review.INPUTS, {name: '0' * 64}):
            rejected(check)
    for name in ('CONTROL_BUILDER', 'HOST_BUILDER', 'NATIVE'):
        with patch.object(host_review, name, '1' * 64):
            rejected(check)
    (copy / 'strata-hy4').chmod(0o500)
    rejected(check)
    (copy / 'strata-hy4').chmod(0o400)
    link = copy / 'extra'
    link.touch()
    rejected(check)
    link.unlink()
    link.symlink_to('tokenizer')
    rejected(check)
    link.unlink()
    (copy / 'tokenizer/chat_template.jinja').write_bytes(b'changed')
    rejected(check)
    wheel = next(iter(deps.WHEELS))
    (temp / wheel).write_bytes(b'not the reviewed wheel')
    rejected(lambda: deps.stage(temp, temp / 'discarded'))
    require(not (temp / 'discarded').exists(), 'failed wheel published')
    d = temp / 'deps310'
    shutil.copytree(a.deps, d)
    (d / 'unknown.pth').write_text('not allowed')
    rejected(lambda: seal.check_payload(a.digest, a.package, d, a.cuda))
    print('PRIVATE_SEAL_OK: inactive package, CUDA bytes, Python tree, wheel and mutation refusals')


# The server never calls bind. Run its actual handler over a local connected pair,
# publishing only public readiness responses to the mock supervisor.
CHILD = '''import http.client,json,os,socket,sys,threading
from pathlib import Path
assert os.getuid() == 1000 and os.getenv('CUDA_VISIBLE_DEVICES') == ''
kit, deps, tag, start, control, expiry = sys.argv[1:]
assert tag == 'serve.server'
normal = expiry == 'lan-fixture'
sys.path.insert(0,kit)
import trial_frontend as f
class Local:
    def __init__(self, endpoint, handler):
        self.server_address, self.handler = endpoint, handler
        self.done = threading.Event()
    def __enter__(self): return self
    def __exit__(self, *args): self.shutdown()
    def serve_forever(self, poll_interval): self.done.wait(30)
    def shutdown(self): self.done.set()
    @property
    def svc(self): return self._svc
    @svc.setter
    def svc(self,s):
        self._svc = s
        probes = [('health', {}, 200), ('v1/status', {}, 200), ('slots', {}, 200)]
        if normal:
            probes += [('health', {'Host':'bad.invalid'}, 403), ('health', {'Origin':'https://foreign.invalid'}, 403),
                       ('health', {'Origin':'http://192.168.1.69:8080'}, 200)]
        for name, headers, expected in probes:
            left,right = socket.socketpair()
            with left, right:
                left.settimeout(5);right.settimeout(5)
                con=http.client.HTTPConnection(*self.server_address);con.sock=left
                con.request('GET','/'+name,headers={'Connection':'close', **headers})
                self.handler(right,('127.0.0.1',12345),self)
                r=con.getresponse();assert r.status==expected
                raw=r.read();con.close();assert json.loads(raw)
                if expected == 200: Path(name.split('/')[-1]).write_bytes(raw)
def deny(*a,**kw): raise AssertionError('no TCP')
socket.socket.bind=socket.socket.connect=deny
try:
    f.run(Path.cwd(),Path(deps),socket.socket(fileno=int(start)),socket.socket(fileno=int(control)),32,
          None if normal else int(expiry),make_server=Local,normal=normal)
except RuntimeError as exc:
    if normal and f.h.fixed.TRIAL_ONLY and str(exc)=='review build cannot bind LAN': sys.exit(73)
    raise
'''


def mock_pair(a, folder, exe, *, deny=False, normal=False):
    a1, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    control, remote = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    expiry = int(time.monotonic()) + 100
    args = [sys.executable, '-ISB', '-c', CHILD, str(KIT), str(a.deps), 'serve.server',
            str(b.fileno()), str(remote.fileno()), 'lan-fixture' if normal else str(expiry)]
    token = os.urandom(24).hex()
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(folder), 'CUDA_VISIBLE_DEVICES': '', 'NVIDIA_VISIBLE_DEVICES': 'void',
           h.TOKEN_KEY: token, **m.c.recipe()['environment_overrides']}
    owner = sp.Popen(args, env=env, cwd=folder, start_new_session=True, stdin=sp.DEVNULL, stdout=sp.DEVNULL,
                     pass_fds=(b.fileno(), remote.fileno()), stderr=sp.DEVNULL if deny else None)
    b.close()
    remote.close()
    pair = None
    try:
        if normal and h.fixed.TRIAL_ONLY:
            require(owner.wait(timeout=8) == 73 and a1.recv(32) == b'' and control.recv(32) == b'',
                    'trial controller permitted normal frontend startup')
            print('NO_LAN_BEFORE_REVIEW_OK: frontend rejected normal before native confirmation')
            return
        pid, real = os.getpid(), h.E.proc
        def role(p):
            info = real(p)
            return {**info, 'uid': 0} if p == pid else info
        grant = dict(phase='hive-commissioning', engine='strata-hy4-gsq-dual', profile=m.c.MODEL,
                     revision=m.c.REV, context=[1048576] * 2, endpoint=list(h.ENDPOINT), expires_monotonic=expiry,
                     boot_sha256=hashlib.sha256(seal.BOOT.read_bytes()).hexdigest(), inventory_sha256=a.digest,
                     runtime_sha256='b' * 64, supervisor_sha256='c' * 64, frontend_sha256='d' * 64,
                     deps_sha256='e' * 64, plan_sha256='f' * 64, lease_sha256='0' * 64, chunk=32)
        readings = dict(ram_mib=120000, vram_free_mib=[5100] * 4, temp_c=[60] * 4)
        policy = m.Prepared.__new__(m.Prepared)
        policy.grant = grant
        def checkpoint(front, native):
            require(front['pid'] == owner.pid and native['ppid'] == owner.pid, 'wrong family')
            return dict(grant)
        policy.checkpoint = checkpoint
        def only(endpoint, path):
            require(endpoint == (h.llama.LAN if normal else h.ENDPOINT) and path in ('/health', '/v1/status', '/slots'),
                    'unexpected endpoint')
            return (folder / path.split('/')[-1]).read_bytes()
        with ExitStack() as stack:
            mock = lambda *a, **kw: stack.enter_context(patch.object(*a, **kw))
            mock(h.E, 'proc', side_effect=role)
            mock(h.os, 'getuid', return_value=0)
            mock(h.os, 'geteuid', return_value=0)
            mock(m.signal, 'pidfd_send_signal', side_effect=AssertionError('no external signal'))
            mock(h.L, 'http', side_effect=only)
            mock(h.L, 'listener', return_value=None)
            mock(h.L, 'gpu_owner', return_value=None)
            from localllm.strata.strata_v0213_activation import GPUS
            def telemetry(argv):
                require(argv[0] == 'nvidia-smi' and 'used_gpu_memory' in argv[1], 'unexpected hardware query')
                return '\n'.join(f'{gpu},{pair.native["pid"]},20000' for gpu in GPUS)
            mock(h.E, 'command_output', side_effect=telemetry)
            mock(h.L, 'present', return_value=False)
            mock(h.L, 'resources', side_effect=lambda **kw: dict(readings))
            mock(h.H, 'active_api_connections', return_value=False)
            mock(m, 'empty_port', return_value=None)
            mock(h.os, 'statvfs', return_value=type('Disk', (), dict(f_bavail=130 << 20, f_frsize=1024)))
            pair = h.TrialPair(owner, Path(sys.executable).resolve(), args, exe, hashlib.sha256(token.encode()).hexdigest())
            if deny:
                rejected(lambda: pair.confirm(a1, lambda *x: False))
                require(owner.wait(timeout=10) != 0 and not pair.released and not (folder / 'health').exists(),
                        'release failure still primed')
                return
            pair.confirm(a1, lambda *x: checkpoint(*x) == grant)
            if normal:
                import hive_service as service
                control.settimeout(10)
                require(control.recv(32) == b'primed', 'missing normal primer')
                control.sendall(b'normal-lan')
                require(control.recv(32) == b'listening' and service.verify_api(*pair.live(), idle=True) == (0,0,0,0),
                        'normal handler failed')
                control.sendall(b'live')
                require(control.recv(32) == b'live', 'normal heartbeat failed')
                m.drain(pair, control)
                require(owner.returncode == 0 and pair.drained(), 'failed normal drain')
                print('NORMAL_HANDLER_OK: isolated pair, private sockets, Host/Origin, heartbeat and drain')
                return
            m.ready(pair, control, policy)
            beat = lambda: m.heartbeat(pair, control, policy, True)
            require(beat()['vram_free_mib'] == readings['vram_free_mib'], 'missing resources')
            for obj, name in ((h.L, 'listener'), (h.L, 'gpu_owner'), (policy, 'checkpoint')):
                with patch.object(obj, name, side_effect=h.E.SafetyError('proof failed')):
                    rejected(beat)
            with patch.object(h.H, 'active_api_connections', return_value=True):
                rejected(beat)
            low = '\n'.join(f'{gpu},{pair.native["pid"]},{18251 if i == 1 else 20000}'
                            for i, gpu in enumerate(GPUS))
            with patch.object(h.E, 'command_output', return_value=low):
                rejected(beat)
            with patch.object(policy, 'checkpoint', return_value={**grant, 'phase': 'normal-hive'}):
                rejected(beat)
            with patch.dict(readings, temp_c=[79] * 4):
                rejected(beat)
            with patch.dict(pair.api, start_ticks=0):
                rejected(beat)
            beat()
            m.drain(pair, control)
            require(owner.returncode == 0 and pair.drained(), 'bad control drain')
    finally:
        a1.close()
        control.close()
        if pair:
            pair.close()
        owner.wait(timeout=18)


def main():
    m.c.offline()
    require(sys.version_info[:3] == (3, 10, 12), 'use the private target interpreter')
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('tree', 'package', 'deps', 'cuda', 'archive'):
        parser.add_argument(name, type=lambda s: Path(s).resolve(strict=True))
    parser.add_argument('digest')
    a = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        check_assets(a, root)
        run = root / 'synthetic'
        run.mkdir(mode=0o700)
        exe = compile_mock(a.tree / 'engine/src/hy4flash_gguf', run)
        for name in ('terminal', 'tokenizer'):
            shutil.copytree(a.package / name, run / name)
        mock_pair(a, run, exe, deny=True)
        mock_pair(a, run, exe)
        mock_pair(a, run, exe, normal=True)
    print('MOCK_FRONTEND_OK: isolated 3.10 frontend, proof refusal, private handler, heartbeat, mutation checks, clean drain')


if __name__ == '__main__':
    main()
