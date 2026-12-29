"""Test in-memory commissioning checks on a separate, GPU-hidden CPU development host only.

Two real UID1000 subprocesses (Python and the synthetic C++ engine), private
pipes, launch ID and pidfds. The root role is simulated. No TCP bind, signal,
permission, CUDA engine, live process enumeration, Hive operation or SSH.
"""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import secrets
import socket
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch

from hy41_strata_dual import KIT, compile_mock, require

sys.path.insert(0, str(KIT))
import handoff as h


@contextmanager
def refused():
    try:
        yield
    except h.E.SafetyError:
        return
    raise RuntimeError('unsafe condition passed')


def resources():
    expected = [24576, [4096] * 4, [78] * 4, 128 << 30]
    h.bounds(*expected)
    h.bounds(114688, [23700] * 4, [78] * 4, 128 << 30, startup=True)
    for i, bad in ((0, 24575), (1, [4096, 4096, 4095, 4096]), (2, [60, 60, 60, 79]), (1, [5000] * 3),
                   (2, [-1] * 4), (3, (128 << 30) - 1)):
        altered = list(expected)
        altered[i] = bad
        with refused():
            h.bounds(*altered)
    with refused():
        h.bounds(114687, [23700] * 4, [78] * 4, 128 << 30, startup=True)
    boot = b'synthetic-boot'
    data = dict(phase='hive-commissioning', engine='strata-hy4-gsq-dual', context=[1048576] * 2,
                endpoint=['127.0.0.1', 18080], revision=h.candidate.REV, profile=h.candidate.MODEL,
                boot_sha256=hashlib.sha256(boot).hexdigest(), expires_monotonic=1801,
                inventory_sha256='a' * 64, runtime_sha256='b' * 64, supervisor_sha256='c' * 64, frontend_sha256='d' * 64,
                deps_sha256='e' * 64, plan_sha256='f' * 64, lease_sha256='0' * 64, chunk=32)
    with patch.object(h.L, 'present', return_value=False):
        h.check_trial(dict(data), data, boot, 1.1)
        for k, v in (('endpoint', ['0.0.0.0', 8080]), ('phase', 'normal-hive'), ('context', [1048576]),
                     ('revision', 'stock'), ('expires_monotonic', 1802), ('runtime_sha256', 'stale'),
                     ('chunk', 256), ('lease_sha256', ''), ('plan_sha256', 'foreign'), ('deps_sha256', 'other')):
            modified = {**data, k: v}
            with refused():
                h.check_trial(modified, modified, boot, 1)
        with refused():
            h.check_trial(data, data, boot, 1801)
        with refused():
            h.check_trial(data, data, boot + b'changed', 10)
        with refused():
            h.check_trial(data, {**data, 'inventory_sha256': '2' * 64}, boot, 10)
    for conflict in (h.llama.APPROVAL, h.llama.TRIAL_APPROVAL, h.llama.STATE / 'server.json'):
        with patch.object(h.L, 'present', side_effect=lambda f: f == conflict), refused():
            h.check_trial(data, data, boot, 10)
    print('TRIAL_BOUNDS_OK: resource boundaries, boot, expiry, conflicts, pins and loopback only')


def pair_test(tree, exe, *, deny=False):
    # The child script is static, isolated and uses only this new private directory's mock executable.
    body = '''import os,socket,sys
from pathlib import Path
assert os.getuid() == 1000 and os.getenv('CUDA_VISIBLE_DEVICES') == ''
fd, kit, terminal = sys.argv[1:]
sys.path[:0] = [kit, terminal]
import handoff as h
from serve import server
channel = socket.socket(fileno=int(fd))
engine = None
try:
    engine = server.StrataEngine(str(Path.cwd() / 'strata-hy4'), h.candidate.recipe()['native_args'][1:],
                                 cwd=str(Path.cwd()), env=dict(os.environ),
                                 gsq_confirm=lambda child: h.confirm_child(channel, child))
    print('READY', flush=True)
    sys.stdin.readline()
except RuntimeError as exc:
    if 'release denied' not in str(exc): raise
    print('DENIED', flush=True)
finally:
    if engine: engine.close()
'''
    # Isolated Python still needs the private regex module used by this Strata build.
    import regex
    body = body.replace('import handoff as h', 'sys.path.append(' + repr(str(Path(regex.__file__).resolve().parents[1])) + ')\nimport handoff as h')
    token = secrets.token_hex(24)
    digest = hashlib.sha256(token.encode()).hexdigest()
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    args = [sys.executable, '-I', '-B', '-c', body, str(b.fileno()), str(KIT), str(tree / 'terminal')]
    api = sp.Popen(args, cwd=exe.parent, start_new_session=True, pass_fds=(b.fileno(),),
                   env={**os.environ, h.TOKEN_KEY: token}, stdin=sp.PIPE, stdout=sp.PIPE)
    b.close()
    pair = None
    try:
        current, read_proc = os.getpid(), h.E.proc
        def role(pid):
            # Only the role of this test controller is mocked. No elevation and no other process is changed.
            real = read_proc(pid)
            return {**real, 'uid': 0} if pid == current else real
        with patch.object(h.E, 'proc', side_effect=role), patch.object(h.os, 'getuid', return_value=0), \
                patch.object(h.os, 'geteuid', return_value=0):
            pair = h.TrialPair(api, Path(sys.executable).resolve(), args, exe, digest)
            def check(frontend, native):
                return not deny and frontend['pid'] == api.pid and native['ppid'] == api.pid
            if deny:
                with refused():
                    pair.confirm(a, check)
                require(api.stdout.readline() == b'DENIED\n', 'startup refused incorrectly')
                with refused():
                    pair.live()
            else:
                pair.confirm(a, check)
                require(api.stdout.readline() == b'READY\n', 'fixture handshake failed')
                front, child = pair.live()
                for k in ('pid', 'uid', 'cmd', 'start_ticks', 'sid', 'pgid', 'ppid', 'exe'):
                    with patch.dict(pair.native, {k: 0 if k != 'pid' else front['pid']}), refused():
                        pair.live()
                with patch.object(pair, 'digest', '0' * 64), refused():
                    pair.live()
                require(not pair.drained() and pair.live() == (front, child), 'premature drain')
            with refused():
                pair.confirm(a, check)
        api.stdin.close()
        require(api.wait(timeout=8) == 0, 'CPU frontend did not exit cleanly')
        if not deny:
            require(pair.drained(), 'both pidfds must drain')
            with refused():
                pair.live()
    finally:
        a.close()
        if pair:
            pair.close()
        api.stdin.close()
        api.stdout.close()
        api.wait(timeout=8)


if __name__ == '__main__':
    h.candidate.offline()
    resources()
    tree = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as d:
        exe = compile_mock(tree / 'engine/src/hy4flash_gguf', Path(d))
        pair_test(tree, exe, deny=True)
        pair_test(tree, exe)
    print('MOCK_PAIR_OK: private release/denial, no second bind, token, identity mutations and two-pidfd drain')
