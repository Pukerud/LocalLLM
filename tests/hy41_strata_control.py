"""Exercise the real foreground context, abort and measurement lifetime on a CPU host.

Substitute the UID1000 synthetic frontend used by the separate package rehearsal,
never stock controls, root privilege, real listeners, GPU queries or real signals.
"""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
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

from hy41_strata_rehearse import CHILD, KIT, compile_mock, h, m, require, seal, publish
from hy41_strata_guard import refused


@contextmanager
def lost_marker(path):
    """The real stock marker reader raises ENOENT before the boolean lease check."""
    try:
        yield
    except FileNotFoundError as exc:
        require(Path(exc.filename) == path, 'unrelated missing file')
        return
    raise RuntimeError('continued after the loss of STOP')


def context(root, deps, exe, fault):
    policy = m.Prepared.__new__(m.Prepared)
    policy.used = True
    policy.authority = policy.release = 'fixture'
    policy.checked_at = policy.cut_at = time.monotonic()
    policy.chunk = 32
    policy.grant = dict(phase='hive-commissioning', engine='strata-hy4-gsq-dual', profile=m.c.MODEL,
                        revision=m.c.REV, context=[m.c.CTX] * 2, endpoint=list(h.ENDPOINT),
                        expires_monotonic=int(time.monotonic()) + 150,
                        boot_sha256=hashlib.sha256(seal.BOOT.read_bytes()).hexdigest(), inventory_sha256=publish.PIN,
                        runtime_sha256='b' * 64, supervisor_sha256='c' * 64, frontend_sha256='d' * 64,
                        deps_sha256='e' * 64, plan_sha256='f' * 64, lease_sha256='0' * 64, chunk=32)
    state = SimpleNamespace(owner=None, native=None, signals=[], checkpoints=0, fault=False)
    real_proc, parent = h.E.proc, os.getpid()
    from localllm.strata.strata_v0213_activation import GPUS
    def spawn(policy, start, control, token):
        require(state.owner is None, 'second spawn')
        argv = [sys.executable, '-ISB', '-c', CHILD, str(KIT), str(deps), 'serve.server',
                str(start.fileno()), str(control.fileno()), str(policy.grant['expires_monotonic'])]
        env = {'PATH': '/usr/bin:/bin', 'HOME': str(root), 'CUDA_VISIBLE_DEVICES': '', 'NVIDIA_VISIBLE_DEVICES': 'void',
               h.TOKEN_KEY: token, **m.c.recipe()['environment_overrides']}
        state.owner = sp.Popen(argv, env=env, cwd=root, start_new_session=True, stdin=sp.DEVNULL, stdout=sp.DEVNULL,
                               pass_fds=(start.fileno(), control.fileno()), stderr=sp.DEVNULL)
        return state.owner, argv
    def process(pid):
        p = real_proc(pid)
        return {**p, 'uid': 0} if pid == parent else p
    def checkpoint(api=None, native=None):
        state.checkpoints += 1
        if state.fault == 'lost-stop':
            m.S.llama_marker()
            raise AssertionError('expected missing STOP')
        if state.fault == 'rental':
            raise h.E.SafetyError('simulated rental')
        if api:
            require(api['pid'] == state.owner.pid and native['ppid'] == api['pid'], 'wrong ancestry')
            if not state.native:
                state.native = native
            require(native == state.native, 'swapped child')
        elif state.owner:
            require(state.owner.returncode == 0 and not real_proc(state.native['pid']), 'premature drain')
        return dict(policy.grant)
    policy.checkpoint = checkpoint
    def query(argv):
        require(argv[0] == 'nvidia-smi' and 'used_gpu_memory' in argv[1], 'unexpected query')
        return '\n'.join(f'{uuid},{state.native["pid"]},19900' for uuid in GPUS)
    def signal_check(fd, signum):
        # No actual signal. Verify the pidfd, then allow protocol drain to finish.
        target = Path(f'/proc/self/fdinfo/{fd}').read_text()
        require(f'Pid:\t{state.native["pid"]}\n' in target and signum == m.signal.SIGTERM and
                real_proc(state.native['pid']) == state.native, 'wrong abort target')
        state.signals.append(signum)
    def fake_http(endpoint, path):
        require(endpoint == h.ENDPOINT and path in ('/health', '/v1/status', '/slots'), 'wrong endpoint')
        return (root / path.split('/')[-1]).read_bytes()
    def deny(*a, **kw):
        raise AssertionError('unexpected control')
    with ExitStack() as stack:
        mock = lambda *a, **kw: stack.enter_context(patch.object(*a, **kw))
        mock(m.Q, 'selector_reservation', side_effect=nullcontext)
        mock(seal, 'release_stamp', return_value=policy.release)
        mock(seal, 'NATIVE', exe)
        mock(seal, 'PYTHON', Path(sys.executable).resolve())
        mock(m, 'spawn', side_effect=spawn)
        mock(m, 'empty_port', return_value=None)
        mock(m.S, 'run', side_effect=deny)
        mock(m.S, 'stop_owned_v31', side_effect=deny)
        mock(m.Q, 'start_grant', side_effect=deny)
        mock(m.Q, 'remove_grant', side_effect=deny)
        mock(m.signal, 'pidfd_send_signal', side_effect=signal_check)
        mock(h.E, 'command_output', side_effect=query)
        mock(h.E, 'proc', side_effect=process)
        mock(h.E, 'launch_gate', return_value=None)
        mock(h.E, 'docker_empty', return_value=None)
        mock(h.H, 'gpu_jobs', return_value=[])
        mock(h.H, 'active_api_connections', return_value=False)
        mock(h.L, 'http', side_effect=fake_http)
        mock(h.L, 'listener', return_value=None)
        mock(h.L, 'gpu_owner', return_value=None)
        mock(h.L, 'present', return_value=False)
        mock(h.L, 'resources', side_effect=lambda **kw: dict(ram_mib=120000, vram_free_mib=[24000]*4, temp_c=[65]*4))
        mock(os, 'getuid', return_value=0)
        mock(os, 'geteuid', return_value=0)
        mock(os, 'statvfs', return_value=SimpleNamespace(f_bavail=130 << 20, f_frsize=1024))
        # Model the observed OSN miner start after the first successful heartbeat.
        # Use only fixture paths. Do not change the real controller or Hive state.
        marker = root / 'MINER_STOP'
        mock(m.H, 'STOP', marker)
        mock(m.H, 'RUN', root / 'MINER_RUN')
        expected = lost_marker(marker) if fault == 'lost-stop' else refused() if fault else nullcontext()
        with expected:
            with m.trial(policy) as (initial, guard):
                require(initial['stop_to_loopback_s'] > 0 and not policy.closed_clean, 'bad trial clock')
                guard(True)
                state.fault = fault
                if fault == 'lost-stop':
                    m.H.RUN.write_text('fixture')
                guard(False)
        if fault == 'lost-stop':
            require(m.H.RUN.read_text() == 'fixture' and not marker.exists(), 'altered replacement markers')
        with refused():
            with m.trial(policy):
                raise AssertionError('trial replayed')
    require(state.owner.returncode == 0 and state.checkpoints > 5 and policy.closed_clean == (not fault) and
            len(state.signals) == int(bool(fault)), 'wrong trial result')


def failure_paths():
    class Owner:
        def wait(self, timeout):
            if timeout == 10:
                raise sp.TimeoutExpired('fixture', 10)
            return 0
    for reason in ('unacknowledged', 'timeout', 'changed', 'timeout_abort'):
        signals = []
        def live():
            if reason == 'changed':
                raise h.E.SafetyError('identity no longer matches')
        pair = SimpleNamespace(owner=Owner(), released=True, native_fd=-1, live=live, drained=lambda: False)
        if reason == 'unacknowledged':
            pair.owner.wait = lambda timeout: 0
            statuses = iter((False, True))
            pair.drained = lambda: next(statuses)
        x, y = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with x, y, patch.object(m.signal, 'pidfd_send_signal', side_effect=lambda fd, sig: signals.append(fd)):
            y.sendall(b'not-drained')
            with refused():
                m.drain(pair, x, abort=reason in ('changed', 'timeout_abort'))
        require(signals == ([-1] if reason in ('timeout', 'timeout_abort') else []), 'unsafe signal attempt')
    print('MOCK_DRAIN_OK: no acknowledgement, timeout, abort, identity loss and no repeat signal')


def measurement_loss():
    # Use the real isolated watchdog, not a thread in the parent. Simulate an
    # indefinitely blocked response. On loss of the guard the child must self-exit.
    exe = sys.executable
    body = '''import socket,time
with socket.socket(fileno=fd) as channel:
    channel.sendall(b'busy')
    time.sleep(15)
'''
    actual = sp.Popen
    children = []
    def spawn(argv, **kw):
        require(kw.pop('user') == kw.pop('group') == 1000 and kw.pop('extra_groups') == [], 'wrong UID')
        require(argv[3].startswith(m.CLIENT_BOOT), 'missing controller watchdog')
        p = actual([exe, '-ISB', '-c', m.CLIENT_BOOT + body, *argv[4:6]], **kw)
        children.append(p)
        return p
    def guard(idle):
        if not idle:
            raise h.E.SafetyError('lost gate')
        return {}
    policy = SimpleNamespace(closed_clean=False, chunk=32, passed=set(), grant={'expires_monotonic': time.monotonic()+100})
    with patch.object(sp, 'Popen', side_effect=spawn), refused():
        m.measure(policy, guard, m.MODES[0])  # actual initial mode for this sealed supplement
    require(len(children) == 1 and children[0].returncode == 125 and not policy.passed, 'measurement survived control loss')
    print('MOCK_CLIENT_HUP_OK: blocked UID1000 client self-exited and was reaped')


if __name__ == '__main__':
    m.c.offline()
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('tree', 'package', 'deps'):
        ap.add_argument(name, type=lambda s: Path(s).resolve(strict=True))
    a = ap.parse_args()
    failure_paths()
    measurement_loss()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        exe = compile_mock(a.tree / 'engine/src/hy4flash_gguf', root)
        for name in ('terminal', 'tokenizer'):
            shutil.copytree(a.package / name, root / name)
        for fault in (None, 'rental', 'lost-stop'):
            context(root, a.deps, exe, fault)
    print('MOCK_CONTEXT_OK: one-shot drain, rental, STOP loss with RUN present, pidfd target, no automatic return')
