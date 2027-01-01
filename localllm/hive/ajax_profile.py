"""Ajax on one physical GPU. This is independent of the sealed four-card policies."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import socket
import stat
import struct
import subprocess
import time

from localllm.core import engine_safety as E
from localllm.hive import ajax_assets as A, install_ple_q8_profiles as hive, llama_files as F
from localllm.hive.llama_files import need
from localllm.strata.strata_v0213_activation import GPUS

MENU = Path('/opt/hostllm-ajax2')
RT = A.ROOT / 'runtime'
SEAL = A.ROOT / 'runtime.json'
WORK = A.ROOT / 'work'
ENGINE = RT / 'cuda' / 'llama-server'
CASE = 'q8-f16-256k-agent-cuda-router-v2'
# Independent worker read-back, including the nine sealed local CUDA files.
WORKER_TREE = 'd2f9c564d091f263856768b690c9c6d4048f10512efb48819d1313f5ce1ec056'
APP_LOCK = '348cc900a89afc67c3fa11894cd732608bccff5cd3ffd3d61383ebd23a13de10'
ROUTER_LOCK = '4487ce7f87c74293a370338d96ba4a35f6765d011334449a1c8ee474a6442fea'
RECIPE_KEY = 'case'
PROFILE = A.PROFILE
BUNDLE = MENU / 'hive-llm-miner/profiles' / PROFILE
ODY = 'a2aa081b2592fb7a5f2394a5f60399222e9b6304'
JEFF = '3720e7c66d73b79a6e90189f3d5b0d6ecf03ddc0'
CUDA = 'b4db4ebf88c515e9d525c4065748741e0912e829'
CUDA_SEAL = '285bab306ca3d819d02b5f0dc144bc6c00eedbd9626274c62bf5bcd97064861e'
CHROME = 'chrome-159.0.8154.112'
ROLES = ('model', 'router', 'agent', 'gateway')
PORTS = (8080, 7011, 8765, 18080)
WINDOW_NS = 1800_000_000_000
VERIFY_SECONDS = 480
PYTHON = '/usr/bin/python3.10'


def safe_dir(path, uid=0):
    st = path.lstat()
    need(stat.S_ISDIR(st.st_mode) and st.st_uid == uid and not st.st_mode & 0o022 and
         path.resolve(strict=True) == path, 'Unsafe Ajax directory')


def package():
    from localllm.hive import hive_profile_switch as S
    hive.trusted_layout()
    dest = hive.ROOT / 'profiles' / PROFILE
    safe_dir(dest)
    selector = hive.ROOT / 'profile-menu-v2.sh'
    need(S.flight_sheet_current() and set(x.name for x in dest.iterdir()) == set(hive.FILES) and
         all(os.readlink(hive.ROOT / n) == 'current/' + n and
             (not n.endswith('.sh') or (dest / n).lstat().st_mode & stat.S_IXUSR) and
             hive.checked_file(dest / n, installed=True) == hive.checked_file(BUNDLE / n, installed=True)
             for n in hive.FILES) and selector.lstat().st_mode & stat.S_IXUSR and
         hive.checked_file(selector, installed=True) == hive.checked_file(MENU / 'hive-llm-miner/profile-menu.sh', installed=True),
         'Ajax Hive package differs')


def model_args():
    return [str(ENGINE), '-m', str(A.DATA / 'ajax-base-Q8_0.gguf'), '--lora', str(A.DATA / 'ajax-adapter-f32.gguf'),
            '--mmproj', str(A.DATA / 'mmproj-ajax-f16.gguf'), '--image-max-tokens', '4096', '--alias', PROFILE,
            '--host', A.BACKEND[0], '--port', str(A.BACKEND[1]), '--offline', '--no-ui', '--no-ui-mcp-proxy',
            '--no-slots', '--metrics', '--jinja', '--reasoning-format', 'deepseek', '--temp', '1.0', '--top-p', '0.95',
            '--min-p', '0', '--predict', '-1', '--fit', 'off', '-ngl', 'all', '--split-mode', 'none',
            '--ctx-size', str(A.CTX), '--parallel', '1', '--no-context-shift', '--flash-attn', 'on',
            '--cache-type-k', 'f16', '--cache-type-v', 'f16', '--cache-ram', '0', '--batch-size', '1024',
            '--ubatch-size', '256', '--threads', '4', '--threads-batch', '6', '--spec-type', 'none']


def agent_args(run):
    # Only three local streams cross the network namespace. No Hive home, host /proc,
    # Docker socket, GPU devices, credentials, administrative binaries or shared /tmp.
    tools = ('bash', 'cat', 'cp', 'date', 'ls', 'mkdir', 'mv', 'pwd', 'rm', 'head', 'tail', 'grep', 'wc')
    return [str(RT / 'bwrap'), '--unshare-all', '--die-with-parent', '--cap-drop', 'ALL',
            '--ro-bind', str(RT / 'passwd'), '/etc/passwd', '--ro-bind', str(RT / 'group'), '/etc/group',
            *(arg for name in tools for arg in ('--ro-bind', '/usr/bin/' + name, '/bin/' + name)),
            '--ro-bind', '/usr/lib', '/usr/lib', '--symlink', 'usr/lib', '/lib', '--ro-bind', '/lib64', '/lib64',
            '--ro-bind', '/etc/ssl/certs', '/etc/ssl/certs', '--ro-bind', str(RT / 'hosts'), '/etc/hosts',
            '--ro-bind-try', '/usr/share/fonts', '/usr/share/fonts', '--ro-bind-try', '/etc/fonts', '/etc/fonts',
            '--ro-bind', '/usr/bin/dash', '/bin/sh', '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/dev/shm',
            '--tmpfs', '/tmp', '--ro-bind', str(RT), str(RT), '--ro-bind', str(MENU / 'scripts/ajax_agent.py'), '/agent.py',
            '--ro-bind', str(run / 'broker'), '/broker', '--bind', str(run / 'agent'), '/channel',
            '--bind', str(WORK), '/work', '--ro-bind', str(RT / 'browsers'), '/work/.agent-browser/browsers',
            '--chdir', str(RT / 'odysseus'), '--',
            str(RT / 'app/bin/python'), '-IB', '/agent.py']


class Service:
    """Adapter for the existing direct-child pidfd, birth, UID and token proofs."""
    PROFILE, RECIPE_KEY, ROOT, need = PROFILE, RECIPE_KEY, A.ROOT, staticmethod(need)

    def __init__(self, role, run):
        need(role in ROLES, 'Unknown Ajax role')
        self.role = role
        self.run = run
        self.TOKEN_KEY = 'HOSTLLM_AJAX_' + role.upper() + '_ID'
        self.LAN = dict(model=A.BACKEND, router=A.ROUTER, agent=('unix', 0), gateway=A.LAN)[role]
        self.ENGINE = Path(self.argv(CASE, self.LAN)[0]).resolve(strict=True)

    def argv(self, recipe, endpoint):
        need(recipe == CASE and endpoint == self.LAN, 'Wrong Ajax service recipe')
        if self.role == 'model':
            return model_args()
        if self.role == 'router':
            return [str(RT / 'router/bin/python'), '-IB', '-m', 'uvicorn', 'jeff.server:app',
                    '--app-dir', str(RT / 'jeff/src'), '--host', A.ROUTER[0], '--port', str(A.ROUTER[1]),
                    '--workers', '1', '--lifespan', 'on', '--no-access-log', '--no-proxy-headers']
        if self.role == 'agent':
            return agent_args(self.run)
        return [str(RT / 'app/bin/python'), '-IB', str(MENU / 'scripts/ajax_gateway.py'), str(self.run)]

    def environment(self, *, token):
        env = {'HOME': '/nonexistent', 'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'CUDA_VISIBLE_DEVICES': '',
               'NVIDIA_VISIBLE_DEVICES': 'void', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', self.TOKEN_KEY: token}
        if self.role in ('model', 'router'):
            env.update(CUDA_VISIBLE_DEVICES=GPUS[0], NVIDIA_VISIBLE_DEVICES=GPUS[0], CUDA_DEVICE_ORDER='PCI_BUS_ID')
        else:
            # Both urllib3 distributions are pinned in app.lock. Select upstream before
            # Python's .pth hooks run; the runtime must still be immutable and verified.
            env['URLLIB3_NO_OVERRIDE'] = '1'
        if self.role == 'model':
            env['LD_LIBRARY_PATH'] = f'{RT}/cuda:/usr/local/cuda-12.9/lib64'
        elif self.role == 'router':
            # Jeff raises on unavailable explicit CUDA. Use the wheel's own libraries, not llama.cpp's.
            env.update(JEFF_CHECKPOINT=str(A.DATA / 'base'), JEFF_ADAPTERS=str(A.DATA / 'router'), JEFF_DEVICE='cuda',
                       JEFF_BACKEND='pytorch', JEFF_ADAPTER_MODE='shared', JEFF_LORA_PRECISION='model',
                       JEFF_QUEUE_MS='3000', TOKENIZERS_PARALLELISM='false')
        return env


def tree(path, *, owner=0, full=True, file_hash=F.digest):
    """Fingerprint exact regular file contents and link targets. No out-of-tree symlinks."""
    out = hashlib.sha256()
    for p in sorted(path.rglob('*')):
        st = p.lstat()
        need(st.st_uid == owner, 'Foreign Ajax runtime owner')
        if p.is_symlink():
            need(p.resolve(strict=True).is_relative_to(path), 'External runtime symlink')
            tag = os.readlink(p)
        else:
            need(not st.st_mode & 0o022 and (stat.S_ISDIR(st.st_mode) or
                 (stat.S_ISREG(st.st_mode) and st.st_nlink == 1)), 'Unsafe runtime entry')
            tag = file_hash(p) if full and p.is_file() else ''
        out.update(json.dumps([str(p.relative_to(path)), st.st_mode, st.st_size, tag]).encode() + b'\n')
    return out.hexdigest()


def control_json(path, *, private=False):
    """Ajax records contain objects, lists, strings and integers only. No ambiguous equality."""
    from localllm.hive.switch_status import _unique_fields

    def valid(value):
        if type(value) is dict:
            return all(valid(item) for item in value.values())
        if type(value) is list:
            return all(valid(item) for item in value)
        return type(value) in (str, int)

    st = F.checked_file(path, 0, private=private)
    need(st.st_size < 65536, 'Oversized Ajax record')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as source:
        need(os.path.samestat(os.fstat(fd), st), 'Ajax record replaced')
        data = source.read(st.st_size + 1)
        need(len(data) == st.st_size and os.fstat(fd).st_ctime_ns == st.st_ctime_ns and
             os.path.samestat(path.lstat(), st), 'Ajax record changed')
    record = json.loads(data, object_pairs_hook=_unique_fields)
    need(type(record) is dict and valid(record), 'Unexpected Ajax record types')
    return record


def contract():
    for folder in (A.ROOT, RT, MENU, MENU / 'scripts', MENU / 'localllm', MENU / 'localllm/hive'):
        safe_dir(folder)
    files = [*MENU.rglob('*.py'), *MENU.rglob('*.lock'), MENU / 'HostLLM.sh', MENU / 'hive-llm-miner/profile-menu.sh',
             *(BUNDLE / n for n in hive.FILES), SEAL]
    for p in files:
        F.checked_file(p, 0)
    need(F.digest(MENU / 'scripts/ajax/router.lock') == ROUTER_LOCK and
         F.digest(MENU / 'scripts/ajax/app.lock') == APP_LOCK and control_json(SEAL) == runtime_seal(WORKER_TREE),
         'Not the verified worker runtime and dependency locks')
    return {'schema': 2, 'profile': PROFILE, 'phase': 'normal-hive', 'case': CASE, 'argv': model_args(),
            'router': {'gpu': GPUS[0], 'device': 'cuda', 'base': A.JEFF, 'lock': ROUTER_LOCK},
            'gpu': GPUS[0], 'odysseus': ODY, 'jeff': JEFF, 'cuda': CUDA, 'browser': CHROME,
            'assets': {n: list(t) for n, t in A.PINS.items()},
            'policy': {str(p): F.digest(p) for p in files}}


def authorize_activation():
    grant = control_json(A.APPROVAL)
    need(grant == contract(), 'Ajax approval does not match this release')
    return grant


def installation_record():
    """Check the contents only. Expired evidence is not a permission."""
    permit = control_json(A.COMMISSION, private=True)
    need(permit.keys() == {'boot', 'phase', 'start', 'contract'} and
         permit['boot'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip() and
         permit['phase'] == 'initial-hive' and type(permit['start']) is int and
         0 <= permit['start'] <= time.monotonic_ns() and permit['contract'] == contract(),
         'Wrong Ajax installation record')
    return permit


def commissioning(*, promoting=False):
    """A normal grant cannot extend the deadline for accepting the first promotion."""
    permit = installation_record()
    need((promoting or not os.path.lexists(A.APPROVAL)) and time.monotonic_ns() < permit['start'] + WINDOW_NS,
         'Not the authorized Ajax commissioning window')
    return permit


def stamps():
    folders = {'router', 'router/ajax-router', 'router/ajax-think-router', 'base'}
    safe_dir(A.DATA, 1000)
    for name in folders:
        safe_dir(A.DATA / name, 1000)
    need({str(p.relative_to(A.DATA)) for p in A.DATA.rglob('*')} == folders | set(A.PINS),
         'Unpinned or missing Ajax files')
    result = []
    for name, (size, _) in A.PINS.items():
        st = F.checked_file(A.DATA / name, 1000, private=True)
        need(st.st_size == size, 'Ajax file size mismatch')
        result.append((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return result


def runtime_seal(digest):
    return {'tree': digest, 'cuda': CUDA, 'odysseus': ODY, 'jeff': JEFF, 'router_lock': ROUTER_LOCK}


def checked_digest(path):
    """One no-follow descriptor, bounded reads, no credit for previously idle time."""
    from localllm.hive import model_storage as storage
    model = path.is_relative_to(A.DATA)
    st = F.checked_file(path, 1000 if model else 0, private=model)
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if model:
        with storage.directory(path.parent) as parent:
            fd = os.open(path.name, flags, dir_fd=parent)
    else:
        fd = os.open(path, flags)
    with os.fdopen(fd, 'rb', buffering=0) as source:
        if model:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(fd), st), 'Ajax file replaced before verification')
        h = hashlib.sha256()
        remaining = st.st_size
        while remaining:
            start = time.monotonic()
            block = source.read(min(remaining, storage.BLOCK))
            need(block, 'Short Ajax input')
            h.update(block)
            remaining -= len(block)
            delay = start + len(block) / storage.RATE - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        need(not source.read(1) and os.fstat(fd).st_ctime_ns == st.st_ctime_ns and
             os.path.samestat(path.lstat(), st), 'Ajax input changed during read')
        return h.hexdigest()


def verify_bytes(channel):
    pid, uid, _ = struct.unpack('3i', channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    need(pid == os.getppid() and uid == 0 and os.getuid() == os.geteuid() == os.getgid() == os.getegid() == 1000 and
         not os.getgroups() and os.getpriority(os.PRIO_PROCESS, 0) >= 15 and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and
         os.environ.get('NVIDIA_VISIBLE_DEVICES') == 'void', 'Need supervised GPU-hidden model owner')
    channel.settimeout(15)
    channel.sendall(b'R')
    need(channel.recv(1) == b'R', 'Lost verification parent')
    from localllm.hive import model_storage as storage
    with storage.directory(storage.lib.SHARE) as share:
        fcntl.flock(share, fcntl.LOCK_SH | fcntl.LOCK_NB)
        before = stamps()
        need(all(checked_digest(A.DATA / n) == h for n, (_, h) in A.PINS.items()), 'Ajax asset changed')
        need(control_json(SEAL) == runtime_seal(WORKER_TREE) and
             tree(RT, file_hash=checked_digest) == WORKER_TREE and stamps() == before,
             'Runtime or input seal mismatch')
    channel.sendall(b'V')


def monitor_verifier(child, channel, argv, check):
    # A blocked read must not prevent the supervisor from yielding to Hive or a renter.
    handle = os.pidfd_open(child.pid)
    identity = None
    try:
        channel.settimeout(3)
        need(select.select([channel], [], [], 10)[0] and channel.recv(2) == b'R', 'Verifier did not identify itself')
        p = E.proc(child.pid)
        need(p and p['ppid'] == os.getpid() and p['uid'] == 1000 and p['exe'] == PYTHON and
             p['pid'] == p['sid'] == p['pgid'] == child.pid and p['cmd'] == argv, 'Unexpected verifier identity')
        identity = p
        check()
        need(E.proc(child.pid) == identity and not select.select([channel], [], [], 0)[0], 'Verifier changed')
        deadline = time.monotonic() + VERIFY_SECONDS
        channel.sendall(b'R')
        while not select.select([handle], [], [], .5)[0]:
            check()
            need(time.monotonic() < deadline, 'Ajax verification deadline')
            need(E.proc(child.pid) == identity or select.select([handle], [], [], .1)[0], 'Verifier changed')
        need(child.wait(timeout=3) == 0 and channel.recv(2) == b'V' and channel.recv(1) == b'' and
             time.monotonic() < deadline,
             'Unconfirmed Ajax verification')
        check()
    finally:
        channel.close()
        try:
            if child.poll() is None:
                if identity and E.proc(child.pid) == identity:
                    try:
                        signal.pidfd_send_signal(handle, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                child.wait(timeout=5)
        finally:
            os.close(handle)


def preflight(*, check, parent_link, permission=authorize_activation):
    package()
    grant, before = permission(), stamps()
    for folder in (WORK, WORK / 'data'):
        safe_dir(folder, 1000)
        need(not folder.lstat().st_mode & 0o077, 'Agent workspace must be private')
    F.checked_file(WORK / 'data/auth.json', 1000, private=True)
    check()
    control, data = socket.socketpair()
    with control, data:
        argv = [PYTHON, '-ISB', '-X', 'pycache_prefix=/dev/null',
                str(MENU / 'scripts/ajax.py'), 'verify', str(data.fileno())]
        child = subprocess.Popen(['/usr/bin/nice', '-n', '15', '/usr/bin/ionice', '-c', '3', *argv],
                                 user=1000, group=1000, extra_groups=[], cwd=MENU, stdin=subprocess.DEVNULL,
                                 pass_fds=(data.fileno(),), start_new_session=True, preexec_fn=parent_link(), umask=0o077,
                                 env={'HOME': '/home/user', 'PATH': '/usr/bin:/bin',
                                      'CUDA_VISIBLE_DEVICES': '', 'NVIDIA_VISIBLE_DEVICES': 'void'})
        data.close()
        monitor_verifier(child, control, argv, check)
    need(stamps() == before and permission() == grant, 'Ajax inputs changed')
    return grant, before
