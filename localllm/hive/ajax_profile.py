"""Ajax on one physical GPU. This is independent of the sealed four-card policies."""
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import time

from localllm.hive import ajax_assets as A, install_ple_q8_profiles as hive, llama_files as F
from localllm.hive.llama_files import need
from localllm.strata.strata_v0213_activation import GPUS

MENU = Path('/opt/hostllm-ajax2')
RT = A.ROOT / 'runtime'
SEAL = A.ROOT / 'runtime.json'
WORK = A.ROOT / 'work'
ENGINE = RT / 'cuda' / 'llama-server'
CASE = 'q8-f16-256k-agent-cuda-router-v2'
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


def safe_dir(path, uid=0):
    st = path.lstat()
    need(stat.S_ISDIR(st.st_mode) and st.st_uid == uid and not st.st_mode & 0o022 and
         path.resolve(strict=True) == path, 'Unsafe Ajax directory')


def package():
    from localllm.hive import hive_profile_switch as S
    hive.trusted_layout()
    dest = hive.ROOT / 'profiles' / PROFILE
    safe_dir(dest)
    need(S.flight_sheet_current() and set(x.name for x in dest.iterdir()) == set(hive.FILES) and
         all(hive.checked_file(dest / n, installed=True) == hive.checked_file(BUNDLE / n, installed=True)
             for n in hive.FILES) and hive.checked_file(hive.ROOT / 'profile-menu-v2.sh', installed=True) ==
         hive.checked_file(MENU / 'hive-llm-miner/profile-menu.sh', installed=True), 'Ajax Hive package differs')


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
        if self.role == 'model':
            env['LD_LIBRARY_PATH'] = f'{RT}/cuda:/usr/local/cuda-12.9/lib64'
        elif self.role == 'router':
            # Jeff raises on unavailable explicit CUDA. Use the wheel's own libraries, not llama.cpp's.
            env.update(JEFF_CHECKPOINT=str(A.DATA / 'base'), JEFF_ADAPTERS=str(A.DATA / 'router'), JEFF_DEVICE='cuda',
                       JEFF_BACKEND='pytorch', JEFF_ADAPTER_MODE='shared', JEFF_LORA_PRECISION='model',
                       JEFF_QUEUE_MS='3000', TOKENIZERS_PARALLELISM='false')
        return env


def tree(path, *, owner=0, full=True):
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
            tag = F.digest(p) if full and p.is_file() else ''
        out.update(json.dumps([str(p.relative_to(path)), st.st_mode, st.st_size, tag]).encode() + b'\n')
    return out.hexdigest()


def contract():
    for folder in (A.ROOT, RT, MENU, MENU / 'scripts', MENU / 'localllm', MENU / 'localllm/hive'):
        safe_dir(folder)
    files = [*MENU.rglob('*.py'), *MENU.rglob('*.lock'), MENU / 'HostLLM.sh', MENU / 'hive-llm-miner/profile-menu.sh',
             *(BUNDLE / n for n in hive.FILES), SEAL]
    for p in files:
        F.checked_file(p, 0)
    need(F.digest(MENU / 'scripts/ajax/router.lock') == ROUTER_LOCK, 'Unexpected GPU router dependencies')
    return {'schema': 2, 'profile': PROFILE, 'phase': 'normal-hive', 'case': CASE, 'argv': model_args(),
            'router': {'gpu': GPUS[0], 'device': 'cuda', 'base': A.JEFF, 'lock': ROUTER_LOCK},
            'gpu': GPUS[0], 'odysseus': ODY, 'jeff': JEFF, 'cuda': CUDA, 'browser': CHROME,
            'assets': {n: list(t) for n, t in A.PINS.items()},
            'policy': {str(p): F.digest(p) for p in files}}


def authorize_activation():
    grant = F.checked_json(A.APPROVAL)
    need(grant == contract(), 'Ajax approval does not match this release')
    return grant


def commissioning():
    """A short, boot-bound installation test, never accepted by the operator menu."""
    permit = F.checked_json(A.COMMISSION, private=True)
    now = time.monotonic_ns()
    need(not os.path.lexists(A.APPROVAL) and permit.get('boot') == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
         and permit.get('phase') == 'initial-hive' and type(permit.get('start')) is int and
         permit['start'] <= now < permit['start'] + 1800_000_000_000 and permit['contract'] == contract(),
         'Not the authorized Ajax commissioning window')
    return permit


def stamps():
    for p in (A.DATA, A.DATA / 'router', A.DATA / 'router/ajax-router', A.DATA / 'router/ajax-think-router', A.DATA / 'base'):
        safe_dir(p, 1000)
    need({str(p.relative_to(A.DATA)) for p in A.DATA.rglob('*') if not p.is_dir() or p.is_symlink()} == set(A.PINS),
         'Unpinned or missing Ajax files')
    result = []
    for name, (size, _) in A.PINS.items():
        st = F.checked_file(A.DATA / name, 1000, private=True)
        need(st.st_size == size, 'Ajax file size mismatch')
        result.append((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return result


def runtime_seal(digest):
    return {'tree': digest, 'cuda': CUDA, 'odysseus': ODY, 'jeff': JEFF, 'router_lock': ROUTER_LOCK}


def verify_bytes():
    need(os.getuid() == os.geteuid() == 1000 and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and
         os.environ.get('NVIDIA_VISIBLE_DEVICES') == 'void', 'Need GPU-hidden model owner')
    before = stamps()
    need(all(F.digest(A.DATA / n) == h for n, (_, h) in A.PINS.items()) and stamps() == before, 'Ajax asset changed')
    need(F.checked_json(SEAL) == runtime_seal(tree(RT)), 'Runtime seal mismatch')


def preflight(*, permission=authorize_activation):
    package()
    grant, before = permission(), stamps()
    for folder in (WORK, WORK / 'data'):
        safe_dir(folder, 1000)
        need(not folder.lstat().st_mode & 0o077, 'Agent workspace must be private')
    F.checked_file(WORK / 'data/auth.json', 1000, private=True)
    subprocess.run(['/usr/bin/nice', '-n', '15', '/usr/bin/ionice', '-c', '3', '/usr/bin/python3.10', '-ISB',
                    '-X', 'pycache_prefix=/dev/null', str(MENU / 'scripts/ajax.py'), 'verify'], timeout=240, check=True,
                   user=1000, group=1000, extra_groups=[], cwd=MENU, stdin=subprocess.DEVNULL,
                   env={'HOME': '/home/user', 'PATH': '/usr/bin:/bin', 'CUDA_VISIBLE_DEVICES': '', 'NVIDIA_VISIBLE_DEVICES': 'void'})
    need(stamps() == before and permission() == grant, 'Ajax inputs changed')
    return grant, before
