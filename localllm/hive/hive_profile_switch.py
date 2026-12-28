#!/usr/bin/env python3
"""Serialized Hive LLM profile switching. Never stops rentals or manual/unowned servers."""
import argparse
import filecmp
import hashlib
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import time

from localllm.core import hosting_lifecycle as hosting
from localllm.core.engine_safety import SafetyError, command_output, docker_empty, proc, same_process
from localllm.models.glimmer import profile as glimmer
from localllm.models.hy41 import profile as hy41
from localllm.models.nano95 import profile as nano95
from localllm.models.sc117 import ple_q8_assets
from localllm.models.sc117 import sc117_q8_2slot_profile as sc117_two
from localllm.models.unsloth import unsloth_v31_profile as v31
from localllm.models.unsloth import unsloth_v31_v0159_profile as v3159
from localllm.models.unsloth import unsloth_v31_v0159_tuned_profile as v3159_tuned
from localllm.models.unsloth import unsloth_v31_v0166_profile as v3166
from localllm.qwen4 import qwen4_heretic_profile as q4h

from localllm.layout import REPO as SCRIPT_ROOT
WRAPPER = Path('/hive/miners/custom/llm-hosting/h-run.sh')
CURRENT = WRAPPER.parent / 'current'
CUR_MINER = Path('/run/hive/cur_miner')
JOURNAL = hosting.ROOT / 'hive-profile-switch.json'
HERETIC_PROFILE = 'swift15-heretic-re'
PROFILES = ('swift15u-q8', sc117_two.HIVE_PROFILE, v31.HIVE_PROFILE)
LLAMA_PROFILES = {p.PROFILE: p for p in (nano95, glimmer, hy41)}
PREPARED_PROFILES = (v3159.HIVE_PROFILE, v3159_tuned.HIVE_PROFILE, v3166.HIVE_PROFILE, q4h.HIVE_PROFILE, *LLAMA_PROFILES)
RETIRED_MENU_PROFILES = (v31.HIVE_PROFILE, v3159.HIVE_PROFILE, v3159_tuned.HIVE_PROFILE)
DEEPSEEK_PROFILE = 'deepseek41-abiray-iq2_xxs'  # retained historical recovery/readiness implementation only
SC117_V0146_PROFILE = 'iq3_s-sc117-abliterated-v0146'
SC117_V0146_READINESS = (
    'TRIAL CONFIG: unqualified SC117 IQ3_S; Strata=0.1.46; trusted-LAN=0.0.0.0:8080 (unauthenticated); '
    'native 262144; INT8 KV (32768 resident); stock/non-abliterated MTP head; --spec=3; CPU vision; '
    'one serving slot/group; prefill=auto; split=14,24,36; trim-stage-weights; '
    'conversation cache=8192 MiB / 4 slots; pipeline-windows=2; new SM86 release defaults enabled. This is not qualification.'
)


def prepared_profile_module(profile):
    if profile == v3159.HIVE_PROFILE:
        return v3159
    if profile == v3159_tuned.HIVE_PROFILE:
        return v3159_tuned
    if profile == v3166.HIVE_PROFILE:
        return v3166
    if profile == q4h.HIVE_PROFILE:
        return q4h
    if profile in LLAMA_PROFILES:
        return LLAMA_PROFILES[profile]
    raise SafetyError('Unknown prepared variant; no shared permission bypass')


def say(message):
    print(f'[Hive switch] {message}', flush=True)


def recovery_command():
    return (f'sudo env HOSTLLM_STATE_ROOT={shlex.quote(str(hosting.ROOT))} '
            f'python3 {shlex.quote(str(SCRIPT_ROOT / "hive_profile_switch.py"))} --recover')


def llm_processes():
    """Inspect only recognized launchers/servers, not unrelated root/renter processes."""
    result = []
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit():
            continue
        try:
            args = (directory / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
        except (FileNotFoundError, ProcessLookupError):
            continue
        names = {os.path.basename(arg) for arg in args}
        if not (names & {b'llama-server', b'strata', b'strata-dsv41', b'strata-vision', b'strata_launcher.py', b'v0159_tuned_strata_launcher.py', b'v0166_strata_launcher.py', b'qwen4_heretic_strata_launcher.py', b'v1qwen38.sh', b'tensorsharp_launcher.py', b'TensorSharp.Server.Host.dll', b'TensorSharp.Server.Host'} or
                b'serve.server' in args or b'llama_cpp.server' in args):
            continue
        identity = proc(int(directory.name))
        if identity:
            result.append(identity)
    return result


def owned_wrappers():
    info = WRAPPER.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
        raise SafetyError('Installed Hive LLM wrapper is not a trusted root-owned file')
    wrappers = {}
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit():
            continue
        try:
            args = (directory / 'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError):
            continue
        if os.fsencode(WRAPPER) not in args:
            continue
        identity = proc(int(directory.name))
        if identity and identity['uid'] == 0 and identity['exe'] in ('/usr/bin/bash', '/bin/bash'):
            wrappers[identity['pid']] = identity
    return wrappers


def belongs_to_wrapper(identity, wrappers):
    """Require a coherent live ancestry chain; never authorize a reusable bare PID."""
    seen = set()
    current = identity
    while current and current['pid'] not in seen:
        seen.add(current['pid'])
        live = proc(current['pid'])
        if not same_process(current, live) or current['ppid'] != live['ppid']:
            return False
        if current['pid'] in wrappers:
            return same_process(wrappers[current['pid']], live)
        if current['ppid'] <= 1:
            return False
        current = proc(current['ppid'])
    return False


def verified_hive_fallback_parent(identity):
    """Hive CLI starts may inherit a user-session cgroup. Prove the exact root
    parent running the installed Wildrig h-run.sh rather than trusting that group.
    Hive ships these scripts owned by its trusted operator, as it does /hive.
    """
    import pwd
    script = Path('/hive/miners/custom/wildrig-multi-hiveos/h-run.sh')
    parent = proc(identity.get('ppid', 0))
    if (not parent or parent.get('uid') != 0 or parent.get('exe') not in ('/bin/bash', '/usr/bin/bash') or
            parent.get('cmd', [None, None])[1:2] != [str(script)] or parent.get('sid') != identity.get('sid')):
        return False
    info = script.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid not in (0, pwd.getpwnam('user').pw_uid) or
            info.st_mode & 0o022 or not same_process(parent, proc(parent['pid']))):
        return False
    return True


def verified_fallback_miner_jobs(jobs):
    """Only observed root Wildrig with Hive service or verified script ownership."""
    if not jobs or CUR_MINER.is_symlink() or not CUR_MINER.is_file() or CUR_MINER.read_text().strip() != 'custom':
        return []
    for identity in jobs:
        if identity.get('uid') != 0 or identity.get('exe') != '/hive/miners/custom/wildrig-multi-hiveos/wildrig-multi':
            return []
        group = (Path('/proc') / str(identity['pid']) / 'cgroup').read_text()
        if not any('/system.slice/' + unit in group for unit in ('osn.service', 'hive.service')) and not verified_hive_fallback_parent(identity):
            return []
        if not same_process(identity, proc(identity['pid'])):
            raise SafetyError('Fallback miner identity changed; no service was stopped')
    return jobs


def inspect_owned_workload(*, allow_fallback_miner=False):
    docker_empty()  # BEFORE any service/miner stop: every container may be a rental.
    if hosting.read_lease() is not None:
        raise SafetyError('A manual HostLLM hosting session is active; stop it with Ctrl+C/[9] before changing Hive')
    wrappers = owned_wrappers()
    processes = llm_processes()
    jobs = hosting.gpu_jobs()
    if wrappers and (CUR_MINER.is_symlink() or CUR_MINER.read_text().strip() != 'custom'):
        raise SafetyError('Hive miner selection is not exclusively custom; nothing was stopped')
    fallback = verified_fallback_miner_jobs(jobs) if allow_fallback_miner and not wrappers else []
    fallback_pids = {identity['pid'] for identity in fallback}
    if any(not belongs_to_wrapper(identity, wrappers) and identity['pid'] not in fallback_pids for identity in processes + jobs):
        raise SafetyError('A manual/unowned LLM or GPU workload is present; nothing was stopped')
    # Repeat the rental check after walking process identities.
    docker_empty()
    return wrappers


def teardown_identity(identity):
    # Persist no mining command arguments, API keys, or other secrets.
    return {**{key: identity[key] for key in ('pid','start_ticks','exe','uid','pgid','sid')},
            'cmd_sha256': hashlib.sha256(json.dumps(identity['cmd'],separators=(',',':')).encode()).hexdigest()}


def capture_owned_teardown(wrappers, fallback):
    known={}
    for identity in [*wrappers.values(),*llm_processes(),*hosting.gpu_jobs()]:
        if (not any(same_process(identity,p) for p in [*wrappers.values(),*fallback]) and
                not belongs_to_wrapper(identity,wrappers)):
            raise SafetyError('A new unowned process appeared before Hive stop; nothing was stopped')
        known[identity['pid']]=teardown_identity(identity)
    return list(known.values())


def wait_owned_teardown(records, timeout=90):
    """Wait, never signal: a recorded native/launcher can outlive its Hive shell.
    Only unchanged recorded identities or new children of its STILL LIVE exact
    wrapper may drain. Reused PIDs, manual launches and rentals stay refused.
    """
    known={record['pid']:record for record in records}
    deadline=time.monotonic()+timeout
    while True:
        docker_empty()
        if hosting.read_lease() is not None:raise SafetyError('Another hosting lease appeared during Hive teardown')
        wrappers=owned_wrappers()
        original={pid:p for pid,p in wrappers.items() if teardown_identity(p)==known.get(pid)}
        remaining=[*wrappers.values(),*llm_processes(),*hosting.gpu_jobs()]
        for identity in remaining:
            record=teardown_identity(identity)
            if record!=known.get(identity['pid']) and not belongs_to_wrapper(identity,original):
                raise SafetyError('A new manual/unowned process appeared during Hive teardown; it was not stopped')
            known[identity['pid']]=record
        if not remaining:return
        if time.monotonic()>=deadline:raise SafetyError('Recorded Hive teardown did not finish; no unknown process was stopped')
        time.sleep(.1)


def run(command, timeout=180):
    result = subprocess.run(command, timeout=timeout)
    if result.returncode:
        raise SafetyError(f'{Path(command[0]).name} failed (exit {result.returncode}); see its output above')


def write_journal(value):
    hosting.ROOT.mkdir(parents=True, exist_ok=True)
    if JOURNAL.is_symlink():
        raise SafetyError('Hive profile-switch journal is symlinked')
    temporary = JOURNAL.with_name(f'.hive-switch.{os.getpid()}.{secrets.token_hex(8)}.tmp')
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, JOURNAL)
    finally:
        temporary.unlink(missing_ok=True)


def read_journal():
    info = JOURNAL.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or stat.S_IMODE(info.st_mode) != 0o600 or
            info.st_size > 16384):
        raise SafetyError('Hive switch recovery journal is unsafe')
    value = json.loads(JOURNAL.read_text())
    if (value.get('version') != 1 or type(value.get('osn_was_active')) is not bool or
            type(value.get('miner_was_running')) is not bool or
            type(value.get('stop_was_present')) is not bool or
            not isinstance(value.get('stop_value'), str)):
        raise SafetyError('Hive switch recovery journal is malformed')
    return value


def llama_handoff(target, source):
    return target in LLAMA_PROFILES or any(source == 'profiles/' + name for name in LLAMA_PROFILES)


def llama_marker():
    st = hosting.STOP.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or hosting.STOP.read_bytes() != b'1\n':
        raise SafetyError('Unverified llama.cpp stop marker; no automatic restore')
    return [st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size]


def restore(previous):
    guarded = llama_handoff(previous.get('target'), previous.get('previous_selection'))
    if guarded:
        from localllm.qwen4.qwen4_release_compare import stock_screen
        from localllm.strata.strata_v0213_activation import hardware
        hardware()
        selection = os.readlink(CURRENT)
        if (hosting.service_state() != 'active' or not package_current(Path(selection).name) or
                selection not in (previous.get('previous_selection'), 'profiles/' + previous['target']) or
                previous.get('nemo_marker') is None or llama_marker() != previous['nemo_marker']):
            raise SafetyError('llama.cpp transaction changed externally; do not modify admission or guess a restore')
    if previous.get('owned_teardown') and previous.get('stage') in ('prepared','selecting'):
        wait_owned_teardown(previous['owned_teardown'])
    wrappers = inspect_owned_workload()
    if hosting.STOP.is_symlink():
        raise SafetyError('Hive stop marker became symlinked; recovery is required')
    if guarded:
        stock_screen(wrappers)
        if llama_marker() != previous['nemo_marker']:
            raise SafetyError('llama.cpp marker changed before restore')
    previous['stage']='restoring'
    write_journal(previous)
    if previous['stop_was_present']:
        hosting.STOP.write_text(previous['stop_value'])
    else:
        hosting.STOP.unlink(missing_ok=True)
    # New launchers wait for our lifecycle reservation. Rental admission stays
    # running and every new model start rechecks Docker/GPU ownership.
    if previous['miner_was_running'] and not wrappers:
        say('Starting the selected Hive LLM miner...')
        if guarded:
            stock_screen({})
        run(miner_command('start', guarded=guarded), timeout=90)
    if not guarded and previous['osn_was_active'] and hosting.service_state() != 'active':
        say('Restoring OctaSpace...')
        run(['systemctl', 'start', hosting.SERVICE], timeout=60)
    JOURNAL.unlink()


def flight_sheet_current(wallet=Path('/hive-config/wallet.conf'), rig=Path('/hive-config/rig.conf')):
    # Cloud refreshes may shell-quote CUSTOM_MINER and omit the default config
    # filename. Parse only literal values (never source the file) and preserve
    # the cloud install URL; exact installed bundle bytes are checked separately.
    import shlex
    try:
        if rig.is_symlink() or wallet.is_symlink():return False
        def value(path,key,default=None):
            rows=[line[len(key)+1:] for line in path.read_text().splitlines() if line.startswith(key+'=')]
            if not rows:return default
            if len(rows)!=1:return None
            words=shlex.split(rows[0]);return words[0] if len(words)==1 else ('' if not words else None)
        from urllib.parse import urlsplit
        install_url=value(wallet,'CUSTOM_INSTALL_URL','')
        if install_url is None:return False
        parsed=urlsplit(install_url)
        trusted_url=(not install_url or (parsed.scheme=='https' and not parsed.username and not parsed.password and
                     not parsed.query and not parsed.fragment and parsed.hostname in ('github.com','raw.githubusercontent.com') and
                     parsed.path.startswith('/Pukerud/LocalLLM/') and parsed.path.endswith('/llm-hosting.tar.gz')))
        return (value(rig,'MINER')=='custom' and value(wallet,'CUSTOM_MINER')=='llm-hosting' and trusted_url and
                value(wallet,'CUSTOM_CONFIG_FILENAME','') in ('','/hive/miners/custom/llm-hosting/llm-hosting.conf'))
    except (OSError,ValueError):return False


def package_current(profile):
    if not flight_sheet_current():return False
    source = SCRIPT_ROOT / 'hive-llm-miner'
    files = [('profile-menu.sh', 'profile-menu.sh')] + [
        (f'profiles/{profile}/{name}', f'profiles/{profile}/{name}')
        for name in ('h-manifest.conf', 'h-config.sh', 'h-run.sh', 'h-stats.sh', 'llm-hosting.conf')]
    return all((source / src).is_file() and (WRAPPER.parent / dst).is_file() and
               not (WRAPPER.parent / dst).is_symlink() and
               filecmp.cmp(source / src, WRAPPER.parent / dst, shallow=False) for src, dst in files)


def preflight_profile(profile, *, offline=False):
    """Readiness only, before lifecycle mutation; never builds or runs inference."""
    if profile in LLAMA_PROFILES:
        LLAMA_PROFILES[profile].preflight(offline=offline)
        say(f'Exact {profile} runtime/data sizes checked; independent Hive permission still required.')
        return
    if profile == q4h.HIVE_PROFILE:
        q4h.preflight(offline=offline)
        say('Qwen4 isolated native1M Q8/BF16 readiness passed; exact permission still required.')
        return
    if profile == v3166.HIVE_PROFILE:
        if not offline:
            v3166.authorize_activation()
        state = str(v3166.state_root())
        runuser = shutil.which('runuser', path='/usr/sbin:/usr/bin:/sbin:/bin')
        if runuser is None:
            raise SafetyError('runuser unavailable; .66 readiness refused')
        args = [runuser, '-u', 'user', '--', '/usr/bin/env', '-i',
                'HOME=/home/user', 'USER=user', 'LOGNAME=user', 'PATH=/usr/bin:/bin',
                'PYTHONDONTWRITEBYTECODE=1', 'SETUPTOOLS_USE_DISTUTILS=stdlib',
                f'PYTHONPYCACHEPREFIX={state}/pycache', f'STRATA_STATE_ROOT={state}',
                'STRATA_DATA_ROOT=/home/user/.local/share/localllm-strata',
                v3166.TRIAL_ENV + '=1', 'STRATA_RUNTIME=0.1.66', 'STRATA_PARALLEL=2', 'STRATA_BATCH_GROUPS=2',
                'STRATA_HOST=0.0.0.0', 'STRATA_PORT=8080',
                str(SCRIPT_ROOT / 'v0166_strata_launcher.py'), '--check-ready', '--profile', v3166.PROFILE,
                '--runtime', '0.1.66', '--parallel', '2', '--batch-groups', '2']
        result = subprocess.run(args, capture_output=True, text=True, timeout=600)
        lines = [line for line in result.stdout.splitlines() if line.startswith(('READY CONFIG:', 'TRIAL CONFIG:'))]
        if result.returncode or lines != [v3166.READY]:
            raise SafetyError('Strata .66 exact runtime/data/config/2/2/8 readiness failed; no lifecycle action')
        say('Strata .66 isolated readiness passed; exact independent permission still mandatory.')
        return
    if profile == v3159_tuned.HIVE_PROFILE:
        if not offline:
            v3159_tuned.authorize_activation()
        state = str(v3159_tuned.state_root())
        runuser = shutil.which('runuser', path='/usr/sbin:/usr/bin:/sbin:/bin')
        if runuser is None:
            raise SafetyError('runuser unavailable; tuned readiness refused')
        args = [runuser, '-u', 'user', '--', '/usr/bin/env', '-i',
                'HOME=/home/user', 'USER=user', 'LOGNAME=user', 'PATH=/usr/local/cuda-12.9/bin:/usr/bin:/bin',
                'PYTHONDONTWRITEBYTECODE=1', 'SETUPTOOLS_USE_DISTUTILS=stdlib',
                f'PYTHONPYCACHEPREFIX={state}/pycache', f'STRATA_STATE_ROOT={state}',
                'STRATA_DATA_ROOT=/home/user/.local/share/localllm-strata',
                v3159_tuned.TRIAL_ENV + '=1', 'STRATA_RUNTIME=0.1.59', 'STRATA_PARALLEL=2', 'STRATA_BATCH_GROUPS=2',
                'STRATA_HOST=0.0.0.0', 'STRATA_PORT=8080',
                str(SCRIPT_ROOT / 'v0159_tuned_strata_launcher.py'), '--check-ready', '--profile', v3159_tuned.PROFILE,
                '--runtime', '0.1.59', '--parallel', '2', '--batch-groups', '2']
        result = subprocess.run(args, capture_output=True, text=True, timeout=600)
        lines = [line for line in result.stdout.splitlines() if line.startswith(('OFFLINE CONFIG:', 'READY CONFIG:', 'TRIAL CONFIG:'))]
        if result.returncode or lines != [v3159_tuned.READY]:
            raise SafetyError('Tuned exact recipe/data/runtime/2/2/8 readiness failed; no lifecycle action')
        say('Tuned immutable recipe/runtime/features checked; bounded qualification, separate exact permission still mandatory.')
        return
    if profile == v3159.HIVE_PROFILE:
        if not offline:
            v3159.authorize_activation()
        state = '/home/user/.local/state/locallm-strata/' + v3159.STATE_NAME
        runuser = shutil.which('runuser', path='/usr/sbin:/usr/bin:/sbin:/bin')
        if runuser is None:
            raise SafetyError('runuser unavailable; .59 offline readiness refused')
        args = [runuser, '-u', 'user', '--', '/usr/bin/env', '-i',
                'HOME=/home/user', 'USER=user', 'LOGNAME=user', 'PATH=/usr/local/bin:/usr/bin:/bin',
                'PYTHONDONTWRITEBYTECODE=1', 'SETUPTOOLS_USE_DISTUTILS=stdlib',
                f'PYTHONPYCACHEPREFIX={state}/pycache', f'STRATA_STATE_ROOT={state}',
                'STRATA_DATA_ROOT=/home/user/.local/share/localllm-strata',
                v3159.TRIAL_ENV + '=1', 'STRATA_RUNTIME=0.1.59', 'STRATA_PARALLEL=2', 'STRATA_BATCH_GROUPS=2',
                'STRATA_HOST=0.0.0.0', 'STRATA_PORT=8080',
                '/home/user/LocalLLM/v1strata.sh', '--check-ready', '--profile', v3159.PROFILE,
                '--runtime', '0.1.59', '--parallel', '2', '--batch-groups', '2']
        result = subprocess.run(args, capture_output=True, text=True, timeout=600)
        lines = [line for line in result.stdout.splitlines() if line.startswith(('OFFLINE CONFIG:', 'READY CONFIG:', 'TRIAL CONFIG:'))]
        if result.returncode or lines != [v3159.READY]:
            raise SafetyError('Strata .59 exact OFFLINE-only readiness failed; no lifecycle action')
        say('Strata .59 offline data/runtime/config checked; activation remains LOCKED; no GPU serving claim.')
        return
    if profile == 'swift15u-q8':
        runuser=shutil.which('runuser',path='/usr/sbin:/usr/bin:/sbin:/bin')
        if not runuser:raise SafetyError('runuser unavailable for Swift data readiness')
        run([runuser,'-u','user','--','/usr/bin/env','-i','HOME=/home/user','USER=user','LOGNAME=user',
             'PATH=/usr/bin:/bin','PYTHONDONTWRITEBYTECODE=1','QWEN38_OWNER_USER=user',
             '/usr/bin/python3','-c','import sys;sys.path.insert(0,"/home/user/LocalLLM");from localllm.models.swift import swift15_assets as A;A.ready();print("Swift shared immutable data metadata ready; no inference")'])
        return
    if profile == v31.HIVE_PROFILE:
        state = '/home/user/.local/state/locallm-strata/' + v31.STATE_NAME
        runuser = shutil.which('runuser', path='/usr/sbin:/usr/bin:/sbin:/bin')
        if runuser is None:
            raise SafetyError('runuser unavailable; V3.1 readiness failed before any pause')
        command = [runuser, '-u', 'user', '--', '/usr/bin/env', '-i',
                   'HOME=/home/user', 'USER=user', 'LOGNAME=user',
                   'PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:/usr/bin:/bin',
                   'PYTHONDONTWRITEBYTECODE=1', 'SETUPTOOLS_USE_DISTUTILS=stdlib',
                   f'PYTHONPYCACHEPREFIX={state}/pycache', f'STRATA_STATE_ROOT={state}',
                   'STRATA_DATA_ROOT=/home/user/.local/share/localllm-strata',
                   v31.TRIAL_ENV + '=1', 'STRATA_RUNTIME=0.1.46',
                   'STRATA_HOST=0.0.0.0', 'STRATA_PORT=8080', 'STRATA_PARALLEL=2', 'STRATA_BATCH_GROUPS=2',
                   '/home/user/LocalLLM/v1strata.sh', '--check-ready', '--profile', v31.PROFILE,
                   '--runtime', '0.1.46', '--parallel', '2', '--batch-groups', '2']
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        lines = [line for line in result.stdout.splitlines() if line.startswith(('READY CONFIG:', 'TRIAL CONFIG:'))]
        if result.returncode or lines != [v31.READY]:
            raise SafetyError('V3.1 exact native262K/Q8/projection/2-slot readiness failed before any pause')
        say('V3.1 IQ4_XS exact isolated readiness passed; bounded functional trial, not qualification.')
        return
    if profile == sc117_two.HIVE_PROFILE:
        state = '/home/user/.local/state/locallm-strata/' + sc117_two.STATE_NAME
        runuser = shutil.which('runuser', path='/usr/sbin:/usr/bin:/sbin:/bin')
        if runuser is None:
            raise SafetyError('runuser is unavailable; two-slot readiness failed before pause')
        command = [runuser, '-u', 'user', '--', '/usr/bin/env', '-i',
                   'HOME=/home/user', 'USER=user', 'LOGNAME=user',
                   'PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:/usr/bin:/bin',
                   'PYTHONDONTWRITEBYTECODE=1', 'SETUPTOOLS_USE_DISTUTILS=stdlib',
                   f'PYTHONPYCACHEPREFIX={state}/pycache', f'STRATA_STATE_ROOT={state}',
                   'STRATA_DATA_ROOT=/home/user/.local/share/localllm-strata',
                   'STRATA_SC117_IQ3S_TRIAL=1', 'STRATA_RUNTIME=0.1.46',
                   'STRATA_HOST=0.0.0.0', 'STRATA_PORT=8080', 'STRATA_PARALLEL=2', 'STRATA_BATCH_GROUPS=2',
                   '/home/user/LocalLLM/v1strata.sh', '--check-ready', '--profile', sc117_two.PROFILE,
                   '--runtime', '0.1.46', '--parallel', '2', '--batch-groups', '2']
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        lines = [line for line in result.stdout.splitlines() if line.startswith(('READY CONFIG:', 'TRIAL CONFIG:'))]
        if result.returncode or lines != [sc117_two.READY]:
            raise SafetyError('SC117 two-slot exact isolated readiness failed before any pause')
        say('SC117 Q8 two-slot preset readiness passed; bounded .46 throughput evidence, not qualification.')
        return
    if profile in ple_q8_assets.HIVE_PROFILES:
        from localllm.models.swift.heretic_profile import READY
        base = ple_q8_assets.HIVE_PROFILES[profile]
        state = '/home/user/.local/state/locallm-strata/' + ple_q8_assets.STATES[base]
        runuser = shutil.which('runuser', path='/usr/sbin:/usr/bin:/sbin:/bin')
        if runuser is None:
            raise SafetyError('runuser is unavailable; Q8_0 PLE preflight failed before pause')
        command = [runuser, '-u', 'user', '--', '/usr/bin/env', '-i',
                   'HOME=/home/user', 'USER=user', 'LOGNAME=user',
                   'PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:/usr/bin:/bin',
                   'PYTHONDONTWRITEBYTECODE=1', 'SETUPTOOLS_USE_DISTUTILS=stdlib',
                   f'PYTHONPYCACHEPREFIX={state}/pycache', f'STRATA_STATE_ROOT={state}',
                   'STRATA_DATA_ROOT=/home/user/.local/share/localllm-strata',
                   'STRATA_RUNTIME=0.1.46', 'STRATA_HOST=0.0.0.0', 'STRATA_PORT=8080',
                   'STRATA_PARALLEL=1', 'STRATA_BATCH_GROUPS=1']
        if base != HERETIC_PROFILE:
            command.append('STRATA_SC117_IQ3S_TRIAL=1')
        command += ['/home/user/LocalLLM/v1strata.sh', '--check-ready', '--profile', base,
                    '--runtime', '0.1.46', '--parallel', '1', '--batch-groups', '1', '--ple-q8']
        expected = (READY if base == HERETIC_PROFILE else SC117_V0146_READINESS) + ple_q8_assets.READY_SUFFIX
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.SubprocessError) as exc:
            raise SafetyError('Q8_0 PLE readiness failed before any pause') from exc
        lines = [line for line in result.stdout.splitlines() if line.startswith(('READY CONFIG:', 'TRIAL CONFIG:'))]
        if result.returncode or lines != [expected]:
            raise SafetyError('Q8_0 PLE exact isolated readiness failed before any pause')
        say('Q8_0 PLE data/config readiness passed; bounded live smoke recorded; matched quality/speed A/B remains pending.')
        return
    if profile == HERETIC_PROFILE:
        from localllm.models.swift.heretic_profile import READY
        runuser=shutil.which('runuser',path='/usr/sbin:/usr/bin:/sbin:/bin')
        if runuser is None:raise SafetyError('runuser is unavailable; Heretic preflight failed before pause')
        command=[runuser,'-u','user','--','/usr/bin/env','-i','HOME=/home/user','USER=user','LOGNAME=user',
                 'PATH=/usr/local/bin:/usr/bin:/bin','PYTHONDONTWRITEBYTECODE=1','SETUPTOOLS_USE_DISTUTILS=stdlib',
                 'STRATA_STATE_ROOT=/home/user/.local/state/locallm-strata/swift15-heretic-re',
                 '/home/user/LocalLLM/v1strata.sh','--check-ready','--profile',profile,
                 '--runtime','0.1.46','--parallel','1','--batch-groups','1']
        result=subprocess.run(command,capture_output=True,text=True,timeout=600)
        if result.returncode or [line for line in result.stdout.splitlines() if line.startswith('READY CONFIG:')]!=[READY]:
            raise SafetyError('Heretic exact context/vision/cache readiness failed before any pause')
        say('Heretic exact readiness passed before service/miner pause.');return
    if profile == DEEPSEEK_PROFILE:
        from localllm.models.deepseek.deepseek41_profile import READY
        runuser = shutil.which('runuser', path='/usr/sbin:/usr/bin:/sbin:/bin')
        if runuser is None:
            raise SafetyError('runuser is unavailable; DeepSeek readiness failed before service pause')
        command = [runuser, '-u', 'user', '--', '/usr/bin/env', '-i',
                   'HOME=/home/user', 'USER=user', 'LOGNAME=user', 'PATH=/usr/local/bin:/usr/bin:/bin',
                   'PYTHONDONTWRITEBYTECODE=1', 'STRATA_HOST=0.0.0.0', 'STRATA_PORT=8080',
                   'STRATA_STATE_ROOT=/home/user/.local/state/locallm-strata/deepseek41-abiray',
                   '/home/user/LocalLLM/v1strata.sh', '--check-ready', '--profile', profile,
                   '--runtime', '0.1.51', '--parallel', '1', '--batch-groups', '1']
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.SubprocessError) as exc:
            raise SafetyError('DeepSeek readiness failed before any service/miner pause') from exc
        if result.returncode or [line for line in result.stdout.splitlines() if line.startswith('READY CONFIG:')] != [READY]:
            raise SafetyError('DeepSeek exact native-context/vision readiness failed before any service/miner pause')
        say('DeepSeek exact readiness passed before service/miner pause.')
        return
    if profile != SC117_V0146_PROFILE:
        return
    # util-linux installs runuser under sbin on HiveOS/Ubuntu. Search only
    # trusted system directories, never an inherited/user-writable PATH.
    runuser = shutil.which('runuser', path='/usr/sbin:/usr/bin:/sbin:/bin')
    if runuser is None:
        raise SafetyError('runuser is unavailable in trusted system paths; no service/miner pause was started')
    trial_state = '/home/user/.local/state/locallm-strata/sc117-iq3s-trial'
    command = [
        runuser, '-u', 'user', '--', '/usr/bin/env', '-i',
        'HOME=/home/user', 'USER=user', 'LOGNAME=user',
        'PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:/usr/bin:/bin',
        'PYTHONDONTWRITEBYTECODE=1', f'PYTHONPYCACHEPREFIX={trial_state}/pycache',
        'SETUPTOOLS_USE_DISTUTILS=stdlib', 'STRATA_SC117_IQ3S_TRIAL=1',
        'STRATA_DATA_ROOT=/home/user/.local/share/localllm-strata', f'STRATA_STATE_ROOT={trial_state}',
        'STRATA_RUNTIME=0.1.46', 'STRATA_PARALLEL=1', 'STRATA_BATCH_GROUPS=1',
        'STRATA_PORT=8080', 'STRATA_HOST=0.0.0.0',
        '/home/user/LocalLLM/v1strata.sh', '--check-ready', '--profile', 'iq3_s-sc117-abliterated',
        '--runtime', '0.1.46', '--parallel', '1', '--batch-groups', '1',
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        raise SafetyError(f'SC117 .46 readiness failed before any service/miner pause: {exc}') from exc
    lines = [line for line in result.stdout.splitlines() if line.startswith('TRIAL CONFIG:')]
    if (result.returncode or lines != [SC117_V0146_READINESS] or 'READY CONFIG:' in result.stdout):
        raise SafetyError('SC117 .46 exact unqualified readiness failed before any service/miner pause')
    say('SC117 .46 exact unqualified readiness passed; no service/miner state has changed.')


def miner_command(*args, guarded=False):
    if not guarded:
        return [hosting.MINER, *args]
    from localllm.qwen4.qualify_qwen4_heretic import HIVE_ENV_PATHS
    return ['/usr/bin/env', '-i', 'HOME=/home/user', 'USER=root', 'LOGNAME=root',
            'PATH=/hive/bin:/hive/sbin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
            *[f'{k}={v}' for k,v in HIVE_ENV_PATHS.items()], hosting.MINER, *args]


def llama_owned_idle(source, wrappers):
    """Proof for the current service before either side of a sealed llama.cpp handoff."""
    from localllm.hive import llama_supervisor as N
    from localllm.qwen4 import qualify_qwen4_heretic as Q
    from localllm.qwen4.qwen4_release_compare import stock_screen
    stock_screen(wrappers)
    if not wrappers:
        if llm_processes() or hosting.gpu_jobs() or hosting.active_api_connections(8080):
            raise SafetyError('Unowned work remains; no llama.cpp handoff')
        return None
    if llama_handoff(None, source):
        policy = LLAMA_PROFILES[Path(source).name]
        p, endpoint = N.hive_identity(policy)
        N.ready(policy, p, endpoint)
        N.gpu_owner(p, all_cards=True)
        N.idle(endpoint)
    elif source in ('profiles/' + q4h.HIVE_PROFILE, 'profiles/' + v3166.HIVE_PROFILE):
        if source == 'profiles/' + q4h.HIVE_PROFILE:
            grant = q4h.authorize_activation()
            st = Q.state(q4h.case_state(grant['case'], False))
            if not st or grant['phase'] != 'normal-hive' or st.get('recipe') != grant['case'] or st.get('port') != 8080:
                raise SafetyError('Exact normal Qwen4 baseline unavailable')
        else:
            st = Q.baseline_state()
            if not st or st.get('profile') != v3166.PROFILE or st.get('port') != 8080:
                raise SafetyError('Exact normal .66 baseline unavailable')
        p = Q.token_proof(st, wrappers)
        Q.naturally_idle()
    else:
        raise SafetyError('Unsupported llama.cpp handoff source; leave it untouched')
    if not same_process(p, proc(p['pid'])):
        raise SafetyError('Current process changed while checking idle; no stop')
    return p


def switch_profile(profile):
    if profile not in PROFILES + PREPARED_PROFILES or profile in RETIRED_MENU_PROFILES:
        raise SafetyError('Unknown or retired Hive profile; nothing was stopped')
    if profile in PREPARED_PROFILES:
        prepared_profile_module(profile).authorize_activation()  # Before ownership inspection, journal, service, stop marker or selection.
    source = os.readlink(CURRENT)
    qwen4_switch = profile == q4h.HIVE_PROFILE or source == 'profiles/' + q4h.HIVE_PROFILE
    guarded = llama_handoff(profile, source)
    strict = qwen4_switch or guarded
    if strict:
        from localllm.strata import strata_v0213_activation as activation
        activation.hardware()
        if not package_current(profile) or (guarded and not package_current(Path(source).name)):
            raise SafetyError('Install the exact inactive model/rollback bundles before switching; nothing was stopped')
        if guarded and hosting.service_state() != 'active':
            raise SafetyError('Admission is not active; no llama.cpp switch')
        if hosting.active_api_connections(8080):
            raise SafetyError('An active session still uses the Hive API; no switch performed')
    if JOURNAL.exists() or JOURNAL.is_symlink():
        raise SafetyError(f'An earlier switch needs recovery: {recovery_command()}')
    inspection = {'allow_fallback_miner': True} if profile in (DEEPSEEK_PROFILE, HERETIC_PROFILE, 'swift15-heretic-re-ple-q8') else {}
    wrappers = inspect_owned_workload(**inspection)
    fallback = verified_fallback_miner_jobs(hosting.gpu_jobs()) if inspection and not wrappers else []
    preflight_profile(profile)
    if not fallback and os.readlink(CURRENT) == f'profiles/{profile}':
        if package_current(profile):
            say(f'{profile} is already selected; no stop/reload is needed.')
        else:
            say(f'{profile} is already selected; package/menu metadata differs, but the running server is left alone. '
                'Use the no-stop inactive publisher for menu updates; active bundle changes need separate explicit maintenance.')
        return
    if hosting.STOP.is_symlink() or (guarded and hosting.STOP.exists()):
        raise SafetyError('Hive stop marker exists or is unsafe; nothing was stopped')
    if strict:
        activation.hardware()
        docker_empty()
        if hosting.active_api_connections(8080):
            raise SafetyError('An API connection appeared during readiness; no switch performed')
    owner = llama_owned_idle(source, wrappers) if guarded else None
    previous = {'version': 1, 'osn_was_active': hosting.service_state() == 'active',
                'miner_was_running': bool(wrappers or fallback), 'stop_was_present': hosting.STOP.exists(),
                'stop_value': hosting.STOP.read_text() if hosting.STOP.exists() else '',
                'target': profile, 'previous_selection': os.readlink(CURRENT), 'stage': 'prepared',
                'owned_teardown': capture_owned_teardown(wrappers, fallback)}
    write_journal(previous)
    try:
        # Retained routes are renter-first: admission remains running. The
        # serialized reservation/stop marker and repeated rental checks protect
        # selection; a new rental blocks the switch, never gets stopped for it.
        say('Keeping OctaSpace admission running; renters always take priority.')
        remaining = inspect_owned_workload(**inspection)
        remaining_fallback = verified_fallback_miner_jobs(hosting.gpu_jobs()) if fallback else []
        if remaining_fallback and any(not any(same_process(job, original) for original in fallback) for job in remaining_fallback):
            raise SafetyError('A different fallback miner appeared; nothing else will be stopped')
        if guarded:
            fresh = llama_owned_idle(source, remaining)
            if (os.readlink(CURRENT) != source or hosting.service_state() != 'active' or
                    (owner is not None or fresh is not None) and not same_process(owner, fresh)):
                raise SafetyError('llama.cpp handoff identity or admission changed; no stop')
        if remaining or remaining_fallback:
            say('Stopping only the verified Hive-owned workload through miner stop...')
            try:
                run(miner_command('stop', '60', guarded=guarded), timeout=90)
            except SafetyError:
                # OctaSpace may finish stopping its screen between our identity
                # snapshot and miner stop. Accept only a fully verified idle host.
                hosting.wait_idle(timeout=75)
                wait_owned_teardown(previous['owned_teardown'])
                if inspect_owned_workload() or llm_processes():
                    raise
                say('Hive already stopped while OctaSpace was pausing; verified idle.')
        # miner stop consumes MINER_STOP. Keep it asserted throughout slow asset
        # readiness/pointer changes; never leave a race for the auto-restarter.
        if guarded:
            fd = os.open(hosting.STOP, os.O_WRONLY | os.O_EXCL | os.O_CREAT | os.O_NOFOLLOW, 0o644)
            with os.fdopen(fd, 'w') as marker:
                marker.write('1\n')
            previous['nemo_marker'] = llama_marker()  # Keep the version-1 journal key.
            write_journal(previous)
        else:
            hosting.STOP.write_text('1\n')
        hosting.wait_idle(timeout=75)
        wait_owned_teardown(previous['owned_teardown'])
        if owned_wrappers() or llm_processes():
            raise SafetyError('A launcher remains/appeared after Hive stop; profile unchanged')
        docker_empty()
        if guarded and (os.readlink(CURRENT) != source or hosting.service_state() != 'active'):
            raise SafetyError('llama.cpp selection or admission changed during drain; no pointer change')
        previous['stage'] = 'selecting'
        write_journal(previous)
        say(f'Selecting {profile}; asset checks may take a minute. The old miner stays stopped.')
        run([str(SCRIPT_ROOT / 'HostLLM.sh'), '--apply-hive-profile', profile], timeout=600)
        if os.readlink(CURRENT) != f'profiles/{profile}':
            raise SafetyError('Hive profile pointer did not match the requested model')
        previous['stage'] = 'selected'
        write_journal(previous)
    finally:
        try:
            restore(previous)
        except BaseException as error:
            say(f'Restoration waits for safe recovery: {error}. Run {recovery_command()}')
            raise
    say(f'Selected {profile}. Previous miner/OctaSpace running state restored; no manual stop race.')


def stop_owned_v31(profile=v31.HIVE_PROFILE):
    """Explicit menu stop of an exact verified Hive V3.1 variant, never manual/replacement work."""
    if profile not in (v31.HIVE_PROFILE, *PREPARED_PROFILES):
        raise SafetyError('Unknown owned-stop variant')
    if JOURNAL.exists() or JOURNAL.is_symlink() or os.readlink(CURRENT) != 'profiles/' + profile:
        raise SafetyError('V3.1 owned-stop selection/journal mismatch; nothing stopped')
    wrappers = inspect_owned_workload()
    if not wrappers:
        say('No Hive-owned V3.1 supervisor to stop.')
        return
    guarded = profile in LLAMA_PROFILES
    if guarded:
        from localllm.strata.strata_v0213_activation import hardware
        hardware()
        if not package_current(profile) or hosting.service_state() != 'active' or hosting.STOP.exists() or hosting.STOP.is_symlink():
            raise SafetyError('Unexpected package, admission or stop marker; no llama.cpp stop')
        owner = llama_owned_idle('profiles/' + profile, wrappers)
    records = capture_owned_teardown(wrappers, [])
    docker_empty()
    if guarded:
        fresh = llama_owned_idle('profiles/' + profile, inspect_owned_workload())
        if not same_process(owner, fresh) or os.readlink(CURRENT) != 'profiles/' + profile:
            raise SafetyError('llama.cpp ownership changed; nothing stopped')
    run(miner_command('stop', '60', guarded=guarded), timeout=90)
    if guarded:
        with hosting.STOP.open('x') as marker:
            marker.write('1\n')
    else:
        hosting.STOP.write_text('1\n')
    wait_owned_teardown(records, timeout=120)
    hosting.wait_idle(timeout=90)
    if owned_wrappers() or llm_processes():
        raise SafetyError('Owned stop did not fully drain; no replacement was signalled')
    say('Owned Hive miner stopped; admission and cloud configuration unchanged.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--profile', choices=tuple(p for p in PROFILES + PREPARED_PROFILES if p not in RETIRED_MENU_PROFILES))
    group.add_argument('--recover', action='store_true')
    group.add_argument('--stop-owned-v31', action='store_true')
    group.add_argument('--stop-owned-v3159', action='store_true')
    group.add_argument('--stop-owned-v3159-tuned', action='store_true')
    group.add_argument('--stop-owned-v3166', action='store_true')
    group.add_argument('--stop-owned-qwen4-heretic', action='store_true')
    group.add_argument('--stop-owned-nano95', action='store_true')
    group.add_argument('--stop-owned-glimmer', action='store_true')
    group.add_argument('--stop-owned-hy41', action='store_true')
    args = parser.parse_args()
    if os.geteuid() != 0:
        parser.error('run through HostLLM or sudo')
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt('profile switch interrupted')
    signal.signal(signal.SIGTERM, interrupted)
    try:
        if args.profile in PREPARED_PROFILES:
            prepared_profile_module(args.profile).authorize_activation()  # Correct variant's grant before any lock/mutation.
        with hosting.launch_reservation():
            if args.stop_owned_v31:
                stop_owned_v31()
            elif args.stop_owned_v3159:
                stop_owned_v31(v3159.HIVE_PROFILE)
            elif args.stop_owned_v3159_tuned:
                stop_owned_v31(v3159_tuned.HIVE_PROFILE)
            elif args.stop_owned_v3166:
                stop_owned_v31(v3166.HIVE_PROFILE)
            elif args.stop_owned_qwen4_heretic:
                stop_owned_v31(q4h.HIVE_PROFILE)
            elif args.stop_owned_nano95:
                stop_owned_v31(nano95.PROFILE)
            elif args.stop_owned_glimmer:
                stop_owned_v31(glimmer.PROFILE)
            elif args.stop_owned_hy41:
                stop_owned_v31(hy41.PROFILE)
            elif args.recover:
                restore(read_journal())
                say('Previous miner/OctaSpace state restored.')
            else:
                switch_profile(args.profile)
    except (SafetyError, OSError, ValueError, subprocess.SubprocessError, KeyboardInterrupt) as error:
        say(f'ERROR: {error}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
