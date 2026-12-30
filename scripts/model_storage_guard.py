#!/usr/bin/env python3
"""Read-only Hive administrator for HostLLM storage. Never fetch, hash or mutate model data here."""
from contextlib import ExitStack, contextmanager
import fcntl
import os
from pathlib import Path
import select
import stat
import subprocess
import sys
import time

if __name__ == '__main__':
    if os.getuid() != 0 or os.geteuid() != 0 or not sys.flags.isolated or not sys.flags.no_site:
        sys.exit('Storage guard requires isolated administrator inspection.')
    os.environ.clear()
    os.environ.update(PATH='/usr/sbin:/usr/bin:/sbin:/bin', HOME='/home/user', QWEN38_OWNER_USER='user',
                      HOSTLLM_STATE_ROOT='/home/user/.local/state/hostllm', LANG='C.UTF-8',
                      CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from localllm.core import engine_safety as safety, hosting_lifecycle as lifecycle
from localllm.hive import hive_profile_switch as switch, install_ple_q8_profiles as package
from localllm.hive import model_library as library, switch_status as status
from localllm.hive.install_retained_profiles import unused
from localllm.hive.llama_files import need
from localllm.strata.strata_v0213_activation import hardware


def absent(path):
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    return False


def inactive_markers():
    need(absent(lifecycle.RUN), 'Wait for an inactive Hive maintenance window.')
    try:
        stop = lifecycle.STOP.lstat()
    except FileNotFoundError:
        return None
    need(stat.S_ISREG(stop.st_mode) and stop.st_uid == 0 and stop.st_nlink == 1 and stop.st_size <= 4096,
         'Untrusted Hive stop marker.')
    return status.stamp(stop)


def idle():
    safety.docker_empty()
    need(lifecycle.service_state() == 'active', 'OctaSpace admission must stay active.')
    need(absent(lifecycle.ROOT / 'pause.json') and absent(switch.JOURNAL) and
         absent(Path('/run/hostllm-hy41-to-qwen4.pending')), 'Lease or switch in progress.')
    inactive_markers()
    need(not lifecycle.gpu_jobs(), 'GPU work present.')
    need(not safety.command_output(['ss', '-Htan', '( sport = :8080 or sport = :18080 )']).strip(),
         'Model listener or client present.')
    need(not switch.owned_wrappers() and not switch.llm_processes(), 'LLM or Hive wrapper present.')
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            try:
                args = (path / 'cmdline').read_bytes().split(b'\0')
            except (FileNotFoundError, ProcessLookupError):
                continue
            need(not {b'strata-hy4', b'hive_service.py', b'hive_trial.py'} & {os.path.basename(a) for a in args},
                 'Native or commissioning process present.')


def baseline(model, action, selected):
    need(selected in status.CHOICES and model.key in status.CHOICES and action in ('download', 'delete'),
         'Unrecognized selection or storage action.')
    need(action != 'download' or not model.manual, 'No automatic download for this model.')
    package.trusted_layout()
    need(switch.CURRENT.lstat().st_uid == 0 and os.readlink(switch.CURRENT) == 'profiles/' + selected,
         'Hive selection changed.')
    records = ()
    if action == 'delete':
        need(selected != model.key and any(a.removable for a in model.assets),
             'Selected model or no dedicated files.')
        records = library.deletion_records(model)
    idle()
    hardware()
    need(switch.package_current(selected), 'Hive package or flight sheet needs review.')
    stop = inactive_markers()
    active = package.active_snapshot()
    need(stop == inactive_markers(), 'Hive state changed during the package check.')
    return (active, status.stamp(switch.CURRENT.lstat()), stop, Path('/proc/sys/kernel/random/boot_id').read_bytes(), records)


@contextmanager
def reservation():
    """Use the two existing root-owned locks, in launch → selector order, only at commit."""
    with ExitStack() as stack:
        locks = []
        for path, mode in ((lifecycle.ROOT / 'lifecycle.lock', 0o644), (package.LOCK, 0o600)):
            parent = path.parent.lstat()
            need(path.resolve(strict=True) == path and stat.S_ISDIR(parent.st_mode) and not parent.st_uid and
                 not parent.st_mode & 0o022, 'Unsafe lock path.')
            fd = os.open(path, os.O_NOFOLLOW | os.O_RDONLY | os.O_NONBLOCK)
            stack.callback(os.close, fd)
            st = os.fstat(fd)
            need(stat.S_ISREG(st.st_mode) and not st.st_uid and st.st_nlink == 1 and
                 stat.S_IMODE(st.st_mode) == mode, 'Unsafe lifecycle or selector lock.')
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append((path, status.stamp(st)))
        yield locks


def request(seconds):
    need(select.select([sys.stdin], [], [], seconds)[0], 'Storage guard timed out.')
    return os.read(sys.stdin.fileno(), 1)


def serve(model, action, selected):
    before = baseline(model, action, selected)
    deadline = time.monotonic() + 6 * 3600
    print('OK', flush=True)
    while True:
        message = request(90)
        if not message:
            return
        need(time.monotonic() < deadline, 'Storage window expired.')
        if message == b'C':
            break
        need(message == b'?', 'Invalid guard request.')
        idle()
        need(status.stamp(switch.CURRENT.lstat()) == before[1], 'Selection changed during preparation.')
        print('OK', flush=True)
    with reservation() as locks:
        need(baseline(model, action, selected) == before, 'Worker changed; review files before continuing.')
        if action == 'delete':
            # Includes open descriptors, mappings and command lines, even for non-GPU readers.
            unused({asset.path.parent for asset in model.assets if asset.removable})
        idle()
        need(all(status.stamp(path.lstat()) == stamp for path, stamp in locks), 'Lock changed.')
        print('COMMIT', flush=True)
        # The owner performs only local name changes here, never input, network or bulk I/O.
        need(request(10) == b'.', 'Owner did not confirm completion; inspect storage.')


if __name__ == '__main__':
    try:
        key, action, selected = sys.argv[1:]
        serve({m.key: m for m in library.catalog()}[key], action, selected)
    except safety.SafetyError as exc:
        sys.exit(f'[Storage] {exc}')
    except (KeyError, ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f'[Storage] Cannot establish inactive worker and exclusive access ({type(exc).__name__}).')
