"""Fixed GSQ-RCO + GCSA Hive entry. Never stops or restarts Hive or OctaSpace."""
import os
from pathlib import Path
import socket
import struct

from localllm.core import engine_safety as E
from localllm.hive.llama_supervisor import main, present
from localllm.models.hy41 import profile

# No file, saved grant, user path or CLI switch can request this trial. Only
# the locked profile can rendezvous with a live, freshly verified administrator.
ADDRESS = b'\0localllm.hy41.gsq.hive-commission.v1'
PYTHON = '/usr/bin/python3.10'
ISOLATED = [PYTHON, '-ISBu', '-X', 'pycache_prefix=/dev/null']
ADMIN = [*ISOLATED, '-', 'hy41-hive-qualify']
WORKER = [*ISOLATED, '-c', "import sys;sys.path.insert(0,'/home/user/LocalLLM/scripts/hy41-strata');"
          'from hive_trial import entry;entry()']


def peer(channel):
    pid, uid, gid = struct.unpack('3i', channel.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    profile.need(uid == gid == 0 and pid > 1, 'No root commissioning peer')
    p = E.proc(pid)
    profile.need(p and p['uid'] == 0 and p['exe'] == PYTHON, 'Wrong commissioning peer executable')
    return p


# This controller can only rendezvous with a live, verified stock Hive operator.
TRIAL_ONLY = True
BASE = Path('/var/lib/localllm-hy41-strata-trial')
ASYNC = BASE.with_name(BASE.name + '-1f1905f4')
TUNED = BASE.with_name(BASE.name + '-199b3749')
COMBINED = BASE.with_name(BASE.name + '-d412d005')
REVIEW = BASE.with_name(BASE.name + '-da6b2001')
STRATA_APPROVAL = REVIEW / 'normal-hive.json'
OTHER_RECORDS = tuple(folder / name for folder in (BASE, ASYNC, TUNED, COMBINED)
                      for name in ('normal-hive.json', 'hive-commissioning.json'))
TRIAL_RECORD = REVIEW / 'hive-commissioning.json'
SERVICE = [*ISOLATED, '-c', "import sys;sys.path.insert(0,'/home/user/LocalLLM/scripts/hy41-strata');"
           'from hive_service import entry;entry()']


def dispatch():
    profile.need(not any(present(p) for p in (*OTHER_RECORDS, TRIAL_RECORD)), 'Conflicting GSQ release')
    llama = any(present(p) for p in (profile.APPROVAL, profile.TRIAL_APPROVAL, profile.STATE / 'server.json'))
    profile.need(not TRIAL_ONLY or not (llama or present(STRATA_APPROVAL)), 'Loopback review only')
    env = dict(HOME='/home/user', USER='root', LOGNAME='root', PATH='/usr/sbin:/usr/bin:/sbin:/bin',
               CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void', LC_ALL='C')
    if present(STRATA_APPROVAL):
        profile.need(not llama and os.getuid() == os.geteuid() == 0, 'Conflicting GSQ authority')
        os.execve(PYTHON, SERVICE, env)  # validates the full normal contract before any launch
        raise E.SafetyError('Failed to enter GSQ service')
    if llama:
        return
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
        channel.settimeout(1)
        try:
            channel.connect(ADDRESS)
        except ConnectionRefusedError:
            return False  # locked: do not try to read a missing llama.cpp approval
        profile.need(peer(channel)['cmd'] == ADMIN and os.getuid() == os.geteuid() == 0, 'No trial controller')
        channel.set_inheritable(True)
        os.execve(PYTHON, [*WORKER, str(channel.fileno())], env)


if __name__ == '__main__':
    if dispatch() is False:
        print('[llm-hosting] GSQ locked: no normal approval or live commissioning operator', flush=True)
        raise SystemExit(1)
    main(profile)
