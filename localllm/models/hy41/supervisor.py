"""Fixed GSQ-RCO + GCSA Hive entry. Never stops or restarts Hive or OctaSpace."""
import os
from pathlib import Path
import socket
import struct

from localllm.core import engine_safety as E
from localllm.hive.llama_supervisor import present
from localllm.models.hy41 import profile

# Retain the trial identities for conflict detection and offline protocol tests.
# This entry never connects to a trial administrator or selects llama.cpp.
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


# Normal route for this release only. Still require the separate sealed
# permission and an unclaimed genuine RUN. Never replay a trial grant.
TRIAL_ONLY = False
BASE = Path('/var/lib/localllm-hy41-strata-trial')
ASYNC = BASE.with_name(BASE.name + '-1f1905f4')
REVIEW = BASE.with_name(BASE.name + '-199b3749')
COMBINED = BASE.with_name(BASE.name + '-d412d005')  # retained, never a launch target
NATIVE_TRIAL = BASE.with_name(BASE.name + '-da6b2001')  # likewise, no authority here
STRATA_APPROVAL = REVIEW / 'normal-hive.json'
OTHER_RECORDS = tuple(folder / name for folder in (BASE, ASYNC, COMBINED, NATIVE_TRIAL)
                      for name in ('normal-hive.json', 'hive-commissioning.json'))
TRIAL_RECORD = REVIEW / 'hive-commissioning.json'
SERVICE = [*ISOLATED, '-c', "import sys;sys.path.insert(0,'/home/user/LocalLLM/scripts/hy41-strata');"
           'from hive_service import entry;entry()']


def dispatch():
    profile.need(not any(present(p) for p in (*OTHER_RECORDS, TRIAL_RECORD)), 'Conflicting GSQ release')
    llama = any(present(p) for p in (profile.APPROVAL, profile.TRIAL_APPROVAL, profile.STATE / 'server.json'))
    profile.need(not TRIAL_ONLY and not llama, 'Conflicting GSQ authority')
    if not present(STRATA_APPROVAL):
        return False
    profile.need(os.getuid() == os.geteuid() == 0, 'Wrong GSQ supervisor')
    env = dict(HOME='/home/user', USER='root', LOGNAME='root', PATH='/usr/sbin:/usr/bin:/sbin:/bin',
               CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void', LC_ALL='C')
    os.execve(PYTHON, SERVICE, env)  # validates the full normal contract before any launch
    raise E.SafetyError('Failed to enter GSQ service')


if __name__ == '__main__':
    if dispatch() is False:
        print('[llm-hosting] GSQ locked: no tuned normal approval', flush=True)
        raise SystemExit(1)
