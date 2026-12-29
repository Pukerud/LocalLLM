"""Fixed GSQ-RCO + GCSA Hive entry. Never stops or restarts Hive or OctaSpace."""
import os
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


def dispatch():
    if any(present(p) for p in (profile.APPROVAL, profile.TRIAL_APPROVAL, profile.STATE / 'server.json')):
        return
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as channel:
        channel.settimeout(1)
        try:
            channel.connect(ADDRESS)
        except ConnectionRefusedError:
            return  # ordinary locked profile, not a request for Strata
        profile.need(peer(channel)['cmd'] == ADMIN and os.getuid() == os.geteuid() == 0, 'No trial controller')
        channel.set_inheritable(True)
        env = dict(HOME='/home/user', USER='root', LOGNAME='root', PATH='/usr/sbin:/usr/bin:/sbin:/bin',
                   CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void', LC_ALL='C')
        os.execve(PYTHON, [*WORKER, str(channel.fileno())], env)


if __name__ == '__main__':
    dispatch()
    main(profile)
