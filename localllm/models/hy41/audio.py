"""Docker policy for the normal HY4 Strata route only. Never operate a container.

One operator-reviewed instance may coexist. It can see the GPUs, so this
is NOT a GPU-idle check. Keep the independent pre-release and live ownership
checks, and check GPU jobs even during the long UID1000 model audit.
"""
import hashlib
import json
import os
import re

from localllm.core import engine_safety as E, hosting_lifecycle as H
from localllm.hive.llama_files import need

# SHA256 of full Docker ID, TAB, State.StartedAt. No container name, short ID,
# mutable tag or replacement (including a manual restart) grants an exception.
INSTANCE = '7fd7dd896d554cb9b4999f09a9e380d39bad094f8ac0bca4bed133b4af4d5667'
EXPECTED = {
    '.Config.Image': 'octaspace/octa-ai-runner-audiocpp:latest',
    '.Image': 'sha256:e5066f0aa170763c7bfdb611bb495a90a59645f2eb4887eaa1949d022d123374',
    '.State.Status': 'running', '.State.Running': True, '.State.Paused': False,
    '.State.Restarting': False, '.State.Dead': False, '.State.OOMKilled': False,
    '.RestartCount': 0, '.HostConfig.RestartPolicy.Name': 'no',
    '.HostConfig.Privileged': False, '.HostConfig.Runtime': 'nvidia',
    '.HostConfig.Devices': None, '.HostConfig.DeviceRequests': [],
    '.HostConfig.DeviceCgroupRules': None, '.HostConfig.CapAdd': None,
    '.HostConfig.Memory': 4 << 30, '.HostConfig.NanoCpus': 4_000_000_000,
}
FORMAT = '{{.Id}}\t{{.State.StartedAt}}\t' + '\t'.join('{{json ' + k + '}}' for k in EXPECTED)
# Compare the literal projection: missing fields and JSON false vs 0 must fail.
FIELDS = '\t'.join(json.dumps(v) for v in EXPECTED.values()) + '\n'
PS = ('ps', '--no-trunc', '--format', '{{.ID}}')


def _docker(*args):
    prefix = [] if os.geteuid() == 0 else ['/usr/bin/sudo', '-n']
    try:
        return E.command_output([*prefix, '/usr/bin/docker', '--host=unix:///var/run/docker.sock', *args])
    except (E.SafetyError, UnicodeError):
        raise E.SafetyError('Local Docker inspection unavailable') from None


def docker_clear():
    rows = _docker(*PS)
    if rows == '':
        return
    need(re.fullmatch('[0-9a-f]{64}\n', rows), 'Docker workload/rental present')
    cid = rows[:-1]
    data = _docker('inspect', '--type=container', '--format', FORMAT, cid).split('\t', 2)
    need(len(data) == 3 and data[0] == cid and data[2] == FIELDS and
         hashlib.sha256((cid + '\t' + data[1]).encode()).hexdigest() == INSTANCE and
         _docker(*PS) == rows, 'Unreviewed or changed Docker workload')


def audit_gate():
    docker_clear()
    need(not H.STOP.exists() and not H.STOP.is_symlink() and H.RUN.is_file() and not H.RUN.is_symlink() and
         H.RUN.lstat().st_uid == 0 and H.service_state() == 'active' and not H.gpu_jobs(),
         'Hive, admission or GPU work changed during normal HY4 audit')
