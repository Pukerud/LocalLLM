"""Read-only proofs for a locked GSQ selection under a RUNNING stock miner.

Recognize one ordinary backoff and the next child of that very same runner.
No miner commands, stop markers, HostLLM leases, writes or waiting for idle.
"""
import hashlib
import os
from pathlib import Path
import re
import stat
import subprocess
import time

import commission as m
from commission import E, H, L, Q, S, STATE, ENDPOINT, llama, need, seal
from localllm.hive import install_retained_profiles as installed
from localllm.models.hy41 import audio, supervisor as entry

TOOLS = {'miner': 'a10ed02ae90286c7783fafd51d654837c8fc1a7da245b37630ce0cb077a82eba',
         'miner-run': '174451099ade8d3a3b8aa05b15ee5c1640bfe68e0141791382d2d440ef71afc4'}


def children(proc):
    return list(map(int, Path('/proc/{0}/task/{0}/children'.format(proc['pid'])).read_text().split()))


def runner():
    result = subprocess.run(['/usr/bin/screen', '-ls', 'miner'], capture_output=True, text=True, timeout=4)
    rows = re.findall(r'^\s*(\d+)\.miner\s+[^\n]*\((?:Attached|Detached)\)\s*$', result.stdout, re.M)
    need(result.returncode == 0 and len(rows) == 1 and result.stdout.count('.miner') == 1, 'not one stock screen')
    screen = E.proc(int(rows[0]))
    need(screen and screen['uid'] == 0 and screen['exe'] == '/usr/bin/screen' and
         screen['cmd'] == ['SCREEN', '-dm', '-c', '/hive/etc/screenrc.miner', 'bash'] and
         screen['pgid'] == screen['sid'] == screen['pid'], 'wrong screen owner')
    direct = children(screen)
    need(len(direct) == 1, 'unexpected screen window')
    run = E.proc(direct[0])
    need(run and run['uid'] == 0 and run['exe'] == '/usr/bin/bash' and
         run['cmd'] == ['bash', '/hive/bin/miner-run', 'custom', '1'] and run['ppid'] == screen['pid'] and
         run['pgid'] == run['sid'] == run['pid'] and run['start_ticks'] >= screen['start_ticks'] and
         E.proc(screen['pid']) == screen and children(screen) == direct and E.proc(run['pid']) == run,
         'not the original exclusive stock custom runner')
    return screen, run


def chain(who, worker, *, normal=False):
    """Require the actual installed wrapper, not a Python process with a plausible name."""
    screen, run = who
    wrappers = S.owned_wrappers()
    need(len(wrappers) == 1 and m.stock_screen(wrappers) == screen, 'wrong stock screen or wrappers')
    wrapper, = wrappers.values()
    cmd = worker['cmd']
    allowed = cmd == entry.SERVICE if normal else (
        cmd[:-1] == entry.WORKER and cmd[-1].isdecimal() and int(cmd[-1]) >= 3)
    need(wrapper['exe'] == '/usr/bin/bash' and wrapper['cmd'] == ['bash', str(S.WRAPPER)] and
         worker['exe'] == entry.PYTHON and allowed and S.belongs_to_wrapper(worker, wrappers), 'wrong stock child')
    # The pinned miner-run:247 executes `( run_miner )`. This is a new
    # Bash birth with identical argv, not the screen's long-lived runner.
    sub = E.proc(wrapper['ppid'])
    need(sub and sub['pid'] != run['pid'] and sub['exe'] == run['exe'] and sub['cmd'] == run['cmd'],
         'missing stock run_miner subshell')
    for parent, child in ((run, sub), (sub, wrapper), (wrapper, worker)):
        need(child['uid'] == 0 and child['ppid'] == parent['pid'] and child['sid'] == parent['sid'] and
             child['pgid'] == parent['pgid'] and child['start_ticks'] >= parent['start_ticks'] and
             children(parent) == [child['pid']] and E.proc(child['pid']) == child and
             E.proc(parent['pid']) == parent, 'changed Hive ancestry')
    return sub, wrapper


def exclusive(*, normal=False):
    need(not (normal and entry.TRIAL_ONLY) and L.present(entry.STRATA_APPROVAL) is normal and H.ROOT == STATE and
         not any(L.present(f) for f in (STATE / 'pause.json', S.JOURNAL, H.STOP,
         *entry.OTHER_RECORDS, seal.AUTH, llama.APPROVAL, llama.TRIAL_APPROVAL, llama.STATE / 'server.json')),
         'conflicting permission, stop, receipt or lease')


def normal_health():
    # Keep the shared Qwen, switching and qualification gates strictly Docker-empty.
    need(not entry.TRIAL_ONLY, 'trial-only controller')
    Q.A.hardware()
    audio.docker_clear()
    need(not Q.STOP_REQUESTED, 'explicit cancellation')


def running(*, normal=False, pregrant=False):
    """Only a normal service or its separate pre-grant review can use the audio policy."""
    need(not (normal and pregrant), 'conflicting approval states')
    if normal or pregrant:
        normal_health()
    else:
        Q.health_gate()
    m.package.trusted_layout()
    exclusive(normal=normal)
    mark = m.W.checkpoint(llama.PROFILE, hy41_normal=normal or pregrant)
    need(mark and H.RUN.lstat().st_uid == 0 and S.package_current(llama.PROFILE) and
         S.CUR_MINER.is_file() and not S.CUR_MINER.is_symlink() and S.CUR_MINER.read_text().strip() == 'custom',
         'stock state changed')
    for name, digest in TOOLS.items():
        path = Path('/hive/bin') / name
        st = m.files.checked_file(path, 1000)
        need(stat.S_IMODE(st.st_mode) == 0o755 and m.c.sha(path) == digest, 'stock tools differ')
    lock = m.files.checked_file(Path('/run/llm-hosting-profile-menu.lock'), 0)
    need(stat.S_IMODE(lock.st_mode) == 0o600 and STATE.stat().st_uid == (STATE / 'lifecycle.lock').stat().st_uid == 0,
         'unsafe lifecycle or profile lock')
    m.empty_port(ENDPOINT[1] if normal else llama.LAN[1])
    return dict(runner=runner(), mark=mark, locks=(m.coordination(), lock.st_dev, lock.st_ino),
                boot=hashlib.sha256(seal.BOOT.read_bytes()).hexdigest(), package=installed.stable(),
                model=seal.model_stamp(), policies=m.inventory(m.policy_hashes()))


def snapshot(*, pregrant=False):
    """Bind all retained installations as well as the single executable candidate."""
    return dict(running(pregrant=pregrant), release=m.inventory(seal.release_stamp()),
                retained=seal.retained_stamp(installed=True), installations=seal.installation_ids(installed=True))


def empty(*, pregrant=False):
    exclusive()
    m.processes()
    m.empty_port(ENDPOINT[1])
    m.empty_port(llama.LAN[1])
    m.resources(startup=True)
    (audio.docker_clear if pregrant else E.docker_empty)()


def phase(proof, *, pregrant=False):
    """At most one sleep boundary; never wait for a renter, client or service to finish."""
    screen, run = proof['runner']
    limit = time.monotonic() + 4.5
    while time.monotonic() < limit:
        (audio.docker_clear if pregrant else E.docker_empty)()
        exclusive()
        need(E.proc(run['pid']) == run and E.proc(screen['pid']) == screen and
             m.W.stamp(H.RUN.lstat()) == proof['mark'][1], 'runner replaced')
        ids = children(run)
        child = E.proc(ids[0]) if len(ids) == 1 else None
        if child and child['exe'] == '/usr/bin/sleep' and child['cmd'] == ['sleep', '3']:
            need(child['uid'] == 0 and child['ppid'] == run['pid'] and child['sid'] == run['sid'] and
                 child['start_ticks'] >= run['start_ticks'], 'wrong backoff ancestry')
            if 0 <= time.clock_gettime(time.CLOCK_BOOTTIME) - child['start_ticks'] / os.sysconf('SC_CLK_TCK') < .5:
                break
        time.sleep(.075)
    else:
        raise E.SafetyError('no fresh stock backoff')
    empty(pregrant=pregrant)
    need(snapshot(pregrant=pregrant) == proof and not S.owned_wrappers() and children(run) == ids and E.proc(child['pid']) == child,
         'lost exclusive stock backoff')
