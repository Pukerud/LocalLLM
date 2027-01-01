"""Foreground, GET-only HostLLM switch feedback. Never take a lock or operate a miner."""
from contextlib import ExitStack
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
import json
import os
import re
import time

from localllm.core import engine_safety as E, hosting_lifecycle as H
from localllm.hive import ajax_assets as Ajax
from localllm.hive.hive_profile_switch import CURRENT, JOURNAL, LLAMA_PROFILES
from localllm.models.hy41 import profile as Hy41, supervisor as hy41_guard
from localllm.models.sc117 import sc117_q8_2slot_profile as SC117
from localllm.models.swift import swift15_assets as swift
from localllm.models.unsloth import unsloth_v31_v0166_profile as Unsloth
from localllm.qwen4 import qwen4_heretic_profile as Qwen4

SWIFT = 'swift15u-q8'
CHOICES = (SWIFT, Qwen4.HIVE_PROFILE, Unsloth.HIVE_PROFILE, SC117.HIVE_PROFILE, *LLAMA_PROFILES, Ajax.PROFILE)
LOCAL = ('127.0.0.1', 8080)


@dataclass(frozen=True)
class Target:
    profile: str
    model: str
    slots: int
    context: int
    version: str = ''
    endpoint: tuple = LOCAL


def hy41_strata():
    # An endpoint hint only. The privileged handoff must prove the actual grant and owner.
    path = hy41_guard.STRATA_APPROVAL
    return path.is_file() and not path.is_symlink()


def hy41_target():
    return Target(Hy41.PROFILE, Hy41.PROFILE, Hy41.SLOTS, Hy41.CTX, '0.1.97', Hy41.LAN)


def target(profile):
    if profile == Ajax.PROFILE:
        return Target(profile, profile, 1, Ajax.CTX, endpoint=Ajax.LAN)
    if profile == Hy41.PROFILE and hy41_strata():
        return hy41_target()
    if profile == Qwen4.HIVE_PROFILE:
        grant = Qwen4.authorize_activation()
        if grant['phase'] != 'normal-hive':
            raise E.SafetyError('Qwen4 is not approved for normal Hive serving')
        case = grant['case']
        return Target(profile, Qwen4.PROFILE, Qwen4.case_recipe(case)[0], Qwen4.CONTEXT,
                      Qwen4.case_runtime(case)[0])
    if profile == Unsloth.HIVE_PROFILE:
        return Target(profile, Unsloth.MODEL_ID, 2, Unsloth.CONTEXT, Unsloth.VERSION)
    if profile == SC117.HIVE_PROFILE:
        return Target(profile, SC117.MODEL_ID, 2, 262144, SC117.VERSION)
    if profile in LLAMA_PROFILES:
        policy = LLAMA_PROFILES[profile]
        return Target(profile, profile, policy.SLOTS, policy.slot_context(policy.LAN), endpoint=policy.LAN)
    if profile == SWIFT:
        # With --model and no explicit alias the retained server uses the full path as its ID.
        return Target(profile, str(swift.model()), 2, swift.CONTEXT)
    raise E.SafetyError('Unsupported Hive selection')


def get(endpoint, path):
    # No proxies, redirects, credentials, prompts or returned error bodies.
    connection = HTTPConnection(*endpoint, timeout=2)
    try:
        connection.request('GET', path, headers={'Connection': 'close'})
        response = connection.getresponse()
        if response.status == 503:
            return None
        if response.status != 200:
            raise E.SafetyError(f'{path} returned HTTP {response.status}')
        raw = response.read(262145)
        if len(raw) > 262144:
            raise E.SafetyError('Oversized API status')
        return raw.decode() if path == '/metrics' else json.loads(raw, object_pairs_hook=_unique_fields)
    except (ConnectionError, TimeoutError, HTTPException):
        return None
    finally:
        connection.close()


def ajax_router_ready(reply):
    return (reply.get('status') == 'ready' and reply.get('checkpoint') == str(Ajax.DATA / 'base') and
            'merged_adapter' in reply and reply['merged_adapter'] is None and
            isinstance(reply.get('adapters'), dict) and set(reply['adapters']) == {'ajax-router', 'ajax-think-router'})


def ajax_geometry(props, meta):
    contexts = (meta.get('n_ctx_train'), meta.get('n_ctx'), props['default_generation_settings'].get('n_ctx'))
    return (type(props.get('total_slots')) is int and props['total_slots'] == 1 and
            props['modalities']['vision'] is True and all(type(n) is int and n == Ajax.CTX for n in contexts))


def ready(want):
    if want.version:
        status = get(want.endpoint, '/v1/status')
        if status is None or status.get('loaded') is False:
            return False
        slots = status['concurrency']['serving']
        if (status.get('loaded') is not True or status.get('model') != want.model or
                status.get('engine') != want.version or status['context']['max_positions'] != want.context or
                type(slots) is not int or slots != want.slots):
            raise E.SafetyError('Strata model, engine, context or serving slots differ from the selection')
        return True
    health = get(want.endpoint, '/health')
    if health is None:
        return False
    models = get(want.endpoint, '/v1/models')
    props = get(want.endpoint, '/props')
    if models is None or props is None:
        return False
    if (health.get('status') != 'ok' or [m['id'] for m in models['data']] != [want.model] or
            props['total_slots'] != want.slots or props['default_generation_settings']['n_ctx'] != want.context):
        raise E.SafetyError('llama.cpp model, health, per-slot context or serving slots differ from the selection')
    if want.profile == Ajax.PROFILE:
        if not ajax_geometry(props, models['data'][0]['meta']):
            raise E.SafetyError('Ajax vision or native context mismatch')
        agent = get(Ajax.UI, '/api/auth/status')
        router = get(Ajax.ROUTER, '/health')
        if not agent or not router:
            return False
        if not (agent.get('configured') is True and agent.get('authenticated') is False and
                agent.get('signup_enabled') is False and ajax_router_ready(router)):
            raise E.SafetyError('Odysseus login or shared Ajax Router unavailable')
    return True


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise E.SafetyError('Ambiguous API metrics')
    return result


def hy41_idle(metrics):
    """Don't accept a zero headline counter while either slot or admission is active."""
    engine, live = metrics['engine'], metrics['live']
    slots = live.get('slots')
    return (engine.get('version') == '0.1.97' and type(engine.get('max_context')) is int and
            engine['max_context'] == Hy41.CTX and live.get('state') == 'idle' and
            type(live.get('parallel')) is int and live['parallel'] == Hy41.SLOTS and
            all(type(live.get(k)) is int and live[k] == 0 for k in ('waiting', 'admitting', 'outside_slots')) and
            type(slots) is list and len(slots) == Hy41.SLOTS and
            all(type(s) is dict and type(s.get('slot')) is int and s.get('state') == 'idle' for s in slots) and
            {s['slot'] for s in slots} == set(range(Hy41.SLOTS)))


def counts(raw, *, strata_model=None):
    if raw is None:
        return None
    if strata_model is not None:
        metrics = json.loads(raw, object_pairs_hook=_unique_fields)
        if metrics['engine']['model'] != strata_model:
            return None
        live = metrics['live']
        numbers = live.get('running'), live.get('queued')
        if numbers == (0, 0):
            if live.get('state', 'idle') != 'idle' or live.get('phase') is not None:
                return None
            if strata_model == Hy41.PROFILE and not hy41_idle(metrics):
                return None
        return numbers if all(type(n) is int and n >= 0 for n in numbers) else None
    values = [re.findall(rf'^llamacpp:requests_{key}[ \t]+([0-9]+)[ \t]*$', raw, re.M)
              for key in ('processing', 'deferred')]
    if all(len(row) == 1 for row in values):
        return tuple(int(row[0]) for row in values)


def stamp(info):
    return info.st_dev, info.st_ino, info.st_ctime_ns


def checkpoint(profile, *, hy41_normal=False):
    if hy41_normal:
        from localllm.models.hy41 import audio, profile as hy41
        if profile != hy41.PROFILE:
            raise E.SafetyError('Wrong profile for normal HY4 guard')
        audio.docker_clear()
    else:
        E.docker_empty()
    if H.service_state() != 'active':
        raise E.SafetyError('OctaSpace admission is not active')
    if H.read_lease() is not None or JOURNAL.exists() or JOURNAL.is_symlink():
        raise E.SafetyError('Manual session or switch journal present; check recovery status')
    if os.readlink(CURRENT) != 'profiles/' + profile:
        raise E.SafetyError('Hive selection changed; refresh the menu')
    if H.STOP.is_symlink() or H.RUN.is_symlink():
        raise E.SafetyError('Untrusted Hive marker')
    if H.STOP.exists() or not H.RUN.is_file():
        return None
    # A change of either marker during a wait cancels observation of this run.
    return stamp(CURRENT.lstat()), stamp(H.RUN.lstat())


def listener():
    """Catch a replaced listener during a drain, not proof of process ownership."""
    lines = E.command_output(['ss', '-Hltne', '( sport = :8080 )']).splitlines()
    if not lines:
        return None
    inodes = re.findall(r'\bino:(\d+)\b', lines[0])
    if len(lines) != 1 or len(inodes) != 1:
        raise E.SafetyError('Cannot identify a single API listener')
    return inodes[0]


def drained(want):
    if want.profile == Ajax.PROFILE and any(H.active_api_connections(port) for port in (7011, 18080, 8765)):
        return False
    if H.active_api_connections(8080):
        return False
    if not ready(want):
        raise E.SafetyError('Current API not ready; let startup finish before switching')
    if want.profile != SWIFT:  # the legacy Swift launcher has no /metrics endpoint
        active = counts(get(want.endpoint, '/metrics'), strata_model=want.model if want.version else None)
        if active is None:
            raise E.SafetyError('Cannot verify running and queued request counts')
        if any(active):
            return False
    return not H.active_api_connections(8080)


def watch(profile, *, draining=False):
    """Wait outside the launch reservation: the new server needs it to start."""
    start = time.monotonic()
    run = checkpoint(profile)
    if not draining:
        # miner start may return just before miner-run publishes MINER_RUN.
        while run is None and not H.STOP.exists() and time.monotonic() - start < 10:
            time.sleep(1)
            run = checkpoint(profile)
    if run is None:
        if not draining:
            raise E.SafetyError('Selected only. No Hive run detected; check the miner log if a start was expected.')
        if listener() or H.active_api_connections(8080):
            raise E.SafetyError('API present without a running Hive miner; nothing stopped')
        return
    # Pin the directory entries without following links or taking a lock. Inode
    # numbers can be reused within a single filesystem clock tick after unlink.
    with ExitStack() as hold:
        for path, expected in zip((CURRENT, H.RUN), run):
            fd = os.open(path, os.O_PATH | os.O_NOFOLLOW)
            hold.callback(os.close, fd)
            if stamp(os.fstat(fd)) != expected:
                raise E.SafetyError('Hive selection or run changed before waiting')
        _poll(target(profile), run, start, draining)


def _poll(want, run, start, draining):
    original = listener() if draining else None
    if draining and not original:
        raise E.SafetyError('Hive is marked running but the API is not listening; check startup first')
    # Ajax can spend 480s rehashing at low priority, then up to 180s per role.
    # This is only a GET-only display timeout; it cannot extend a commissioning permit.
    limit = 60 if draining else (1260 if want.profile == Ajax.PROFILE else 900)
    report = start
    while True:
        # This only avoids transient refusals. The privileged switch must always
        # perform its own fresh rental, ownership and idleness checks.
        done = drained(want) if draining else ready(want)
        if checkpoint(want.profile) != run or (draining and listener() != original):
            raise E.SafetyError('Hive stopped or restarted while waiting; refresh the menu')
        now = time.monotonic()
        if now - start >= limit:
            raise E.SafetyError('API still busy. Close clients and select again; no switch requested.' if draining else
                                'Selected but API not ready. Check the Hive miner log; no restart requested.')
        if done:
            if not draining:
                print(f'[Hive] API READY: {want.profile} / {want.slots} slots / {want.context:,} context per slot.', flush=True)
            return
        if now >= report:
            message = ('Waiting for API clients to finish; close idle connections. Ctrl+C cancels.' if draining else
                       'LOADING: waiting for validation and model startup. This can take several minutes.')
            print(f'[Hive] {int(now-start)}s/{limit}s  {message}', flush=True)
            report = now + 10
        time.sleep(2)
        if checkpoint(want.profile) != run:
            raise E.SafetyError('Hive stopped or restarted while waiting; refresh the menu')
