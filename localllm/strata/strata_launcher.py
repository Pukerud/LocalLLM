#!/usr/bin/env python3
"""Prepared Strata model launcher. No downloads, updates, driver or service changes."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from localllm.core.engine_safety import (SafetyError, command_output, docker_empty, launch_gate, owner_home,
                           proc, same_process, signal_identity, strata_state)
from localllm.core.local_api_client import open_local_api
from localllm.core import hosting_lifecycle as host_lifecycle
from localllm.strata.prepare_strata import DIGESTS
from localllm.models.orca.orca_assets import MODEL_ID as ORCA_MODEL_ID, PROFILE as ORCA_PROFILE
from localllm.models.orca.orca_profile import configure_native_context, ready_orca
from localllm.models.orca.orca_q4ks_assets import (PROFILE as ORCA_Q4KS_PROFILE, MODEL_ID as ORCA_Q4KS_MODEL_ID,
                              SOURCE_COMMIT as ORCA_Q4KS_SOURCE_COMMIT,
                              RUNTIME_VERSION as ORCA_Q4KS_RUNTIME)
from localllm.models.orca.orca_q4ks_profile import (configure_native_context as configure_q4ks_native_context,
                               configure_q4ks_vision, profile_root as q4ks_profile_root,
                               ready_q4ks, record_32k_validation as record_q4ks_32k_validation,
                               rollback_q4ks_vision)
from localllm.models.orca import orca_q4ks_v0141_profile as q4ks_v0141
from localllm.models.orca import orca_q4ks_v01441_profile as q4ks_v01441
from localllm.models.sc117 import iq3_s_sc117_abliterated_assets as sc117_assets
from localllm.models.sc117 import iq3_s_sc117_abliterated_profile as sc117_profile
from localllm.models.sc117 import prepare_iq3_s_sc117_abliterated as prepare_sc117
from localllm.strata import strata_runtime as runtimes
from localllm.models.deepseek import deepseek41_profile as deepseek_profile
from localllm.models.swift import heretic_profile
from localllm.models.sc117 import sc117_q8_2slot_profile as sc117_two
from localllm.models.sc117 import ple_q8_profile
from localllm.models.unsloth import unsloth_v31_profile as v31
from localllm.models.unsloth import unsloth_v31_v0159_profile as v3159

SOURCE_COMMIT = '99f3dbd0b21d1401b3769e0c0d963913607f380b'
MODEL_REVISION = 'ed59f92082b1e93c0e96d60a8b11aab089b52f09'
MODEL = 'Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S'
Q4_V0145_READY_CONFIG = (
    'READY CONFIG: pinned Q4_K_S Strata 0.1.45; future profile context=262144; CPU vision; single-slot; '
    'prefill auto; split 14,24,36; trimmed stage weights; conversation cache=8192 MiB / 4 cache slots; '
    'pipeline-windows 2 omitted (decode gain unconfirmed).'
)
SC117_V0145_TRIAL_READY_CONFIG = (
    'TRIAL CONFIG: unqualified SC117 IQ3_S; Strata=0.1.45; trusted-LAN=0.0.0.0:8080 (unauthenticated); '
    'native 262144; INT8 KV (32768 resident); stock/non-abliterated MTP head; --spec=3; CPU vision; '
    'one serving slot/group; prefill=auto; split=14,24,36; trim-stage-weights; '
    'conversation cache=8192 MiB / 4 slots; pipeline-windows=2. This is not qualification.'
)
Q4_V0146_TEST_READY_CONFIG = (
    'READY CONFIG: unvalidated Q4_K_S Strata 0.1.46 test candidate; future profile context=262144; '
    'CPU vision; single-slot; prefill auto; split 14,24,36; trimmed stage weights; '
    'conversation cache=8192 MiB / 4 cache slots; pipeline-windows 2 omitted; new SM86 release defaults enabled. '
    'Readiness only; no Q4 inference or qualification claim.'
)
SC117_V0146_TRIAL_READY_CONFIG = (
    'TRIAL CONFIG: unqualified SC117 IQ3_S; Strata=0.1.46; trusted-LAN=0.0.0.0:8080 (unauthenticated); '
    'native 262144; INT8 KV (32768 resident); stock/non-abliterated MTP head; --spec=3; CPU vision; '
    'one serving slot/group; prefill=auto; split=14,24,36; trim-stage-weights; '
    'conversation cache=8192 MiB / 4 slots; pipeline-windows=2; new SM86 release defaults enabled. This is not qualification.'
)
HIVE_CUR_MINER = Path('/run/hive/cur_miner')

_Q4_V01441_LAUNCH_ENV = frozenset({
    'HOME', 'USER', 'LOGNAME', 'PATH', 'LANG', 'LC_ALL', 'LC_CTYPE', 'TERM', 'TMPDIR',
    'PYTHONDONTWRITEBYTECODE',
    'QWEN38_OWNER_USER', 'HOSTLLM_STATE_ROOT', 'HOSTLLM_LAUNCH_LOCK_FD',
    'HOSTLLM_LAUNCH_LEASE_ID', 'HIVE_STRATA_LAUNCH_ID',
    'STRATA_DATA_ROOT', 'STRATA_STATE_ROOT', 'STRATA_RUNTIME', 'STRATA_PARALLEL',
    'STRATA_BATCH_GROUPS', 'STRATA_PORT', 'STRATA_HOST',
})
_IQ3S_LAUNCH_ENV = frozenset({
    'HOME', 'USER', 'LOGNAME', 'PATH', 'LANG', 'LC_ALL', 'LC_CTYPE', 'TERM', 'TMPDIR',
    'PYTHONDONTWRITEBYTECODE', 'QWEN38_OWNER_USER', 'HIVE_STRATA_LAUNCH_ID',
    'HOSTLLM_LAUNCH_LEASE_ID', 'STRATA_DATA_ROOT', 'STRATA_STATE_ROOT', 'STRATA_RUNTIME',
    'STRATA_PARALLEL', 'STRATA_BATCH_GROUPS', 'STRATA_PORT', 'STRATA_HOST',
    'STRATA_HEALTH_TIMEOUT',
})


def _q4_v01441_launch_environment(environ=None):
    """Keep service/lifecycle inputs but exclude inherited engine/Python tuning overrides."""
    environ = os.environ if environ is None else environ
    clean = {key: value for key, value in environ.items() if key in _Q4_V01441_LAUNCH_ENV}
    clean['PYTHONDONTWRITEBYTECODE'] = '1'
    return clean


def _iq3s_launch_environment(environ=None):
    """Keep required service ownership/API inputs but exclude unreviewed tuning overrides."""
    environ = os.environ if environ is None else environ
    clean = {key: value for key, value in environ.items() if key in _IQ3S_LAUNCH_ENV}
    clean['PYTHONDONTWRITEBYTECODE'] = '1'
    return clean


def data_root():
    return Path(os.environ.get('STRATA_DATA_ROOT', owner_home() / '.local/share/localllm-strata'))


def ready(profile='iq3_s'):
    root = data_root()
    if profile == ORCA_PROFILE:
        return ready_orca(root)
    if profile == ORCA_Q4KS_PROFILE:
        return ready_q4ks(root)
    if profile == sc117_profile.PROFILE:
        # SC117 has separate pinned model/MTP assets; validate them without requiring generic IQ3_S files.
        prepare_sc117.verify_readiness(root, full_hash=False)
        verify_model_assets = False
    elif profile == 'iq3_s':
        verify_model_assets = True
    else:
        raise SafetyError('Unknown prepared Strata profile')
    manifest = json.loads((root / 'prepared.json').read_text())
    if manifest['source_commit'] != SOURCE_COMMIT:
        raise SafetyError('Prepared Strata source pin mismatch')
    source = root / 'source-99f3dbd0b21d'
    actual = command_output(['git', '-c', f'safe.directory={source}', '-C', str(source), 'rev-parse', 'HEAD']).strip()
    if actual != SOURCE_COMMIT:
        raise SafetyError('Strata source checkout changed since preparation')
    runtimes = {r['path']: r for r in manifest.get('runtime_assets', [])}
    for executable in [source / 'engine/strata', source / 'engine/strata-vision']:
        record = runtimes.get(str(executable))
        if not record or not executable.is_file() or executable.stat().st_size != record['bytes'] or \
                executable.stat().st_mtime_ns != record['mtime_ns'] or \
                hashlib.sha256(executable.read_bytes()).hexdigest() != record['sha256']:
            raise SafetyError(f'Compiled runtime missing or changed: {executable}')
    config_path = source / 'strata-iq3_s.json'
    cfg = json.loads(config_path.read_text())
    args = cfg['args']
    for key, expected in [('exe', source / 'engine/strata')]:
        if Path(cfg[key]).resolve() != expected.resolve():
            raise SafetyError('Unexpected Strata engine path')
    if Path(cfg['vision']['exe']).resolve() != (source / 'engine/strata-vision').resolve():
        raise SafetyError('Unexpected vision helper path')
    model_paths = [root / relative for relative in DIGESTS]
    pack = root / 'data/packs/iq3_s'
    for key, value in [('--max-context', '262144'), ('--kv', 'int8'), ('--spec', '4'),
                       ('--vram-reserve-mib', '2048'), ('--kv-resident', '32768'), ('--spec-min-p', '0.5'),
                       ('--pack', str(pack)), ('--native', str(model_paths[0])),
                       ('--ple-gguf', str(model_paths[1])), ('--mtp', str(root / 'data/mtp/rt'))]:
        if key not in args or args[args.index(key) + 1] != value:
            raise SafetyError(f'Unexpected Strata setting: {key}')
    if cfg['vision']['model'] != str(model_paths[0]) or cfg['vision']['mmproj'] != str(model_paths[2]):
        raise SafetyError('Vision must use the verified Flash-Next model/projector pair')
    if (cfg['tokenizer'] != str(pack / 'tokenizer') or
            (verify_model_assets and (not (pack / 'dense.bin').is_file() or
                                      not (pack / 'tokenizer/tokenizer.json').is_file()))):
        raise SafetyError('Prepared model pack/tokenizer missing or miswired')
    if cfg.get('gpu') != [0, 1, 2, 3] or cfg.get('layer_split') != 'auto':
        raise SafetyError('Expected the prepared four-GPU automatic layer split')
    if '--vision' not in args or not cfg.get('vision') or not cfg['vision'].get('gpu'):
        raise SafetyError('Prepared GPU vision configuration missing')
    if any(a.startswith('--cvec') for a in args):
        raise SafetyError('Experimental speed projection must remain off')
    runtime_paths = [source / '.venv/bin/python', Path(cfg['exe']), Path(cfg['vision']['exe'])]
    if verify_model_assets:
        runtime_paths.append(Path(args[args.index('--mtp') + 1]) / 'experts.bin')
    for p in runtime_paths:
        if not p.is_file():
            raise SafetyError(f'Prepared runtime asset missing: {p}')
    if verify_model_assets:
        verified = {asset['path']: asset for asset in manifest['assets']}
        for relative, digest in DIGESTS.items():
            p = root / relative
            asset = verified.get(str(p))
            if not asset or asset['sha256'] != digest or not p.is_file() or p.stat().st_size != asset['bytes']:
                raise SafetyError(f'Missing or changed model asset: {p}')
            if 'mtime_ns' in asset and p.stat().st_mtime_ns != asset['mtime_ns']:
                raise SafetyError(f'Model asset changed since checksum verification: {p}')
    return source, config_path, cfg


def _effective_host(profile, version, configured_host):
    requested = os.environ.get('STRATA_HOST')
    if profile == ORCA_Q4KS_PROFILE and version in ('0.1.41', q4ks_v01441.RUNTIME_VERSION,
                                                     *runtimes.PROFILE_BOUND_VERSIONS):
        if requested not in (None, '127.0.0.1', '0.0.0.0'):
            raise SafetyError(f'Q4 {version} STRATA_HOST may only be 127.0.0.1 or 0.0.0.0')
        return requested or '127.0.0.1'
    if profile in (deepseek_profile.PROFILE, heretic_profile.PROFILE):
        if requested not in (None, '127.0.0.1', '0.0.0.0'):
            raise SafetyError('Pinned profile binding must be loopback or explicit trusted-LAN 0.0.0.0')
        return requested or configured_host
    if profile in (v31.PROFILE, v3159.PROFILE):
        if requested not in (None, '0.0.0.0'):
            raise SafetyError('V3.1 trial binding is fixed to trusted-LAN 0.0.0.0')
        return '0.0.0.0'
    if profile in (sc117_profile.PROFILE, sc117_two.PROFILE):
        if requested not in (None, sc117_profile.TRIAL_BIND_HOST):
            raise SafetyError(f'SC117 trial binding is fixed to trusted-LAN {sc117_profile.TRIAL_BIND_HOST}')
        return sc117_profile.TRIAL_BIND_HOST
    return requested or configured_host


def _apply_candidate_runtime_paths(cfg, runtime_source, version):
    runtime_source = Path(runtime_source)
    cfg['exe'] = str(runtime_source / 'engine/strata')
    cfg['cwd'] = str(runtime_source)
    vision = cfg.get('vision')
    if not isinstance(vision, dict) or vision.get('gpu') is not False:
        raise SafetyError(f'Strata {version} SC117/Q4 candidate requires its CPU vision configuration')
    vision['exe'] = str(runtime_source / 'engine/strata-vision-cpu')
    cfg['_launcher_python'] = str(runtime_source / '.venv/bin/python')
    return cfg


def _apply_v0145_runtime_paths(cfg, runtime_source):
    return _apply_candidate_runtime_paths(cfg, runtime_source, runtimes.NEXT_VERSION)


def ready_q4ks_v0145(root):
    """Combine the pinned Q4 preset/assets with the separately prepared Strata 0.1.45 build."""
    root = Path(root)
    _base_source, path, cfg = q4ks_v01441.ready_q4ks_v01441(root)
    runtime_source, _manifest = runtimes.prepared_runtime(root, runtimes.NEXT_VERSION)
    return runtime_source, path, _apply_v0145_runtime_paths(cfg, runtime_source)


def ready_q4ks_v0146(root):
    """Build a separately pinned .46 Q4 test candidate on the retained .44.1-derived preset."""
    root = Path(root)
    _base_source, path, cfg = q4ks_v01441.ready_q4ks_v01441(root)
    runtime_source, _manifest = runtimes.prepared_runtime(root, runtimes.TEST_VERSION)
    return runtime_source, path, _apply_candidate_runtime_paths(cfg, runtime_source, runtimes.TEST_VERSION)


def ready_runtime(profile='iq3_s', runtime='auto', parallel=1, batch_groups=1, ple_q8=False):
    if profile == v3159.PROFILE:
        if ple_q8 or runtime != v3159.VERSION or (parallel, batch_groups) != (2, 2):
            raise SafetyError('Strata .59 V3.1 requires explicit .59/two slots/two groups; Q8 PLE is inherent')
        return v3159.ready(data_root(), strata_state())
    if profile == v31.PROFILE:
        if ple_q8 or runtime != v31.VERSION or (parallel, batch_groups) != (2, 2):
            raise SafetyError('V3.1 requires explicit .46, two slots/two groups, and inherent Q8/projection')
        return v31.ready(data_root(), strata_state())
    if profile == sc117_two.PROFILE:
        if ple_q8 or runtime != sc117_two.VERSION or (parallel, batch_groups) != (2, 2):
            raise SafetyError('SC117 two-slot preset requires explicit .46, two slots/two groups, and its own profile')
        return sc117_two.ready(data_root(), strata_state())
    if not ple_q8:
        return _ready_runtime(profile, runtime, parallel, batch_groups)
    ple_q8_profile.require_state(profile, strata_state())
    if profile == heretic_profile.PROFILE:
        if runtime not in ('auto', heretic_profile.VERSION) or (parallel, batch_groups) != (1, 1):
            raise SafetyError('Heretic Q8_0 PLE requires pinned .46 and one serving slot/group')
        source, path, cfg = heretic_profile.ready(data_root())
        version = heretic_profile.VERSION
    else:
        source, path, cfg, version = _ready_runtime(profile, runtime, parallel, batch_groups)
    return source, path, ple_q8_profile.overlay(data_root(), profile, cfg), version


def _ready_runtime(profile='iq3_s', runtime='auto', parallel=1, batch_groups=1):
    if profile == heretic_profile.PROFILE:
        if runtime not in ('auto',heretic_profile.VERSION) or (parallel,batch_groups)!=(1,1):
            raise SafetyError('Heretic requires pinned .46 and one serving slot/group')
        heretic_profile.require_state(strata_state())
        source,path,cfg=heretic_profile.ready(data_root())
        return source,path,cfg,heretic_profile.VERSION
    if profile == deepseek_profile.PROFILE:
        if runtime not in ('auto', deepseek_profile.VERSION) or (parallel, batch_groups) != (1, 1):
            raise SafetyError('DeepSeek requires its explicit 0.1.51 runtime and one serving slot/group')
        deepseek_profile.require_state(strata_state())
        source, path, cfg = deepseek_profile.ready(data_root())
        return source, path, cfg, deepseek_profile.VERSION
    if profile == sc117_profile.PROFILE:
        if (parallel, batch_groups) != (1, 1):
            raise SafetyError('SC117 abliterated IQ3_S is restricted to one serving slot and one batch group')
        if runtime not in sc117_profile.TRIAL_RUNTIME_VERSIONS:
            raise SafetyError('SC117 is unqualified: only its explicit trusted-LAN .45 or .46 trial is allowed; .39 hosting is retired')
        if os.environ.get(sc117_profile.TRIAL_ENV) != '1':
            raise SafetyError(f'SC117 Strata {runtime} is available only through its explicit unqualified trusted-LAN trial')
        root = data_root()
        prepare_sc117.verify_readiness(root, full_hash=False)
        path, base_cfg = sc117_profile.pinned_trial_template(root)
        runtime_source, _manifest = runtimes.prepared_runtime(root, runtime)
        cfg = sc117_profile.build_v01441_trial_config(root, base_cfg)
        return runtime_source, path, _apply_candidate_runtime_paths(cfg, runtime_source, runtime), runtime
    if profile == ORCA_Q4KS_PROFILE:
        if runtime not in ('auto', ORCA_Q4KS_RUNTIME, '0.1.41', q4ks_v01441.RUNTIME_VERSION,
                           *runtimes.PROFILE_BOUND_VERSIONS):
            raise SafetyError('Q4_K_S supports standard .45, explicit .46 test, or .39/.41/.44.1 rollback profiles only')
        if runtime in ('auto', runtimes.NEXT_VERSION):
            if (parallel, batch_groups) != (1, 1):
                raise SafetyError('Q4 .45 is restricted to the single-slot/single-group profile')
            source, path, cfg = ready_q4ks_v0145(data_root())
            return source, path, cfg, runtimes.NEXT_VERSION
        if runtime == runtimes.TEST_VERSION:
            if (parallel, batch_groups) != (1, 1):
                raise SafetyError('Q4 .46 test is restricted to the single-slot/single-group profile')
            source, path, cfg = ready_q4ks_v0146(data_root())
            return source, path, cfg, runtimes.TEST_VERSION
        if runtime == q4ks_v01441.RUNTIME_VERSION:
            if (parallel, batch_groups) != (1, 1):
                raise SafetyError('Q4 .44.1 is restricted to the validated single-slot/single-group profile')
            source, path, cfg = q4ks_v01441.ready_q4ks_v01441(data_root())
            return source, path, cfg, q4ks_v01441.RUNTIME_VERSION
        if runtime == '0.1.41':
            if (parallel, batch_groups) not in ((1, 1), (2, 2)):
                raise SafetyError('Q4 .41 supports only the single-slot profile or the tested 2-slot/2-group profile')
            source, path, cfg = q4ks_v0141.ready_q4ks_v0141(data_root())
            if parallel == 2:
                cfg['parallel'] = parallel
                cfg['args'] += ['--batch-groups', str(batch_groups)]
            return source, path, cfg, '0.1.41'
        if parallel != 1 or batch_groups != 1:
            raise SafetyError('The preserved Q4 .39 profile is single-slot (one slot) and requires one batch group')
        source, path, cfg = ready_q4ks(data_root())
        return source, path, cfg, ORCA_Q4KS_RUNTIME
    source, path, cfg = ready() if profile == 'iq3_s' else ready(profile)
    return runtimes.configure(data_root(), source, path, cfg, profile, runtime, parallel, batch_groups)


def sc117_trial_readiness_line(profile, version, parallel, batch_groups, cfg, ple_q8=False):
    """Verify exact isolated SC117 .45/.46 trial inputs without granting qualification."""
    expected_state = (ple_q8_profile.state_root(profile) if ple_q8 else
                      Path.home() / '.local/state/locallm-strata' / sc117_profile.TRIAL_STATE_ROOT_NAME)
    expected_cache = expected_state / 'pycache'
    if (profile != sc117_profile.PROFILE or version not in sc117_profile.TRIAL_RUNTIME_VERSIONS or
            (parallel, batch_groups) != (1, 1) or
            os.environ.get(sc117_profile.TRIAL_ENV) != '1' or
            os.environ.get('STRATA_RUNTIME') != version or
            os.environ.get('STRATA_HOST') != sc117_profile.TRIAL_BIND_HOST or
            os.environ.get('STRATA_PORT') != str(sc117_profile.TRIAL_PORT) or
            Path(os.environ.get('STRATA_STATE_ROOT', '')) != expected_state or
            os.environ.get('PYTHONPYCACHEPREFIX') != str(expected_cache) or
            os.environ.get('PYTHONDONTWRITEBYTECODE') != '1' or
            os.environ.get('SETUPTOOLS_USE_DISTUTILS') != 'stdlib'):
        raise SafetyError(f'SC117 {version} trial preflight requires its exact trusted-LAN bind, port, state, and Python-cache environment')
    if any(name in os.environ for name in sc117_profile.TRIAL_OVERRIDE_ENV) or any(
            name in os.environ for name in sc117_profile.TRIAL_EXPERIMENT_ENV):
        raise SafetyError('SC117 menu trial preflight does not accept experimental tuning overrides')
    vision = cfg.get('vision')
    if not isinstance(vision, dict) or vision.get('gpu') is not False:
        raise SafetyError(f'SC117 {version} trial preflight requires CPU vision')
    args = cfg.get('args')
    if (not isinstance(args, list) or args.count('--spec') != 1 or
            args[args.index('--spec') + 1:args.index('--spec') + 2] != [sc117_profile.TRIAL_DEFAULT_SPEC] or
            args.count('--pipeline-windows') != 1 or
            args[args.index('--pipeline-windows') + 1:args.index('--pipeline-windows') + 2] !=
            [sc117_profile.TRIAL_DEFAULT_PIPELINE_WINDOWS]):
        raise SafetyError(f'SC117 {version} trial preflight requires --spec 3 and --pipeline-windows 2')
    settings = sc117_profile.settings_for_start(allow_trial_env=True)
    authorization = sc117_profile.authorize_start(
        data_root(), settings, host=sc117_profile.TRIAL_BIND_HOST,
        port=sc117_profile.TRIAL_PORT, state_root=strata_state(),
        **({'ple_q8': True} if ple_q8 else {}))
    if authorization != 'trial':
        raise SafetyError('SC117 .45 preflight did not authorize the isolated trial')
    line = (SC117_V0145_TRIAL_READY_CONFIG if version == sc117_profile.TRIAL_RUNTIME_VERSION
            else SC117_V0146_TRIAL_READY_CONFIG)
    return line + (ple_q8_profile.A.READY_SUFFIX if ple_q8 else '')


def _q4ks_recorded_identity_valid(value):
    return (isinstance(value, dict) and type(value.get('pid')) is int and value['pid'] > 0 and
            type(value.get('start_ticks')) is int and value['start_ticks'] > 0 and
            isinstance(value.get('exe'), str) and value['exe'].startswith('/'))


def q4ks_evidence_summary(root, config_path):
    """Summarize stored, config-hash-bound Q4 live reports without turning readiness into a quality claim."""
    pr = q4ks_profile_root(root)
    lines = []
    validation32 = pr / 'validation-32k.json'
    if not validation32.is_symlink() and validation32.is_file():
        try:
            report = json.loads(validation32.read_text())
            if not isinstance(report, dict):
                raise TypeError('report root must be an object')
            initial = pr / 'context-config-before.json'
            evidence_config = initial if initial.is_file() and not initial.is_symlink() else config_path
            checks, mtp = report.get('checks'), report.get('mtp')
            if not isinstance(checks, dict) or not isinstance(mtp, dict):
                raise TypeError('checks and MTP must be objects')
            drafted, accepted = mtp.get('drafted_tokens'), mtp.get('accepted_tokens')
            valid = (report.get('profile') == ORCA_Q4KS_PROFILE and
                     report.get('model_id') == ORCA_Q4KS_MODEL_ID and
                     report.get('source_commit') == ORCA_Q4KS_SOURCE_COMMIT and
                     report.get('runtime_version') == ORCA_Q4KS_RUNTIME and
                     report.get('config_sha256') == hashlib.sha256(evidence_config.read_bytes()).hexdigest() and
                     report.get('context') == 32768 and report.get('parallel') == 1 and
                     report.get('text_only') is True and report.get('passed') is True and
                     all(checks.get(name) is True for name in
                         ('health', 'arithmetic', 'strict_json', 'tool_call', 'memory_recorded')) and
                     type(report.get('memory_peak_mib')) is int and report['memory_peak_mib'] > 0 and
                     type(drafted) is int and drafted > 0 and type(accepted) is int and
                     0 <= accepted <= drafted and
                     _q4ks_recorded_identity_valid(report.get('recorded_server_identity')))
            if valid:
                lines.append(f'Recorded 32K text-only gate passed (MTP {accepted}/{drafted}; '
                             f'per-GPU peak {report["memory_peak_mib"]} MiB). Historical 32K evidence only.')
            else:
                lines.append('Stored 32K report is stale/incomplete and is not counted as live evidence.')
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            lines.append('Stored 32K report is unreadable and is not counted as live evidence.')
    else:
        lines.append('No recorded live 32K text-only validation; native-context migration remains gated.')

    native = pr / 'validation-native.json'
    if not native.is_symlink() and native.is_file():
        try:
            report = json.loads(native.read_text())
            if not isinstance(report, dict):
                raise TypeError('report root must be an object')
            vision, full = report.get('vision'), report.get('full_context')
            health, resources = report.get('health'), report.get('resource_measurement')
            if not all(isinstance(item, dict) for item in (vision, full, health, resources)):
                raise TypeError('vision/context/health/resources must be objects')
            marker = full.get('expected_tail_marker')
            answer = vision.get('answer')
            magenta_answer = (isinstance(answer, str) and
                              answer.strip().strip(' .,!?:;').casefold() == 'magenta')
            response_tokens = full.get('response_input_tokens')
            full_answer = full.get('answer')
            valid = (report.get('profile') == ORCA_Q4KS_PROFILE and
                     report.get('model_id') == ORCA_Q4KS_MODEL_ID and
                     report.get('source_commit') == ORCA_Q4KS_SOURCE_COMMIT and
                     report.get('runtime_version') == ORCA_Q4KS_RUNTIME and
                     report.get('config_sha256') == hashlib.sha256(config_path.read_bytes()).hexdigest() and
                     report.get('context_configured') == 262144 and
                     report.get('vision_configured') is True and report.get('vision_cpu_only') is True and
                     report.get('passed') is True and
                     _q4ks_recorded_identity_valid(report.get('live_server_identity')) and
                     health.get('status') == 'ok' and health.get('loaded') is True and
                     health.get('max_context') == 262144 and health.get('images') is True and
                     vision.get('passed') is True and vision.get('expected') == 'magenta' and
                     vision.get('cpu_only_configured') is True and magenta_answer and
                     full.get('passed') is True and full.get('count_match') is True and
                     full.get('counted_prompt_tokens') == response_tokens and
                     full.get('marker_retrieved') is True and isinstance(marker, str) and marker and
                     isinstance(full_answer, str) and marker in full_answer and
                     type(response_tokens) is int and 255000 <= response_tokens <= 262080 and
                     resources.get('sampler_errors') == [])
            if valid:
                fill_ratio = response_tokens / 262144
                lines.append(f'Recorded native/CPU-vision probes match this config: synthetic image passed; '
                             f'{response_tokens:,}/262,144 tokens ({fill_ratio:.2%}) '
                             'with tail-marker retrieval. One probe, not general quality/sustained-load validation.')
            else:
                lines.append('Stored native/vision report is stale/incomplete for this config; no matching live-test claim.')
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            lines.append('Stored native/vision report is unreadable and is not counted as live evidence.')
    else:
        lines.append('No matching native-context/CPU-vision live report is recorded.')
    return lines


def require_q4ks_candidate_lease(port, expected_lease_id=None):
    lease = host_lifecycle.read_lease()
    lease_id = lease.get('lease_id') if isinstance(lease, dict) else None
    if (not isinstance(lease, dict) or lease.get('phase') != 'held' or lease.get('port') != port or
            not isinstance(lease_id, str) or not re.fullmatch(r'[a-f0-9]{64}', lease_id) or
            (expected_lease_id is not None and lease_id != expected_lease_id)):
        raise SafetyError('Q4 .41 candidate requires its matching active HostLLM pause lease')
    return lease_id


def require_q4ks_candidate_authorization(port, expected_lease_id=None, *, host_launch_reserved=False):
    """Check HostLLM's inherited reservation or the Hive profile's token/marker coordination gate."""
    token = os.environ.get('HIVE_STRATA_LAUNCH_ID')
    if token is None:
        if not host_launch_reserved or not expected_lease_id:
            raise SafetyError('Q4 .41 candidate requires a reserved HostLLM lease or per-run Hive launch token')
        return {'authorization': 'hostllm',
                'lease_id': require_q4ks_candidate_lease(port, expected_lease_id)}
    if (not re.fullmatch(r'[a-f0-9]{48}', token) or host_launch_reserved or expected_lease_id is not None or
            'HOSTLLM_LAUNCH_LOCK_FD' in os.environ or 'HOSTLLM_LAUNCH_LEASE_ID' in os.environ):
        raise SafetyError('Q4 .41 Hive launch token is invalid or conflicts with HostLLM authorization')
    run_marker = host_lifecycle.RUN
    if run_marker.is_symlink() or not run_marker.is_file():
        raise SafetyError('Q4 .41 Hive authorization requires /run/hive/MINER_RUN')
    stop_marker = host_lifecycle.STOP
    if stop_marker.is_symlink() or stop_marker.exists():
        raise SafetyError('Q4 .41 Hive authorization refuses a pending Hive stop marker')
    if HIVE_CUR_MINER.is_symlink() or not HIVE_CUR_MINER.is_file():
        raise SafetyError('Q4 .41 Hive authorization requires a readable /run/hive/cur_miner')
    try:
        selected = HIVE_CUR_MINER.read_text().strip()
    except OSError as exc:
        raise SafetyError('Q4 .41 Hive miner selection cannot be verified') from exc
    if selected != 'custom':
        raise SafetyError('Q4 .41 Hive authorization requires cur_miner == custom')
    if host_lifecycle.read_lease() is not None:
        raise SafetyError('Q4 .41 Hive authorization refuses a conflicting HostLLM lease')
    return {'authorization': 'hive', 'launch_id': token}


def consume_api_key():
    """Accept secrets only through the stdin helper's inherited pipe FD."""
    if 'STRATA_API_KEY' in os.environ:
        os.environ.pop('STRATA_API_KEY', None)
        raise SafetyError('STRATA_API_KEY environment input is unsupported; use exec_with_stdin_api_key.py')
    raw_fd = os.environ.pop('STRATA_API_KEY_FD', None)
    if raw_fd is None:
        return None
    if not raw_fd.isascii() or not raw_fd.isdecimal():
        raise SafetyError('Invalid API-key pipe descriptor')
    fd = int(raw_fd)
    if fd < 3:
        raise SafetyError('API-key pipe descriptor must not replace standard I/O')
    try:
        if not stat.S_ISFIFO(os.fstat(fd).st_mode):
            raise SafetyError('API-key descriptor is not an anonymous pipe')
        chunks = []
        size = 0
        while True:
            chunk = os.read(fd, min(1024, 4097 - size))
            if not chunk:
                break
            size += len(chunk)
            if size > 4096:
                raise SafetyError('API key exceeds the 4096-byte limit')
            chunks.append(chunk)
    except OSError as exc:
        raise SafetyError(f'Cannot read API-key pipe: {exc}') from exc
    finally:
        os.close(fd)
    raw = b''.join(chunks)
    if any(char in raw for char in (b'\\0', b'\\r', b'\\n')):
        raise SafetyError('API key contains a forbidden control character')
    try:
        key = raw.decode('utf-8')
    except UnicodeDecodeError as exc:
        raise SafetyError('API key is not valid UTF-8') from exc
    return key or None


def create_ephemeral_auth_config(cfg):
    """Keep the serving API key only in a private RAM-backed config file."""
    root = Path('/dev/shm')
    try:
        info = root.lstat()
        mounts = Path('/proc/mounts').read_text().splitlines()
    except OSError as exc:
        raise SafetyError(f'Cannot verify volatile Strata config storage: {exc}') from exc
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or
            stat.S_IMODE(info.st_mode) != 0o1777 or
            not any(len(line.split()) >= 3 and line.split()[1] == '/dev/shm' and line.split()[2] == 'tmpfs'
                    for line in mounts)):
        raise SafetyError('/dev/shm is not a root-owned sticky tmpfs; authenticated launch refused')
    prefix = f'localllm-strata-{os.getuid()}-'
    if any(root.glob(prefix + '*')):
        raise SafetyError('Stale volatile authenticated Strata config exists; inspect it before retrying')
    directory = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    config_path = directory / 'run-config.json'
    try:
        fd = os.open(config_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
            payload = json.dumps(cfg, indent=2).encode('utf-8')
            view = memoryview(payload)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise OSError('short write to volatile authenticated config')
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        directory_info = directory.lstat()
        if (not stat.S_ISDIR(directory_info.st_mode) or directory_info.st_uid != os.geteuid() or
                stat.S_IMODE(directory_info.st_mode) != 0o700):
            raise SafetyError('Volatile authenticated config directory changed during creation')
        return str(config_path), str(directory), {'device': directory_info.st_dev, 'inode': directory_info.st_ino}
    except Exception:
        try:
            config_path.unlink(missing_ok=True)
            directory.rmdir()
        except OSError:
            pass
        raise


def remove_ephemeral_auth_config(state):
    """Remove only a recorded user-owned tmpfs directory and known config sidecars."""
    raw_dir = state.get('runtime_config_dir')
    if raw_dir is None:
        return
    directory = Path(raw_dir)
    identity = state.get('runtime_config_dir_identity')
    prefix = f'localllm-strata-{os.geteuid()}-'
    if (directory.parent != Path('/dev/shm') or not directory.name.startswith(prefix) or
            not isinstance(identity, dict) or type(identity.get('device')) is not int or
            type(identity.get('inode')) is not int):
        raise SafetyError('Volatile Strata config location differs from its recorded identity; cleanup refused')
    try:
        before = directory.lstat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise SafetyError(f'Cannot inspect volatile Strata config directory: {exc}') from exc
    expected = (identity['device'], identity['inode'])
    if (not stat.S_ISDIR(before.st_mode) or before.st_uid != os.geteuid() or
            stat.S_IMODE(before.st_mode) != 0o700 or expected != (before.st_dev, before.st_ino)):
        raise SafetyError('Volatile Strata config directory identity/mode mismatch; cleanup refused')
    allowed = {'run-config.json', 'run-config.json.bak', 'run-config.json.tmp'}
    for child in directory.iterdir():
        if child.name not in allowed:
            raise SafetyError('Unexpected file in volatile Strata config directory; cleanup refused')
        try:
            item = child.lstat()
            if (not stat.S_ISREG(item.st_mode) or item.st_uid != os.geteuid() or
                    stat.S_IMODE(item.st_mode) != 0o600 or item.st_nlink != 1):
                raise SafetyError('Volatile Strata config sidecar has unsafe type/owner/mode; cleanup refused')
            fd = os.open(child, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
            try:
                opened = os.fstat(fd)
                current = child.lstat()
                identity = (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns, item.st_ctime_ns)
                if (identity != (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns, opened.st_ctime_ns) or
                        identity != (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns, current.st_ctime_ns)):
                    raise SafetyError('Volatile Strata config sidecar changed during cleanup')
                child.unlink()
            finally:
                os.close(fd)
        except SafetyError:
            raise
        except OSError as exc:
            raise SafetyError(f'Cannot safely remove volatile Strata config sidecar: {exc}') from exc
    current = directory.lstat()
    if expected != (current.st_dev, current.st_ino):
        raise SafetyError('Volatile Strata config directory changed during cleanup')
    directory.rmdir()


def read_state():
    p = strata_state() / 'server.json'
    return json.loads(p.read_text()) if p.exists() else None


def write_state(state):
    root = strata_state()
    root.mkdir(parents=True, exist_ok=True)
    p = root / 'server.json'
    tmp = root / f'.server.{os.getpid()}.tmp'
    with tmp.open('w') as f:
        json.dump(state, f, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def write_private_run_config(path, cfg):
    """Persist the effective serving config while always redacting authentication keys."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_NOFOLLOW', 0)
    fd = os.open(path, flags, 0o600)
    os.fchmod(fd, 0o600)
    recorded = dict(cfg)
    recorded.pop('api_key', None)
    with os.fdopen(fd, 'w') as stream:
        json.dump(recorded, stream, indent=2)


def remember_children(state):
    """Do not let a foreground watcher recreate state removed by an external stop."""
    root = strata_state()
    with (root / 'lifecycle.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = read_state()
        if current is None or not same_process(current['identity'], state['identity']):
            return False
        # Keep recorded identities through CUDA exit_mm/context teardown, not just live snapshots.
        recorded = {p['pid']: p for p in state.get('children', [])}
        recorded.update({p['pid']: p for p in family(state) if p['pid'] != state['identity']['pid']})
        children = list(recorded.values())
        state['children'] = children
        if current.get('children') != children:
            write_state(state)
    return True


def qwen4_release_family(state):
    # Recipe names are registered in one place; adding a reviewed arm must not
    # drift from the family contract. This is not approval or a child allowance.
    if state.get('profile')!='qwen4-35b-a3b-heretic-q8':
        return False
    from localllm.qwen4 import qwen4_cuda74, qwen4_cuda89, cuda74_pair
    allowed=state['allowed_executables']
    case=state.get('recipe')
    if case in cuda74_pair.CASES:
        from localllm.qwen4 import qwen4_heretic_profile as profile
        return (state.get('runtime_version') == cuda74_pair.VERSION and state.get('source_commit') == cuda74_pair.SOURCE
                and state.get('hive_commissioning') is True and state.get('port') == profile.BENCH_PORT
                and allowed == [str(profile.PYTHON.resolve()),str(cuda74_pair.engine(case)),str(profile.VISION)])
    return len(allowed)==3 and any(
        state.get('runtime_version')==release.VERSION and state.get('source_commit')==release.SOURCE
        and state.get('recipe') in release.CASES and allowed[1]==str(release.ENGINE)
        for release in (qwen4_cuda74, qwen4_cuda89))


def family(state):
    leader = state['identity']
    live = proc(leader['pid'])
    if live and not same_process(leader, live):
        raise SafetyError('Strata frontend PID changed identity; stop refused')
    allowed = {str(Path(p).resolve()) for p in state['allowed_executables']}
    recorded = {p['pid']: p for p in state.get('children', [])}
    members = []
    for d in Path('/proc').iterdir():
        if not d.name.isdigit():
            continue
        # Read stat first to avoid inspecting unrelated root/renter executables.
        try:
            stat = (d / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(stat[3]) != leader['sid'] or stat[0] in ('Z', 'X', 'x'):
                continue
        except (FileNotFoundError, ProcessLookupError):
            # A process can exit between /proc enumeration and opening stat.
            continue
        p = proc(int(d.name))
        if p is None:
            continue
        if p['sid'] != leader['sid'] or p['uid'] != leader['uid']:
            raise SafetyError('Strata process-family identity mismatch')
        if p['pgid'] != leader['pgid']:
            # .46 lifeline isolates its engine/vision in their own groups, still
            # in the frontend's session. Adopt only an exact allowed non-Python
            # direct child while the frontend is live, or an already recorded
            # unchanged identity during teardown. Never trust a session/group alone.
            known = recorded.get(p['pid'])
            isolated_release = (state.get('runtime_version') == '0.1.46' or
                                (state.get('profile') == v3159.PROFILE and state.get('runtime_version') == v3159.VERSION) or
                                (state.get('profile') == 'unsloth-v31-iq4xs-q8-cvec-2slot-v0159-tuned' and
                                 state.get('runtime_version') == '0.1.59') or
                                (state.get('profile') == 'unsloth-v31-iq4xs-q8-cvec-2slot-v0166' and
                                 state.get('runtime_version') == '0.1.66') or
                                (state.get('profile') == 'deepseek41-abiray-iq2_xxs' and
                                 state.get('runtime_version') == '0.1.51') or
                                (state.get('profile') == 'qwen4-35b-a3b-heretic-q8' and state.get('runtime_version') == '0.1.73') or
                                qwen4_release_family(state))
            if (not isolated_release or
                    p['pgid'] != p['pid'] or p['exe'] == leader['exe'] or p['exe'] not in allowed or
                    (known is not None and not same_process(known, p)) or
                    (known is None and (live is None or p.get('ppid') != leader['pid']))):
                raise SafetyError('Strata process-family identity mismatch: unverified isolated child group')
        if live is None and not same_process(recorded.get(p['pid']), p):
            raise SafetyError('Frontend exited before this child identity was recorded; stop refused')
        if p['exe'] not in allowed:
            raise SafetyError(f"Unidentified process in Strata session: {p['pid']}; no process was stopped")
        if p['exe'] == leader['exe'] and not same_process(leader, p):
            raise SafetyError('Unidentified Python child in Strata session; stop refused')
        members.append(p)
    return members


def runtime_gate(state):
    """Yield our own runtime if a rental/new miner appears; never signal that workload."""
    docker_empty()
    owned = {p['pid'] for p in family(state)}
    for p in state.get('children', []):
        try:
            fields = (Path('/proc') / str(p['pid']) / 'stat').read_text().rsplit(')', 1)[1].split()
            if int(fields[19]) == p['start_ticks'] and int(fields[2]) == p['pgid'] and int(fields[3]) == p['sid']:
                owned.add(p['pid'])  # recorded CUDA task still tearing down; never a reusable bare PID
        except (FileNotFoundError, ProcessLookupError):
            # Do not treat a vanished recorded PID as an owned live GPU process.
            pass
    text = command_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'])
    for line in text.splitlines():
        if not line.strip():
            continue
        if not line.strip().isdigit() or int(line.strip()) not in owned:
            raise SafetyError('New/unidentified GPU workload detected; yielding only Strata')


def guard_during_run(state):
    # Serialize against external --stop; don't mistake its draining CUDA PIDs for a new workload.
    with (strata_state() / 'lifecycle.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = read_state()
        if not current or not same_process(current['identity'], state['identity']) or current.get('stop_requested'):
            return False
        if ((state.get('profile') == ORCA_Q4KS_PROFILE and
                state.get('runtime_version') in ('0.1.41', q4ks_v01441.RUNTIME_VERSION,
                                                  *runtimes.PROFILE_BOUND_VERSIONS)) or
                (state.get('profile') == deepseek_profile.PROFILE and
                 state.get('runtime_version') == deepseek_profile.VERSION) or
                (state.get('profile') == heretic_profile.PROFILE and
                 state.get('runtime_version') == heretic_profile.VERSION) or
                state.get('profile') in (sc117_two.PROFILE, v31.PROFILE, v3159.PROFILE)):
            if state.get('hive_launch_id_sha256'):
                if host_lifecycle.read_lease() is not None:
                    raise SafetyError('Hive Q4 .41 session conflicts with a HostLLM pause lease')
                require_hive_launch_identity(state)
            else:
                require_q4ks_candidate_lease(state.get('port'), state.get('hosting_lease_id'))
        runtime_gate(state)
        return True


def _verified_hive_process_parent(identity, token, expected_parent=None):
    server = proc(identity.get('pid'))
    if not same_process(identity, server):
        fields = [key for key in ('pid', 'start_ticks', 'exe', 'uid', 'cmd', 'pgid', 'sid')
                  if not server or identity.get(key) != server.get(key)]
        raise SafetyError('Hive Strata server identity changed (' + ','.join(fields) + '); stop refused')
    parent_pid = identity.get('ppid')
    if type(parent_pid) is not int or server.get('ppid') != parent_pid:
        raise SafetyError('Hive Strata launcher parent changed; stop refused')
    parent = proc(parent_pid)
    if (not parent or parent.get('uid') != identity.get('uid') or
            not any('strata_launcher.py' in arg for arg in parent['cmd'])):
        raise SafetyError('Hive Strata launcher identity is unavailable; stop refused')
    if expected_parent is not None and not same_process(expected_parent, parent):
        raise SafetyError('Hive Strata launcher process identity changed; stop refused')
    expected = f'HIVE_STRATA_LAUNCH_ID={token}'.encode()
    for pid in (identity['pid'], parent_pid):
        try:
            environment = (Path('/proc') / str(pid) / 'environ').read_bytes().split(b'\0')
        except OSError as exc:
            raise SafetyError('Cannot verify Hive Strata launch token; stop refused') from exc
        if expected not in environment:
            raise SafetyError('Hive Strata launch token does not match the live server; stop refused')
    return parent


def require_hive_launch_identity(state):
    """When Hive supplies a launch token, stop only that token- and process-bound server family."""
    token = os.environ.get('HIVE_STRATA_LAUNCH_ID')
    recorded_hash = state.get('hive_launch_id_sha256')
    if token is None:
        if recorded_hash is not None:
            raise SafetyError('Hive Strata launch token is missing; stop refused')
        return
    if not re.fullmatch(r'[a-f0-9]{48}', token):
        raise SafetyError('Invalid Hive Strata launch identity; stop refused')
    if recorded_hash is not None and recorded_hash != hashlib.sha256(token.encode()).hexdigest():
        raise SafetyError('Hive Strata launch token does not match recorded process identity; stop refused')
    identity = state.get('identity', {})
    _verified_hive_process_parent(identity, token, state.get('hive_launcher_identity'))


def acquire_action_lock(lock, *, stopping=False, timeout=45):
    """A Hive Ctrl+C reaches the foreground watcher and its stop CLI together.
    Wait only for that per-state cleanup lock; never retarget a replacement
    frontend, relax a process identity, or wait/retry ordinary model starts.
    """
    before = read_state() if stopping else None
    deadline = time.monotonic() + timeout
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if not stopping:
                raise
            if time.monotonic() >= deadline:
                raise SafetyError('Owned Strata cleanup lock did not clear; no unknown process was stopped')
            time.sleep(.1)
    if stopping:
        current = read_state()
        if current and (not before or not same_process(before['identity'], current['identity'])):
            raise SafetyError('Strata stop target changed while waiting; replacement session was not stopped')
        return current


def stop(expected=None):
    state = expected if expected is not None else read_state()
    if not state:
        print('Strata is not running.')
        return
    current = read_state()
    if expected is not None and (not current or
                                 not same_process(current.get('identity'), state.get('identity'))):
        identity = state.get('identity', {})
        live = proc(identity.get('pid')) if identity else None
        if live and same_process(identity, live):
            raise SafetyError('Strata ownership state changed while its recorded process is live; stop refused')
        print('Recorded Strata identity is no longer active/owned; no process was signalled.')
        return
    if current and same_process(current.get('identity'), state.get('identity')):
        state = current
    require_hive_launch_identity(state)
    members = family(state)  # Validate the entire family before the first signal.
    current = read_state()
    if current and same_process(current['identity'], state['identity']):
        state = dict(current, stop_requested=True)
        write_state(state)
    for p in sorted(members, key=lambda p: p['pid'] == state['identity']['pid']):
        signal_identity(p, signal.SIGTERM)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        remaining = family(state)
        if not remaining:
            break
        time.sleep(0.1)
    else:
        for p in family(state):
            signal_identity(p, signal.SIGKILL)
        for _ in range(50):
            if not family(state):
                break
            time.sleep(0.1)
        else:
            raise SafetyError('Strata teardown could not be confirmed')
    if read_state() == state:
        remove_ephemeral_auth_config(state)
        (strata_state() / 'server.json').unlink(missing_ok=True)
    print('Only the identity-verified Strata frontend/engine/vision helper were stopped.')


def health(port):
    try:
        with open_local_api(f'http://127.0.0.1:{port}/health', timeout=3) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError):
        return False


def require_frontend_listener(state, port):
    """Prove the verified Strata frontend owns the listener before sending credentials."""
    leader = state.get('identity')
    live = proc(leader.get('pid')) if isinstance(leader, dict) else None
    if not same_process(leader, live):
        raise SafetyError('Strata frontend identity changed before authenticated API verification')
    inodes = set()
    for table in (Path('/proc/net/tcp'), Path('/proc/net/tcp6')):
        try:
            lines = table.read_text().splitlines()[1:]
        except FileNotFoundError:
            if table.name == 'tcp6':
                continue
            raise SafetyError('Cannot inspect TCP listeners before sending API credentials')
        except OSError as exc:
            raise SafetyError(f'Cannot inspect TCP listeners before sending API credentials: {exc}') from exc
        for line in lines:
            fields = line.split()
            if len(fields) < 10 or fields[3] != '0A':
                continue
            try:
                local_port = int(fields[1].rsplit(':', 1)[1], 16)
                socket_uid = int(fields[7])
                inode = int(fields[9])
            except (ValueError, IndexError):
                raise SafetyError('Malformed kernel TCP listener inventory; refusing credential probe')
            if local_port == port:
                if socket_uid != os.geteuid():
                    raise SafetyError('TCP port is owned by another user; refusing credential probe')
                inodes.add(inode)
    if len(inodes) != 1:
        raise SafetyError('Expected exactly one listener on the Strata port before credential probe')
    target = f'socket:[{next(iter(inodes))}]'
    try:
        descriptors = list((Path('/proc') / str(leader['pid']) / 'fd').iterdir())
    except OSError as exc:
        raise SafetyError('Cannot prove the verified frontend owns the Strata listener') from exc
    for descriptor in descriptors:
        try:
            if os.readlink(descriptor) == target:
                return
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            raise SafetyError('Cannot prove the verified frontend owns the Strata listener') from exc
    raise SafetyError('Strata TCP listener is not owned by its verified frontend; credential probe refused')


def verify_serving(cfg, version, port, requested_parallel=None):
    """Verify effective slots and the reported engine version when loaded."""
    expected_parallel = cfg.get('parallel', 1) if requested_parallel is None else requested_parallel
    if version == '0.1.38':
        return 1
    headers = {'Authorization': 'Bearer ' + cfg['api_key']} if cfg.get('api_key') else {}
    request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/status', headers=headers)
    with open_local_api(request, timeout=5) as response:
        status = json.load(response)
    count = (status.get('concurrency') or {}).get('serving')
    engine = status.get('engine')
    # This pinned candidate lazily loads its engine on the first chat request.
    # Tolerate only that explicit unloaded state; keep slot counts
    # strict and require an exact version whenever the API reports a loaded engine.
    special_candidate = version in (q4ks_v01441.RUNTIME_VERSION, *runtimes.PROFILE_BOUND_VERSIONS,
                                    deepseek_profile.VERSION, v3159.VERSION)
    lazy_unloaded = (cfg.get('lazy_load') is True and special_candidate and
                     'engine' in status and engine is None and status.get('loaded') is False)
    eager_unloaded = (special_candidate and cfg.get('lazy_load') is False and
                      status.get('loaded') is not True)
    expected_engine = (deepseek_profile.ENGINE_TELEMETRY
                       if version == '0.1.51' and cfg.get('arch') == 'deepseek41' else version)
    if ((engine != expected_engine and not lazy_unloaded) or eager_unloaded or type(count) is not int or
            type(expected_parallel) is not int or count != expected_parallel):
        raise SafetyError(f'Effective runtime/slot count differs from the request; expected {expected_engine}/{expected_parallel}, '
                          f'got {engine}/{count}, loaded={status.get("loaded")}; no silent single-slot fallback')
    if lazy_unloaded:
        print('API frontend ready; model weights are not loaded yet. The first chat request loads them (about one minute).', flush=True)
    return count


def verify_batch_groups(state, version, parallel, groups):
    if parallel == 1 or version == runtimes.BASE_VERSION:
        return
    native = [p for p in family(state) if p['exe'] == state['allowed_executables'][1]]
    if len(native) != 1:
        raise SafetyError('Cannot verify the identity-bound native batch configuration')
    args = native[0]['cmd']
    if ('--batch-groups' not in args or args[args.index('--batch-groups') + 1] != str(groups)):
        raise SafetyError('Native batching must receive the explicit requested groups; automatic grouping refused')


def capture_spawn_identity(child, python, argv, *, timeout=2):
    """Record only a complete, stable exec of our still-unreaped Popen child.

    This is startup-only, not adoption/recovery: PID birth, parent, exact argv,
    executable, operator UID and the newly-created session/group all remain fixed.
    In particular, never record a transient procfs UID during exec as serving state.
    """
    deadline = time.monotonic() + timeout
    birth = None
    previous = None
    while child.poll() is None:
        current = proc(child.pid)
        if current is not None:
            if birth is None:
                birth = current['start_ticks']
            if current['start_ticks'] != birth:
                raise SafetyError('Spawned child birth identity changed; replacement was not adopted')
            complete = (current['pid'] == child.pid and current.get('ppid') == os.getpid() and
                        current['exe'] == str(Path(python).resolve()) and current['cmd'] == argv and
                        current['uid'] == os.geteuid() and current['sid'] == child.pid and current['pgid'] == child.pid)
            if complete and same_process(previous, current):
                return current
            previous = current if complete else None
        else:
            previous = None
        if time.monotonic() >= deadline:
            break
        time.sleep(.05)
    raise SafetyError('Spawned frontend did not expose its exact stable exec identity; no replacement was adopted')


def cleanup_failed_handoff(child, identity, launch_error, receipt_path, receipt):
    """Best-effort diagnostics cannot block exact-identity cleanup or hide its first cause."""
    try:
        write_private_run_config(receipt_path, dict(receipt, observed_identity=proc(child.pid),
            launcher_identity=proc(os.getpid()), error=str(launch_error), grants_stop_authorization=False))
    except Exception:
        pass  # Disk/procfs/diagnostic errors must not prevent the existing strict cleanup attempt.
    try:
        signal_identity(identity, signal.SIGTERM)
        child.wait(timeout=10)
    except Exception as cleanup_error:
        raise SafetyError(f'Hive startup handoff failed: {launch_error}; exact spawned-identity cleanup also refused: {cleanup_error}') from launch_error


def startup_config(cfg, version, profile=None):
    """Load retained Q4/SC117 candidate models before opening the API."""
    effective = dict(cfg)
    if (profile == v3159.PROFILE or version == q4ks_v01441.RUNTIME_VERSION or
            (version in runtimes.PROFILE_BOUND_VERSIONS and profile in (ORCA_Q4KS_PROFILE, sc117_profile.PROFILE, heretic_profile.PROFILE, sc117_two.PROFILE, v31.PROFILE))):
        effective.update(lazy_load=False, idle_unload_s=0)
    return effective


def start(lock, profile='iq3_s', runtime='auto', parallel=1, batch_groups=1, hosting_lock=None, ple_q8=False):
    if profile == v3159.PROFILE:
        v3159.authorize_activation()  # Refuse BEFORE any credentials/state/lifecycle/GPU action.
    api_key = consume_api_key()
    if os.geteuid() == 0 and profile in (ORCA_Q4KS_PROFILE, sc117_profile.PROFILE, deepseek_profile.PROFILE, heretic_profile.PROFILE, sc117_two.PROFILE, v31.PROFILE, v3159.PROFILE):
        raise SafetyError('This Strata profile must start as the normal operator; use sudo only for identity-bound administration')
    inherited_fd = host_lifecycle.inherited_launch_reservation_fd()
    requested_lease_id = os.environ.get('HOSTLLM_LAUNCH_LEASE_ID')
    if (inherited_fd is None) != (requested_lease_id is None):
        raise SafetyError('HostLLM launch lease/reservation must be supplied together')
    if requested_lease_id is not None:
        lease = host_lifecycle.read_lease()
        if (not re.fullmatch(r'[a-f0-9]{64}', requested_lease_id) or not isinstance(lease, dict) or
                lease.get('phase') != 'held' or lease.get('lease_id') != requested_lease_id):
            raise SafetyError('HostLLM launch lease changed before model startup')
    source, config_path, cfg, version = ready_runtime(
        profile, runtime, parallel, batch_groups, **({'ple_q8': True} if ple_q8 else {}))
    if profile == v3159.PROFILE:
        v3159.check(data_root(), full=True)  # Exact full shared model hashes before every future GPU spawn.
    elif profile == v31.PROFILE:
        from localllm.models.unsloth import stage_unsloth_v31
        stage_unsloth_v31.check(data_root(), full=True, pristine_state=False)
    elif ple_q8 or profile == sc117_two.PROFILE:
        ple_q8_profile.ready_asset(data_root(), full=True)  # full data pin before any model/GPU process is spawned
    cfg = startup_config(cfg, version, profile)
    if cfg.get('api_key'):
        raise SafetyError('API keys must not be stored in profile configs; use the stdin credential helper')
    launcher_python = cfg.pop('_launcher_python', None)
    state = read_state()
    if state and family(state):
        raise SafetyError('Strata is already running; use its existing web UI')
    active = host_lifecycle.active_engine()
    if active != 'none':
        raise SafetyError(f'Another LLM session is active ({active}); start refused')
    default_port = sc117_profile.TRIAL_PORT if profile == sc117_profile.PROFILE else cfg.get('port', 8080)
    port = int(os.environ.get('STRATA_PORT', default_port))
    effective_host = _effective_host(profile, version, cfg.get('host', '0.0.0.0'))
    sc117_authorization = None
    if profile == v3159.PROFILE:
        sc117_authorization = v3159.authorize_start(data_root(), cfg, host=effective_host, port=port, state=strata_state())
    if profile == v31.PROFILE:
        sc117_authorization = v31.authorize_start(data_root(), cfg, host=effective_host, port=port, state=strata_state())
    if profile == sc117_two.PROFILE:
        sc117_authorization = sc117_two.authorize_start(data_root(), cfg, host=effective_host, port=port, state=strata_state())
    if profile == sc117_profile.PROFILE:
        sc117_profile.require_trial_binding(effective_host)
        settings = sc117_profile.settings_for_start(allow_trial_env=True)
        sc117_authorization = sc117_profile.authorize_start(
            data_root(), settings, host=effective_host, port=port, state_root=strata_state(),
            **({'ple_q8': True} if ple_q8 else {}))
    hosting_lease_id = None
    hive_launch_id = None
    if ((profile == ORCA_Q4KS_PROFILE and version in ('0.1.41', q4ks_v01441.RUNTIME_VERSION,
                                                     *runtimes.PROFILE_BOUND_VERSIONS)) or
            profile in (deepseek_profile.PROFILE, heretic_profile.PROFILE, sc117_two.PROFILE, v31.PROFILE, v3159.PROFILE)):
        authorization = require_q4ks_candidate_authorization(
            port, requested_lease_id, host_launch_reserved=inherited_fd is not None)
        if authorization['authorization'] == 'hostllm':
            hosting_lease_id = authorization['lease_id']
        else:
            hive_launch_id = authorization['launch_id']
    launch_gate(port)
    if profile == v3159.PROFILE:
        v3159.seed_profile(data_root(), strata_state())
    elif profile == v31.PROFILE:
        v31.seed_profile(data_root(), strata_state())
    elif profile == sc117_two.PROFILE:
        sc117_two.seed_profile(data_root(), strata_state())
    elif ple_q8:
        ple_q8_profile.seed_profile(data_root(), profile, strata_state())
    elif profile == heretic_profile.PROFILE:
        heretic_profile.seed_profile(data_root(), strata_state())
    if profile == deepseek_profile.PROFILE:
        deepseek_profile.capacity_gate()
        deepseek_profile.seed_hot_profile(data_root(), strata_state())
    state_root = strata_state()
    state_root.mkdir(parents=True, exist_ok=True)
    # Keep the inspectable effective config private; API credentials never enter persistent config.
    cfg['host'] = effective_host
    cfg['port'] = port
    if profile == ORCA_PROFILE:
        cfg['model_name'] = ORCA_MODEL_ID
        cfg['aliases'] = ['orca', 'orca-strata']
    elif profile == ORCA_Q4KS_PROFILE:
        cfg['model_name'] = ORCA_Q4KS_MODEL_ID
        cfg['aliases'] = ['orca-q4ks', 'orca-q4_k_s']
    elif profile == sc117_profile.PROFILE:
        cfg['model_name'] = sc117_profile.MODEL_ID
        cfg['aliases'] = ['qwen38-iq3s-sc117-abliterated', sc117_profile.PROFILE]
    elif profile == sc117_two.PROFILE:
        cfg['model_name'] = sc117_two.MODEL_ID
    elif profile == v31.PROFILE:
        cfg['model_name'] = v31.MODEL_ID
    elif profile == v3159.PROFILE:
        cfg['model_name'] = v3159.MODEL_ID
    elif profile == heretic_profile.PROFILE:
        cfg['model_name'] = heretic_profile.A.MODEL_ID
        cfg['aliases'] = [heretic_profile.PROFILE, 'heretic-re']
    elif profile == deepseek_profile.PROFILE:
        cfg['model_name'] = deepseek_profile.A.MODEL_ID
        cfg['aliases'] = [deepseek_profile.PROFILE, 'deepseek41', 'deepseek-v4.1-flash']
    else:
        cfg['model_name'] = 'qwen3.8-flash-next-iq3_s-strata'
        cfg['aliases'] = ['qwen38', 'strata']
    if ple_q8:
        ple_q8_profile.identity(cfg, profile)
    cfg['sampling'] = ({'temperature': 1.0, 'top_p': 1.0}
                       if profile == deepseek_profile.PROFILE else
                       {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20,
                        'experimental_speed_projection': False})
    if profile in (v31.PROFILE, v3159.PROFILE):
        cfg['sampling']['experimental_speed_projection'] = True
    if api_key:
        cfg['api_key'] = api_key
    run_config = state_root / 'run-config.json'
    log_root = data_root() / 'logs'
    log_root.mkdir(parents=True, exist_ok=True)
    log = log_root / f'server-{time.strftime("%Y%m%d-%H%M%S")}.log'
    cfg['log'] = str(log.with_name(log.stem + '-engine.log'))
    write_private_run_config(run_config, cfg)
    config_arg = str(run_config)
    runtime_config_dir = None
    runtime_config_dir_identity = None
    api_key = None
    if (profile in (deepseek_profile.PROFILE, heretic_profile.PROFILE, sc117_two.PROFILE, v31.PROFILE, v3159.PROFILE) or
            (profile == ORCA_Q4KS_PROFILE and version in (q4ks_v01441.RUNTIME_VERSION,
                                                       *runtimes.PROFILE_BOUND_VERSIONS))):
        env = _q4_v01441_launch_environment()
        env.update(runtimes.runtime_env(version, parallel))
        env.update({'STRATA_RUNTIME': version, 'STRATA_PARALLEL': str(parallel),
                    'STRATA_BATCH_GROUPS': str(batch_groups), 'STRATA_HOST': cfg['host'],
                    'STRATA_PORT': str(port)})
    elif profile == sc117_profile.PROFILE:
        env = _iq3s_launch_environment()
        env.update(runtimes.runtime_env(version, parallel))
    else:
        env = dict(os.environ)
        env.update(runtimes.runtime_env(version, parallel))
    if profile == v31.PROFILE:
        env[v31.TRIAL_ENV] = '1'
    if profile == v3159.PROFILE:
        env.update(v3159.ENV)
        env[v3159.TRIAL_ENV] = '1'
        env['STRATA_RUNTIME_DIR'] = str(state_root / 'upstream-runtime')
    if sc117_authorization == 'trial' or profile == heretic_profile.PROFILE:
        cache_prefix = state_root / 'pycache'
        cache_prefix.mkdir(mode=0o700, parents=True, exist_ok=True)
        cache_info = cache_prefix.lstat()
        if (not stat.S_ISDIR(cache_info.st_mode) or cache_info.st_uid != os.geteuid() or
                stat.S_IMODE(cache_info.st_mode) & 0o077 or any(cache_prefix.iterdir())):
            raise SafetyError('SC117 trial Python bytecode-cache prefix must be private and empty')
        env['PYTHONPYCACHEPREFIX'] = str(cache_prefix)
        env['SETUPTOOLS_USE_DISTUTILS'] = 'stdlib'
    if version == runtimes.LEGACY_VERSION and parallel > 1:
        print('Pinned 0.1.39 batching: all-resident zero-doorbell optimization disabled to avoid the verified layer-0 timeout.', flush=True)
    elif version == runtimes.VERSION:
        print('Pinned 0.1.41: upstream per-window all-resident fix enabled; precision-changing/unsupported opt-ins disabled.', flush=True)
    lib_dirs = cfg.get('lib_dirs', [])
    if lib_dirs:
        env['LD_LIBRARY_PATH'] = ':'.join(lib_dirs) + ':' + env.get('LD_LIBRARY_PATH', '')
    if profile == ORCA_PROFILE:
        print('EXPERIMENTAL Orca Uncensored IQ3_XXS | native 262144 | INT8 streaming KV (32K resident) | MTP | high | F16 GPU vision configured')
        print('EXPERIMENTAL: bounded text/vision checks are documented in ORCA_IQ3XXS.md; not populated-context quality or peak-memory proof.')
    elif profile == ORCA_Q4KS_PROFILE:
        context = cfg['args'][cfg['args'].index('--max-context') + 1]
        vision_cfg = cfg.get('vision')
        vision_state = 'CPU vision configured' if isinstance(vision_cfg, dict) and vision_cfg.get('gpu') is False else 'text-only'
        slot_state = 'one slot' if parallel == 1 else f'{parallel} serving slots / {batch_groups} batch groups (experimental)'
        print(f'Orca Q4_K_S | profile config: {context} context | {vision_state} | {slot_state} | original Flash-Next MTP')
        if parallel == 2 and version == '0.1.41':
            print('Experimental 2-slot profile: one bounded 4.5K-prompt probe left only 457 MiB reported VRAM free; no throughput gain is established.')
        print('Readiness verifies assets/configuration; stored live reports describe bounded probes, not general quality/load.')
        if version == runtimes.NEXT_VERSION:
            evidence = [
                'Strata 0.1.45 source/build and its CPU-only vision helper pass the pinned artifact checks.',
                'Q4 model/settings reuse the bounded .44.1 profile; no .45-specific Q4 inference/quality claim is made.',
            ]
        elif version == runtimes.TEST_VERSION:
            evidence = [
                'Strata 0.1.46 source/build and its CPU-only vision helper pass the pinned artifact checks.',
                'The new SM86 release defaults are enabled; their upstream RTX 3060/A4000 results do not qualify this RTX 3090 host.',
                'Q4 model/settings reuse the bounded .44.1 profile; this is a test route, not a promotion or qualification.',
            ]
        elif version == q4ks_v01441.RUNTIME_VERSION:
            evidence = q4ks_v01441.candidate_evidence_summary(data_root())
        elif version == '0.1.41':
            evidence = q4ks_v0141.candidate_evidence_summary(data_root())
        else:
            evidence = q4ks_evidence_summary(data_root(), config_path)
        for evidence_line in evidence:
            print(evidence_line)
    elif profile == sc117_profile.PROFILE:
        if sc117_authorization == 'trial':
            print('UNQUALIFIED SC117 IQ3_S TRIAL: isolated trusted-LAN test only; no readiness or quality claim.')
            if version == sc117_profile.TRIAL_RUNTIME_VERSION:
                print('TRIAL DEFAULTS: SC117 IQ3_S; Strata=0.1.45; context=262144; INT8 KV '
                      '(32768 resident); stock/non-abliterated MTP head; --spec 3; CPU vision; one serving slot/group; '
                      'prefill auto; split 14,24,36; trim-stage-weights; conversation cache=8192 MiB / 4 slots; '
                      'pipeline-windows 2. Performance screen only; not qualification.')
            elif version == sc117_profile.TRIAL_CANDIDATE_RUNTIME_VERSION:
                print('TRIAL DEFAULTS: SC117 IQ3_S; Strata=0.1.46; same isolated model/settings; --spec 3 + pipeline-windows 2; '
                      'new SM86 release defaults enabled; unvalidated on this host; not qualification.')
            else:
                print(sc117_profile.default_readiness_line())
        else:
            print(sc117_profile.readiness_line(settings))
        print(sc117_assets.MTP_SOURCE_NOTE)
    elif profile == sc117_two.PROFILE:
        print(sc117_two.READY)
    elif profile == v31.PROFILE:
        print(v31.READY)
    elif profile == v3159.PROFILE:
        print(v3159.READY)
    elif profile == heretic_profile.PROFILE:
        print(heretic_profile.READY + (ple_q8_profile.A.READY_SUFFIX if ple_q8 else ''))
        print('Heretic-only BF16 L0-gate compatibility engine; publisher gate bytes and shared SC117 .46 runtime unchanged.')
        print('Publisher mixed-IQ4_NL target; verified stock Flash-Next MTP drafts, not a Heretic-trained drafter.')
    elif profile == deepseek_profile.PROFILE:
        print(deepseek_profile.READY)
        print('DeepSeek full-quality six-expert path; separate original DSpark drafter; native window configured, not populated-context qualification.')
    else:
        print('EXPERIMENTAL Strata IQ3_S | BF16 GPU vision | native 262144 | INT8 KV | MTP | high reasoning')
    if ple_q8:
        print('Q8_0 PLE-only candidate: separate cache/state; original model/expert quantization, runtime and tuning retained.')
        print('Bounded Q8 live-menu smoke passed after operator authorization; matched quality/speed A/B and production qualification remain pending.')
    if profile == ORCA_Q4KS_PROFILE and version in (q4ks_v01441.RUNTIME_VERSION,
                                                       *runtimes.PROFILE_BOUND_VERSIONS):
        print(f'Strata {version} note: pipeline-windows is omitted from this serving baseline.', flush=True)
    print(f'Strata {version}; four-GPU layer split {cfg.get("layer_split", "auto")}; requested slots={parallel}, batch groups={batch_groups}. Log: {log}', flush=True)
    if parallel > 1:
        print('Experimental batching: concurrent slots decode without MTP drafts; solo requests retain MTP. Verify effective serving count.', flush=True)
    if cfg['host'] == '0.0.0.0' and not cfg.get('api_key'):
        print('WARNING: unauthenticated LAN API; use only on a trusted, firewalled network.')
    python = Path(launcher_python) if launcher_python else source / '.venv/bin/python'
    if cfg.get('api_key'):
        try:
            config_arg, runtime_config_dir, runtime_config_dir_identity = create_ephemeral_auth_config(cfg)
        except Exception:
            raise
    try:
        with log.open('a') as out:
            server_args = [str(python), '-m', 'serve.server', '--engine', 'strata', '--config', config_arg,
                           '--host', cfg['host'], '--port', str(port)]
            if (profile == deepseek_profile.PROFILE or
                    (profile == v3159.PROFILE and version == '0.1.66')) and not cfg.get('api_key'):
                server_args.append('--no-api-key')  # real upstream opt-out; Host/Origin and optional auth stay intact
            child = subprocess.Popen(server_args, cwd=source, env=env,
                                     stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    except Exception:
        if runtime_config_dir is not None:
            remove_ephemeral_auth_config({'runtime_config_dir': runtime_config_dir,
                                          'runtime_config_dir_identity': runtime_config_dir_identity})
        raise
    identity = (capture_spawn_identity(child, python, server_args)
                if ple_q8 or profile in (sc117_two.PROFILE, v31.PROFILE, v3159.PROFILE) else proc(child.pid))
    if not identity or identity['exe'] != str(python.resolve()) or identity['sid'] != child.pid:
        # Popen's exec handshake plus retained child identity, never a guessed global process name.
        child.terminate()
        child.wait(timeout=10)
        if runtime_config_dir is not None:
            remove_ephemeral_auth_config({'runtime_config_dir': runtime_config_dir,
                                          'runtime_config_dir_identity': runtime_config_dir_identity})
        raise SafetyError('Frontend launch identity could not be recorded')
    hive_parent_identity = None
    if hive_launch_id:
        try:
            hive_parent_identity = _verified_hive_process_parent(identity, hive_launch_id)
        except Exception as launch_error:
            # Diagnostic receipt only: never normal serving state or stop authorization.
            # Retain the original handoff failure if strict identity-bound cleanup also refuses.
            cleanup_failed_handoff(child, identity, launch_error, state_root / 'failed-start-identity.json', {
                'profile': profile, 'runtime_version': version, 'spawn_identity': identity,
                'hive_launch_id_sha256': hashlib.sha256(hive_launch_id.encode()).hexdigest(), 'log': str(log)})
            if runtime_config_dir is not None:
                remove_ephemeral_auth_config({'runtime_config_dir': runtime_config_dir,
                                              'runtime_config_dir_identity': runtime_config_dir_identity})
            raise
    source_commit = (deepseek_profile.A.SOURCE_COMMIT if profile == deepseek_profile.PROFILE else
                     v3159.R.PIN if profile == v3159.PROFILE else
                     q4ks_v01441.SOURCE_COMMIT if version == q4ks_v01441.RUNTIME_VERSION
                     else runtimes.PINS[version])
    state = {'identity': identity, 'port': port, 'log': str(log),
             'source_commit': source_commit,
             'runtime_version': version, 'parallel': parallel, 'batch_groups': batch_groups, 'profile': profile,
             'config': str(run_config), 'allowed_executables': [str(python.resolve()), cfg['exe']] +
             ([cfg['vision']['exe']] if cfg.get('vision') else [])}
    if ple_q8 or profile == sc117_two.PROFILE:
        state['ple_q8'] = True
        state['ple_sha256'] = ple_q8_profile.A.SHA256
    if profile == sc117_two.PROFILE:
        state['sc117_q8_two_slot'] = True
    if profile == v31.PROFILE:
        state.update(unsloth_v31=True, ple_q8=True, ple_sha256=v31.A.ASSETS[-1][4])
    if profile == v3159.PROFILE:
        state.update(unsloth_v31=True, ple_q8=True, ple_sha256=v3159.A.ASSETS[-1][4])
        state['unsloth_v31_v0166' if version == '0.1.66' else 'unsloth_v31_v0159'] = True
    if runtime_config_dir is not None:
        state['runtime_config_dir'] = runtime_config_dir
        state['runtime_config_dir_identity'] = runtime_config_dir_identity
    if hosting_lease_id or requested_lease_id:
        state['hosting_lease_id'] = hosting_lease_id or requested_lease_id
    if hive_launch_id:
        state['hive_launch_id_sha256'] = hashlib.sha256(hive_launch_id.encode()).hexdigest()
        state['hive_launcher_identity'] = hive_parent_identity
    try:
        write_state(state)
    except Exception:
        if runtime_config_dir is not None:
            try:
                for member in family(state):
                    signal_identity(member, signal.SIGTERM)
                child.wait(timeout=10)
                remove_ephemeral_auth_config(state)
            except Exception as cleanup_error:
                raise SafetyError(f'Authenticated Strata launch cleanup is incomplete: {cleanup_error}')
        raise
    # Serialize the launch handoff, not the whole foreground server lifetime.
    host_lifecycle.release_inherited_launch_reservation()
    if hosting_lock is not None:
        fcntl.flock(hosting_lock.fileno(), fcntl.LOCK_UN)
    fcntl.flock(lock, fcntl.LOCK_UN)
    interrupted = False
    def interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True
    old_handlers = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        deadline = time.monotonic() + int(os.environ.get('STRATA_HEALTH_TIMEOUT',
                                                        '3600' if profile == deepseek_profile.PROFILE else '600'))
        next_report = 0
        next_guard = 0
        while not health(port):
            if not remember_children(state) or interrupted:
                return  # external stop/Ctrl+C, not a failed model-quality check
            if child.poll() is not None:
                raise SafetyError(f'Strata did not become ready; see {log}')
            if time.monotonic() >= next_guard:
                if not guard_during_run(state):
                    return
                next_guard = time.monotonic() + 3
            if time.monotonic() >= deadline:
                raise SafetyError(f'Strata health timeout; see {log}')
            if time.monotonic() >= next_report:
                print('Loading Strata model and vision encoder; API becomes ready after loading. No chat request is needed.', flush=True)
                next_report = time.monotonic() + 15
            time.sleep(1)
        if cfg.get('api_key'):
            require_frontend_listener(state, port)
        serving = verify_serving(cfg, version, port, requested_parallel=parallel)
        cfg.pop('api_key', None)
        verify_batch_groups(state, version, parallel, groups=batch_groups)
        print(f'Strata model loaded and API ready: bind={cfg["host"]}:{port}, serving slots={serving}, API /v1. Ctrl+C stops only Strata.', flush=True)
        while not interrupted and child.poll() is None:
            if time.monotonic() >= next_guard:
                if not guard_during_run(state):
                    break
                next_guard = time.monotonic() + 3
            if not remember_children(state):
                break
            time.sleep(1)
        if not interrupted and child.poll() is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)  # wait for any external stop/state removal
            if read_state() == state:
                raise SafetyError(f'Strata frontend exited unexpectedly ({child.returncode}); see {log}')
    finally:
        original_error = sys.exc_info()[1]
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            stop(expected=state)
        except (SafetyError, OSError) as cleanup_error:
            if original_error is None:
                raise
            print(f'Cleanup also blocked: {cleanup_error}. Original failure: {original_error}', file=sys.stderr)
            # Keep the state/lease for recovery and propagate the original failure, not a masked teardown error.
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                print('WARNING: frontend did not reap; inspect its recorded identity.', file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--quickstart', '--start', action='store_true')
    modes.add_argument('--stop', action='store_true')
    modes.add_argument('--status', action='store_true')
    modes.add_argument('--check-ready', action='store_true')
    modes.add_argument('--configure-native-context', action='store_true')
    modes.add_argument('--enable-q4ks-vision', action='store_true')
    modes.add_argument('--rollback-q4ks-vision', action='store_true')
    modes.add_argument('--record-q4ks-32k-validation', metavar='REPORT')
    modes.add_argument('--validate-q4ks141-32k', action='store_true')
    modes.add_argument('--configure-q4ks141-native-context', action='store_true')
    modes.add_argument('--enable-q4ks141-vision', action='store_true')
    modes.add_argument('--rollback-q4ks141-vision', action='store_true')
    modes.add_argument('--select-runtime', choices=runtimes.GENERIC_VERSIONS)
    ap.add_argument('--profile', choices=['iq3_s', ORCA_PROFILE, ORCA_Q4KS_PROFILE, deepseek_profile.PROFILE, sc117_two.PROFILE, v31.PROFILE, v3159.PROFILE], default=None)
    ap.add_argument('--ple-q8', action='store_true', help='Opt-in original-Qwen Q8_0 PLE with separate state/cache; no quality claim')
    ap.add_argument('--runtime', choices=['auto', *runtimes.VERSIONS, q4ks_v01441.RUNTIME_VERSION, deepseek_profile.VERSION, v3159.VERSION], default=os.environ.get('STRATA_RUNTIME', 'auto'))
    ap.add_argument('--parallel', type=int, choices=[1, 2], default=os.environ.get('STRATA_PARALLEL', '1'))
    ap.add_argument('--batch-groups', type=int, choices=[1, 2], default=os.environ.get('STRATA_BATCH_GROUPS', '1'))
    a = ap.parse_args()
    profile = a.profile or 'iq3_s'
    q4_mutation = not (a.stop or a.status or a.check_ready or a.select_runtime)
    if os.geteuid() == 0 and profile in (ORCA_Q4KS_PROFILE, sc117_profile.PROFILE, deepseek_profile.PROFILE, heretic_profile.PROFILE, sc117_two.PROFILE, v31.PROFILE, v3159.PROFILE) and q4_mutation:
        print('BLOCKED: this profile must start/configure as the normal operator; use sudo only for identity-bound administration.', file=sys.stderr)
        return 1
    try:
        if profile == v3159.PROFILE:
            if not (a.quickstart or a.stop or a.status or a.check_ready) or a.ple_q8:
                raise SafetyError('Strata .59 permits only explicit start/stop/status/readiness; Q8/projection inherent')
            if a.quickstart:
                v3159.authorize_activation()  # Before locks, state writes or any serving/lifecycle mutation.
            v3159.require_state(strata_state())
        if profile == v31.PROFILE:
            if not (a.quickstart or a.stop or a.status or a.check_ready) or a.ple_q8:
                raise SafetyError('V3.1 permits explicit start/stop/status/readiness only; Q8/projection are inherent')
            v31.require_state(strata_state())
        if profile == sc117_two.PROFILE:
            if not (a.quickstart or a.stop or a.status or a.check_ready) or a.ple_q8:
                raise SafetyError('SC117 two-slot preset permits explicit start/stop/status/readiness only; Q8 is inherent')
            sc117_two.require_state(strata_state())
        if a.ple_q8:
            if not (a.quickstart or a.stop or a.status or a.check_ready):
                raise SafetyError('--ple-q8 requires an explicit start, stop, status or readiness action')
            ple_q8_profile.require_state(profile, strata_state())
        if a.select_runtime:
            # No running model is stopped/reconfigured. An active session reads its existing private run-config.
            for p in runtimes.PROFILES:
                ready(p)
            runtimes.select(data_root(), a.select_runtime)
        elif a.configure_native_context:
            if profile == ORCA_Q4KS_PROFILE:
                configure_q4ks_native_context(data_root())
            elif profile == ORCA_PROFILE:
                configure_native_context(data_root())
            else:
                raise SafetyError('Only prepared Orca profiles support explicit native-context migration; IQ3_S already requires 262144')
        elif a.enable_q4ks_vision:
            if profile != ORCA_Q4KS_PROFILE:
                raise SafetyError('CPU vision configuration is only available for --profile orca-q4_k_s')
            configure_q4ks_vision(data_root())
        elif a.rollback_q4ks_vision:
            if profile != ORCA_Q4KS_PROFILE:
                raise SafetyError('Q4 CPU-vision rollback is only available for --profile orca-q4_k_s')
            rollback_q4ks_vision(data_root())
        elif a.record_q4ks_32k_validation:
            if profile != ORCA_Q4KS_PROFILE:
                raise SafetyError('A live 32K validation report can only be recorded for --profile orca-q4_k_s')
            record_q4ks_32k_validation(data_root(), a.record_q4ks_32k_validation)
        elif a.validate_q4ks141_32k:
            if profile != ORCA_Q4KS_PROFILE:
                raise SafetyError('The live .41 32K gate is only available for --profile orca-q4_k_s')
            from localllm.models.orca import orca_q4ks_v0141_validation
            orca_q4ks_v0141_validation.run(data_root())
        elif a.configure_q4ks141_native_context:
            if profile != ORCA_Q4KS_PROFILE:
                raise SafetyError('.41 native-context migration is only available for --profile orca-q4_k_s')
            q4ks_v0141.configure_native_context(data_root())
        elif a.enable_q4ks141_vision:
            if profile != ORCA_Q4KS_PROFILE:
                raise SafetyError('.41 CPU vision is only available for --profile orca-q4_k_s')
            q4ks_v0141.configure_cpu_vision(data_root())
        elif a.rollback_q4ks141_vision:
            if profile != ORCA_Q4KS_PROFILE:
                raise SafetyError('.41 CPU-vision rollback is only available for --profile orca-q4_k_s')
            q4ks_v0141.rollback_cpu_vision(data_root())
        elif a.check_ready:
            source, config, cfg, version = ready_runtime(
                profile, a.runtime, a.parallel, a.batch_groups, **({'ple_q8': True} if a.ple_q8 else {}))
            print(f'Runtime ready: {version}, requested slots={a.parallel}, batch groups={a.batch_groups}')
            if profile == ORCA_PROFILE:
                print('PREPARED: pinned Orca IQ3_XXS, own compatibility pack/tokenizer, F16 vision configured, native 262144, INT8 streaming KV.')
                print('Readiness verifies assets/config only; bounded live results are separate in ORCA_IQ3XXS.md. No full-context quality claim.')
            elif profile == sc117_two.PROFILE:
                sc117_two.validate_config(data_root(), strata_state(), cfg)
                print(sc117_two.READY)
            elif profile == v31.PROFILE:
                v31.validate_config(data_root(), cfg)
                print(v31.READY)
            elif profile == v3159.PROFILE:
                v3159.validate_config(data_root(), cfg)
                print(v3159.READY)
            elif profile == heretic_profile.PROFILE:
                print(heretic_profile.READY + (ple_q8_profile.A.READY_SUFFIX if a.ple_q8 else ''))
            elif profile == deepseek_profile.PROFILE:
                print(deepseek_profile.READY)
            elif profile == sc117_profile.PROFILE:
                print('UNQUALIFIED TRIAL PREFLIGHT ONLY: no normal-hosting or qualification authorization is granted.')
                print(sc117_trial_readiness_line(
                    profile, version, a.parallel, a.batch_groups, cfg, **({'ple_q8': True} if a.ple_q8 else {})))
                print(sc117_assets.MTP_SOURCE_NOTE)
            elif profile == ORCA_Q4KS_PROFILE:
                context = cfg['args'][cfg['args'].index('--max-context') + 1]
                vision_cfg = cfg.get('vision')
                vision_state = 'CPU vision configured' if isinstance(vision_cfg, dict) and vision_cfg.get('gpu') is False else 'text-only'
                if version == runtimes.NEXT_VERSION:
                    print(Q4_V0145_READY_CONFIG)
                elif version == runtimes.TEST_VERSION:
                    print(Q4_V0146_TEST_READY_CONFIG)
                elif version == q4ks_v01441.RUNTIME_VERSION:
                    print(q4ks_v01441.readiness_line())
                elif version == '0.1.41':
                    cache_args = cfg.get('args', [])
                    cache_index = cache_args.index('--conversation-cache-mib')
                    cache_budget = cache_args[cache_index + 1]
                    cache_slots = cache_args[cache_args.index('--conversation-cache-slots') + 1]
                    if cfg.get('parallel', 1) == 2:
                        slot_state = '2 serving slots; batch groups=2'
                    else:
                        slot_state = 'single-slot'
                    print(f'READY CONFIG: pinned Q4_K_S; future profile context={context}; {vision_state}; '
                          f'{slot_state}; conversation cache={cache_budget} MiB / {cache_slots} cache slots.')
                else:
                    print(f'READY CONFIG: pinned Q4_K_S; future profile context={context}; {vision_state}; single-slot.')
                print('Readiness verifies pinned files/configuration only; it is not a general quality or sustained-load test.')
                if version == runtimes.NEXT_VERSION:
                    evidence = [
                        'Strata 0.1.45 source/build and its CPU-only vision helper pass the pinned artifact checks.',
                        'Q4 model/settings reuse the bounded .44.1 profile; no .45-specific Q4 inference/quality claim is made.',
                    ]
                elif version == runtimes.TEST_VERSION:
                    evidence = [
                        'Strata 0.1.46 source/build and its CPU-only vision helper pass the pinned artifact checks.',
                        'The new SM86 release defaults are enabled; their upstream RTX 3060/A4000 results do not qualify this RTX 3090 host.',
                        'Q4 model/settings reuse the bounded .44.1 profile; this is a test route, not a promotion or qualification.',
                    ]
                elif version == q4ks_v01441.RUNTIME_VERSION:
                    evidence = q4ks_v01441.candidate_evidence_summary(data_root())
                elif version == '0.1.41':
                    evidence = q4ks_v0141.candidate_evidence_summary(data_root())
                else:
                    evidence = q4ks_evidence_summary(data_root(), config)
                for evidence_line in evidence:
                    print(evidence_line)
            else:
                print('PREPARED: pinned IQ3_S, BF16 GPU vision, native 262144, INT8 KV, MTP, four-GPU auto split.')
                print('Readiness verifies assets/config; bounded live validation is documented in STRATA_IQ3S.md (not full-context quality).')
        elif a.status:
            state = read_state()
            live_state = None
            if state and family(state):
                live_state = state
                print(f'Strata running ({state.get("profile", "iq3_s")}, runtime {state.get("runtime_version", "0.1.38")}, '
                      f'requested slots={state.get("parallel", 1)}); port {state["port"]}; log {state["log"]}')
            else:
                print('Strata stopped.')
            try:
                q4_config_path = q4ks_profile_root(data_root()) / 'config.json'
                q4_config = json.loads(q4_config_path.read_text())
                q4_args = q4_config.get('args', [])
                q4_context = q4_args[q4_args.index('--max-context') + 1]
                q4_vision_cfg = q4_config.get('vision')
                if isinstance(q4_vision_cfg, dict) and q4_vision_cfg.get('gpu') is False:
                    q4_vision_state = 'CPU vision configured'
                elif '--vision' not in q4_args and q4_vision_cfg is None:
                    q4_vision_state = 'text-only'
                else:
                    q4_vision_state = 'vision config unrecognized'
                print(f'Q4 .39 baseline profile file: context={q4_context}, {q4_vision_state}.')
                for evidence_line in q4ks_evidence_summary(data_root(), q4_config_path):
                    print(evidence_line)
                candidate_path = q4ks_v0141.profile_root(data_root()) / 'config.json'
                if candidate_path.is_file() and not candidate_path.is_symlink():
                    candidate_config = json.loads(candidate_path.read_text())
                    candidate_args = candidate_config.get('args', [])
                    candidate_context = candidate_args[candidate_args.index('--max-context') + 1]
                    candidate_vision = candidate_config.get('vision')
                    if isinstance(candidate_vision, dict) and candidate_vision.get('gpu') is False:
                        candidate_vision_state = 'CPU vision configured'
                    elif candidate_vision is None and '--vision' not in candidate_args:
                        candidate_vision_state = 'text-only'
                    else:
                        candidate_vision_state = 'unrecognized vision config'
                    active_candidate = bool(live_state and live_state.get('profile') == ORCA_Q4KS_PROFILE and
                                            live_state.get('runtime_version') == '0.1.41')
                    print(f'Separate Q4 .41 candidate profile file: context={candidate_context}, '
                          f'{candidate_vision_state}; never selected by auto.')
                    if active_candidate:
                        live_config_path = Path(live_state.get('config', ''))
                        if (live_config_path.is_file() and not live_config_path.is_symlink() and
                                live_config_path.resolve().is_relative_to(strata_state().resolve())):
                            active_config = json.loads(live_config_path.read_text())
                            active_args = active_config.get('args', [])
                            active_context = active_args[active_args.index('--max-context') + 1]
                            active_vision = active_config.get('vision')
                            active_vision_state = ('CPU vision configured' if isinstance(active_vision, dict) and
                                                    active_vision.get('gpu') is False else
                                                    'text-only' if active_vision is None and '--vision' not in active_args
                                                    else 'unrecognized vision config')
                            print(f'Active Q4 .41 private run-config: context={active_context}, '
                                  f'{active_vision_state}.')
                        else:
                            print('Active Q4 .41 private run-config is unavailable/unverified.')
                    for evidence_line in q4ks_v0141.candidate_evidence_summary(data_root()):
                        print(evidence_line)
            except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, SafetyError):
                print('Q4 profile configuration is unavailable or unreadable; no readiness/live-validation claim.')
        else:
            root = strata_state()
            root.mkdir(parents=True, exist_ok=True)
            with (root / 'lifecycle.lock').open('a') as lock:
                state = acquire_action_lock(lock, stopping=a.stop)
                if a.stop:
                    if state and bool(state.get('ple_q8')) != (a.ple_q8 or profile in (sc117_two.PROFILE, v31.PROFILE, v3159.PROFILE)) and family(state):
                        raise SafetyError('A different PLE variant is running; variant-specific stop refused')
                    if (profile == sc117_two.PROFILE and state and
                            (state.get('sc117_q8_two_slot') is not True or
                             (state.get('parallel'), state.get('batch_groups')) != (2, 2)) and family(state)):
                        raise SafetyError('SC117 two-slot state marker/counts differ; variant-specific stop refused')
                    if (profile == v31.PROFILE and state and
                            (state.get('unsloth_v31') is not True or state.get('ple_sha256') != v31.A.ASSETS[-1][4] or
                             (state.get('parallel'), state.get('batch_groups')) != (2, 2)) and family(state)):
                        raise SafetyError('V3.1 marker/Q8/counts differ; variant-specific stop refused')
                    if (profile == v3159.PROFILE and state and
                            (state.get('unsloth_v31_v0166' if v3159.VERSION == '0.1.66' else 'unsloth_v31_v0159') is not True or state.get('ple_sha256') != v3159.A.ASSETS[-1][4] or
                             state.get('runtime_version') != v3159.VERSION or
                             (state.get('parallel'), state.get('batch_groups')) != (2, 2)) and family(state)):
                        raise SafetyError('Strata .59 V3.1 marker/Q8/runtime/counts differ; stop refused')
                    if a.profile and state and state.get('profile', 'iq3_s') != profile and family(state):
                        raise SafetyError('A different Strata profile is running; profile-specific stop refused')
                    explicit_runtime = any(x == '--runtime' or x.startswith('--runtime=') for x in sys.argv[1:])
                    if (explicit_runtime and a.runtime != 'auto' and state and
                            state.get('runtime_version', '0.1.38') != a.runtime and family(state)):
                        raise SafetyError('A different Strata runtime is running; runtime-specific stop refused')
                    if state is not None:
                        stop(expected=state)
                    else:
                        print('Strata is not running; any owned concurrent cleanup has completed.')
                else:
                    with host_lifecycle.launch_reservation() as hosting_lock:
                        start(lock, profile, a.runtime, a.parallel, a.batch_groups, hosting_lock,
                              **({'ple_q8': True} if a.ple_q8 else {}))
    except (SafetyError, FileNotFoundError, PermissionError, ValueError, TypeError, KeyError, IndexError, BlockingIOError) as exc:
        print(f'BLOCKED: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
