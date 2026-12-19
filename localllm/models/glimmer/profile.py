"""Pinned OpenUncensored Muse Glimmer 1.5 for the four SM86 cards on the trusted LAN."""
import hashlib
from pathlib import Path
import subprocess
import time

from localllm.hive import llama_files as files
from localllm.hive.llama_files import checked_json, digest, need
from localllm.layout import REPO, source_hashes

PROFILE = 'muse-glimmer-1.5-30b-uncensored'
REVISION = '20b65fa2a6ff8dd329bb6943aae2a3ea3f84509d'
ASSISTANT_REVISION = '916bf4e6737f6e99751310a7d4c569f21da516aa'
COMMIT = 'b4db4ebf88c515e9d525c4065748741e0912e829'
ROOT = Path('/var/lib/localllm-glimmer')
RUNTIME = ROOT / 'runtime-b4db4eb'
ENGINE = RUNTIME / 'llama-server'
SEAL = ROOT / 'runtime.json'
APPROVAL = ROOT / 'normal-hive.json'
TRIAL_APPROVAL = ROOT / 'hive-commissioning.json'
STATE = Path('/run/localllm-glimmer')
TOKEN_KEY = 'HOSTLLM_GLIMMER_LAUNCH_ID'
RECIPE_KEY = 'case'
WEIGHTS = Path('/home/user/.local/share/localllm-glimmer-20261219/model')
VISION = 'mmproj-glimmer-BF16.gguf'
DRAFT = 'dflash-Q4_K.gguf'
PINS = {
    VISION: (3852787104, '203fd5fb946083cbf6224f6eba9e41f6ac7bb05ceaab933428fa35d82a268d50'),
    DRAFT: (1883980192, 'f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2'),
    'glimmer-Q4_K_M.gguf': (17129477216, '816650583a6f4547b433d8b6e6d786873ca49df446e725ce5f0fc23c3b8dfaec'),
    'glimmer-Q8_0.gguf': (29612974944, '864586184b4cd8b42b2b45066f5bfb815514477bf1186a7363e504a60b70da2b'),
}
LAN, TRIAL = ('192.168.1.69', 8080), ('127.0.0.1', 18080)
# CTX is the native context *per sequence*. With a non-unified KV cache
# llama.cpp divides the requested total evenly among the parallel slots.
CTX, SLOTS = 1048576, 2
# A draft is only an accelerator. It cannot replace the edited target or its projector.
# Target quantization, maximum DFlash-2 proposals, draft sampling method. The
# target retains the publisher's sampling defaults even with a greedy draft.
CASES = {
    'q4': ('Q4_K_M', 0, None), 'q8': ('Q8_0', 0, None),
    'q4-d15': ('Q4_K_M', 15, 'greedy'), 'q4-d7': ('Q4_K_M', 7, 'greedy'),
    'q4-p15': ('Q4_K_M', 15, 'probabilistic'), 'q4-p7': ('Q4_K_M', 7, 'probabilistic'),
    # The DFlash-2 block has 16 positions including the anchor. Compare the cost
    # of verifying fewer rows without changing the Q8 target or its sampler.
    'q8-d7': ('Q8_0', 7, 'greedy'), 'q8-d15': ('Q8_0', 15, 'greedy'),
    'q8-p3': ('Q8_0', 3, 'probabilistic'), 'q8-p5': ('Q8_0', 5, 'probabilistic'),
    'q8-p7': ('Q8_0', 7, 'probabilistic'), 'q8-p11': ('Q8_0', 11, 'probabilistic'),
    'q8-p15': ('Q8_0', 15, 'probabilistic'),
}
POLICIES = ('localllm/models/glimmer/profile.py', 'localllm/models/glimmer/supervisor.py',
            'localllm/hive/llama_files.py', 'localllm/hive/llama_supervisor.py',
            'localllm/core/engine_safety.py', 'localllm/core/hosting_lifecycle.py',
            'localllm/hive/hive_profile_switch.py', 'localllm/strata/strata_v0213_activation.py',
            'localllm/qwen4/qwen4_release_compare.py', 'hive-llm-miner/profiles/' + PROFILE + '/h-run.sh')


def environment(*, cpu=False, token=None):
    return files.environment(RUNTIME, TOKEN_KEY, cpu=cpu, token=token)


def slot_context(endpoint):
    need(endpoint in (LAN, TRIAL), 'Unreviewed Glimmer endpoint')
    return CTX


def recipe(case):
    need(type(case) is str and case in CASES, 'Unknown Glimmer recipe')
    return CASES[case]


def assets(case):
    quant, drafts, _ = recipe(case)
    names = [f'glimmer-{quant}.gguf', VISION]
    if drafts:
        names.append(DRAFT)
    return {name: PINS[name] for name in names}


def argv(case, endpoint):
    ctx = slot_context(endpoint)
    quant, drafts, sampling = recipe(case)
    host, port = endpoint
    args = [str(ENGINE), '-m', str(WEIGHTS / f'glimmer-{quant}.gguf'), '--alias', PROFILE,
            '--mmproj', str(WEIGHTS / VISION), '--mmproj-device', 'CUDA0', '--image-max-tokens', '4096',
            '--host', host, '--port', str(port), '--cors-origins', 'localhost' if endpoint == TRIAL else f'http://{host}:{port}',
            '--no-ui-mcp-proxy', '--no-slots', '--metrics', '--jinja', '--reasoning-format', 'deepseek',
            '--chat-template-kwargs', '{"reasoning_effort":"xhigh"}', '--reasoning-budget', '-1', '--predict', '-1',
            '--temp', '1.0', '--top-k', '64', '--top-p', '0.95', '--min-p', '0',
            '--fit', 'off', '--gpu-layers', 'all', '--split-mode', 'layer', '--tensor-split', '11,16,15,11',
            '--ctx-size', str(ctx * SLOTS), '--parallel', str(SLOTS), '--no-kv-unified', '--no-context-shift',
            '--flash-attn', 'on', '--cache-type-k', 'f16', '--cache-type-v', 'f16', '--cache-ram', '2048',
            '--batch-size', '1024', '--ubatch-size', '512', '--threads', '6', '--threads-batch', '6',
            '--no-warmup', '--log-colors', 'off']
    if not drafts:
        return args + ['--spec-type', 'none']
    # Place the assistant on the output device with the shared lm_head and feature buffer.
    return args + ['--spec-type', 'draft-dflash2', '--spec-draft-model', str(WEIGHTS / DRAFT),
                   '--spec-draft-n-max', str(drafts), '--spec-draft-sampling', sampling,
                   '--spec-draft-ngl', 'all', '--spec-draft-device', 'CUDA3']


def contract(case, *, expires=None):
    trial = expires is not None
    data = {'schema': 1, 'phase': 'hive-commissioning' if trial else 'normal-hive', 'profile': PROFILE,
            'revision': REVISION, 'commit': COMMIT, 'case': case, 'argv': argv(case, TRIAL if trial else LAN),
            'runtime_seal_sha256': digest(SEAL), 'models': {k: list(v) for k, v in assets(case).items()},
            'policy_sha256': source_hashes(POLICIES, digest)}
    if DRAFT in data['models']:
        data['assistant_revision'] = ASSISTANT_REVISION
    if trial:
        need(type(expires) is int and 0 < expires - time.monotonic() <= 1800, 'Glimmer commissioning deadline invalid')
        boot = Path('/proc/sys/kernel/random/boot_id').read_bytes()
        data.update(expires_monotonic=expires, boot_sha256=hashlib.sha256(boot).hexdigest())
    return data


def authorize_activation():
    trial = TRIAL_APPROVAL.exists() or TRIAL_APPROVAL.is_symlink()
    need(not trial or not (APPROVAL.exists() or APPROVAL.is_symlink()), 'Conflicting Glimmer grants')
    grant = checked_json(TRIAL_APPROVAL if trial else APPROVAL)
    need(isinstance(grant, dict), 'Expected a data-only Glimmer permission')
    expires = grant.get('expires_monotonic') if trial else None
    need((not trial or type(expires) is int) and grant == contract(grant.get('case'), expires=expires),
         'Glimmer locked: no exact permission')
    return grant


def preflight(*, offline=False, full=False, case=None):
    if not offline:
        approved = authorize_activation()['case']
        need(case is None or case == approved, 'Glimmer preflight recipe differs')
        case = approved
    elif case is None:
        case = authorize_activation()['case']
    recipe(case)
    need(checked_json(SEAL) == {'commit': COMMIT, 'sha256': files.runtime_hashes(RUNTIME)}, 'Glimmer runtime seal differs')
    code = ('import sys; from localllm.models.glimmer.profile import assets, files, WEIGHTS; '
            'files.check_assets(WEIGHTS, assets(sys.argv[1]), full=sys.argv[2] == "full")')
    subprocess.run(['/usr/bin/python3', '-B', '-c', code, case, 'full' if full else 'sizes'], cwd=REPO,
                   env=environment(cpu=True), user=1000, group=1000, extra_groups=[], timeout=360, check=True)
