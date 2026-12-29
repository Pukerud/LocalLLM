"""Hy4.1-Flash GSQ-RCO + GCSA on the four SM86 cards. No automatic fitting or smaller-context fallback."""
import hashlib
from pathlib import Path
import subprocess
import time

from localllm.hive import llama_files as files
from localllm.hive.llama_files import checked_json, digest, need
from localllm.layout import REPO, source_hashes
from localllm.models.hy41 import assets as A, template

PROFILE = 'hy4.1-flash-gsq-rco-q3_k_s-gcsa'
CASE = 'gsq-q3ks-gcsa-f16-q4kv-dual-gpu-experts'
KV_TYPE = 'q4_0'
COMMIT = '5f73971935fcf0c8a5fbd422d6423b9213c26948'
PATCH = '475ac99f85665bbe9125379f6f693b1b1c0c2536835f71209ec14d7483574156'
ROOT = Path('/var/lib/localllm-hy41')
RUNTIME = ROOT / 'runtime-5f73971-tiled'
ENGINE = RUNTIME / 'llama-server'
SEAL = ROOT / 'runtime.json'
CHAT = ROOT / f'chat-{template.SHA256[:8]}.jinja'
APPROVAL = ROOT / 'normal-hive.json'
TRIAL_APPROVAL = ROOT / 'hive-commissioning.json'
STATE = Path('/run/localllm-hy41')
TOKEN_KEY = 'HOSTLLM_HY41_LAUNCH_ID'
RECIPE_KEY = 'case'
LAN, TRIAL = ('192.168.1.69', 8080), ('127.0.0.1', 18080)
CTX, SLOTS = 1048576, 2
# 4/3/2/3 full-attention layers, PCI order 0/1/3/2. Move the matched gate/up
# pairs together across the two outer boundaries. All 123 routed stacks stay
# on CUDA. The separate BF16 Engram is a lazy CPU mapping, not a pinned copy.
PLACEMENT = r'per_layer_token_embd=CPU,blk\.12\.ffn_(gate|up)_exps=CUDA0,blk\.32\.ffn_(gate|up)_exps=CUDA3'
POLICIES = ('localllm/models/hy41/profile.py', 'localllm/models/hy41/supervisor.py',
            'localllm/models/hy41/assets.py', 'localllm/models/hy41/template.py',
            'scripts/build_hy41.sh', 'scripts/hy41-pool.patch', 'scripts/hy41_gsq_intake.py',
            'scripts/hy41_gsq_merge.py', 'scripts/hy41_gsq_rows.cpp',
            'localllm/hive/llama_files.py', 'localllm/hive/llama_supervisor.py',
            'localllm/core/engine_safety.py', 'localllm/core/hosting_lifecycle.py',
            'localllm/hive/hive_profile_switch.py', 'localllm/strata/strata_v0213_activation.py',
            'localllm/qwen4/qwen4_release_compare.py', 'hive-llm-miner/profiles/' + PROFILE + '/h-run.sh')


def environment(*, cpu=False, token=None):
    return files.environment(RUNTIME, TOKEN_KEY, cpu=cpu, token=token)


def slot_context(endpoint):
    need(endpoint in (LAN, TRIAL), 'Unreviewed HY4 endpoint')
    return CTX


def argv(case, endpoint):
    need(case == CASE, 'Unreviewed HY4 recipe')
    ctx = slot_context(endpoint)
    host, port = endpoint
    # One merged trunk. --ple appends only the GSQ publisher's separate table.
    # HY4 needs unified KV for multiple sequences. A 1M pool would NOT suffice.
    return [str(ENGINE), '-m', str(A.WEIGHTS / A.FIRST), '--ple', str(A.WEIGHTS / A.ENGRAM),
            '--mmproj', str(A.WEIGHTS / A.VISION), '--no-mmproj-offload', '--image-max-tokens', '4096',
            '--alias', PROFILE, '--host', host, '--port', str(port),
            '--cors-origins', 'localhost' if endpoint == TRIAL else f'http://{host}:{port}',
            '--no-ui-mcp-proxy', '--no-slots', '--metrics', '--jinja',
            '--chat-template-file', str(CHAT), '--reasoning-format', 'deepseek',
            '--temp', '0.9', '--top-p', '1', '--min-p', '0', '--top-k', '0', '--predict', '-1',
            '--fit', 'off', '--load-mode', 'mmap', '--lazy-mode', 'auto', '--no-repack',
            '--gpu-layers', 'all', '--split-mode', 'layer', '--tensor-split', '12,11,10,10',
            '--override-tensor', PLACEMENT, '--no-op-offload',
            '--ctx-size', str(ctx * SLOTS), '--parallel', str(SLOTS), '--kv-unified',
            '--kv-unified-per-slot', str(ctx), '--no-kv-unified-preempt', '--no-context-shift',
            '--flash-attn', 'on', '--cache-type-k', KV_TYPE, '--cache-type-v', KV_TYPE, '--cache-ram', '0',
            '--no-cache-idle-slots', '--batch-size', '512', '--ubatch-size', '32',
            '--threads', '6', '--threads-batch', '6',
            '--spec-type', 'none', '--no-warmup', '--log-colors', 'off']


def contract(*, expires=None):
    trial = expires is not None
    policies = source_hashes(POLICIES, digest)
    need(policies['scripts/hy41-pool.patch'] == PATCH, 'HY4 engine patch differs')
    grant = {'schema': 1, 'phase': 'hive-commissioning' if trial else 'normal-hive', 'profile': PROFILE,
             'repository': A.REPOSITORY, 'revision': A.REVISION, 'adapter': A.ADAPTER,
             'adapter_revision': A.ADAPTER_REVISION, 'commit': COMMIT, 'case': CASE,
             'argv': argv(CASE, TRIAL if trial else LAN),
             'runtime_seal_sha256': digest(SEAL), 'models': {k: list(v) for k, v in A.PINS.items()},
             'chat_template_sha256': template.SHA256, 'policy_sha256': policies}
    if trial:
        need(type(expires) is int and 0 < expires - time.monotonic() <= 1800, 'HY4 commissioning deadline invalid')
        boot = Path('/proc/sys/kernel/random/boot_id').read_bytes()
        grant.update(expires_monotonic=expires, boot_sha256=hashlib.sha256(boot).hexdigest())
    return grant


def authorize_activation():
    trial = TRIAL_APPROVAL.exists() or TRIAL_APPROVAL.is_symlink()
    need(not trial or not (APPROVAL.exists() or APPROVAL.is_symlink()), 'Conflicting HY4 grants')
    grant = checked_json(TRIAL_APPROVAL if trial else APPROVAL)
    need(isinstance(grant, dict), 'Expected a data-only HY4 permission')
    expires = grant.get('expires_monotonic') if trial else None
    need((not trial or type(expires) is int) and grant == contract(expires=expires), 'HY4 locked: no exact permission')
    return grant


def check_start_ram(meminfo):
    # Leave room for the working set, CPU vision, embeddings and metadata.
    # File-backed Engram rows may be evicted; do not mlock the 118 GiB table.
    available = [int(line.split()[1]) for line in meminfo.splitlines() if line.startswith('MemAvailable:')]
    need(len(available) == 1 and available[0] >= 112 * 1024**2, 'HY4 GSQ needs at least 112 GiB available at startup')


def preflight(*, offline=False, full=False, case=None):
    need(case in (None, CASE), 'HY4 preflight recipe differs')
    need(files.checked_file(CHAT, 0).st_size < 65536 and digest(CHAT) == template.SHA256,
         'HY4 chat template seal differs')
    if not offline:
        authorize_activation()
    need(checked_json(SEAL) == {'commit': COMMIT, 'patch': PATCH, 'sha256': files.runtime_hashes(RUNTIME)},
         'HY4 runtime seal differs')
    code = 'import sys; from localllm.models.hy41.assets import verify; verify(full=sys.argv[1] == "full")'
    subprocess.run(['/usr/bin/nice', '-n', '19', '/usr/bin/ionice', '-c', '3', '/usr/bin/python3', '-B',
                    '-c', code, 'full' if full else 'sizes'], cwd=REPO,
                   env=environment(cpu=True), user=1000, group=1000, extra_groups=[], timeout=600, check=True)
    # Only the real supervisor's full startup check runs after the previous model drained.
    if full and not offline:
        check_start_ram(Path('/proc/meminfo').read_text())
