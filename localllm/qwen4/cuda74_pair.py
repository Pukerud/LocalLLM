"""Isolated .74 source pair. No grant writer, normal profile, or standalone path."""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import time

from localllm.core import engine_safety as E
from localllm.qwen4 import qwen4_cuda74 as stock

VERSION, SOURCE = stock.VERSION, stock.SOURCE
BUNDLE = '87311dd3375f5405abe5b1a028767b67528667f7fa5e35907ce416fef901c80f'
# Never change permissions on (or write through) the stock runtimes directory.
ROOT = Path('/home/user/.local/share') / ('qwen4-74-sm86-' + BUNDLE[:16])
REFERENCE, EXPERIMENT = CASES = ('quad-4-cuda74-reference', 'quad-4-cuda74-direct')
ARMS = {REFERENCE: 'reference', EXPERIMENT: 'experiment'}
ENGINES = {
    REFERENCE: (59435376, '398e6a09115baf7248d322fc608f87e65ddb2e23b9883b9b89ac63046bc47d46'),
    EXPERIMENT: (59473584, 'ece09cc63b15c7fad695558b0a86d3ab88fe807f8c6f9fd8e27a2a4d3f976a67'),
}
NOTICES = {'LICENSE':1093, 'LICENSE.ggml':1078, 'strata-static-components.txt':4867, 'nvidia-cuda-runtime.txt':137241}
PERMISSION = Path('/var/lib/localllm-strata/approvals/qwen4-heretic-74-sm86-pair.json')
OTHER = PERMISSION.with_name('qwen4-heretic-v0199-loopback-20261230.json')
PENDING = Path('/run/hostllm-hy41-to-qwen4.pending')
# These six pinned policy files differ from the normal 32c68dc controller.
# Compare the untouched normal grant against the complete original contract,
# never against a regenerated permission for the experimental controller.
STOCK_POLICY = {
    'localllm/qwen4/qwen4_heretic_profile.py': '3a9398250e99865d0edcbed2db09b42dfcd60db42935a3982e1270a7e100832b',
    'localllm/qwen4/qwen4_heretic_strata_launcher.py': 'db7c97c1128b6f26f2487060e05c58289534ec6173f770713f18f75c5881084d',
    'localllm/qwen4/qwen4_hive_supervisor.py': 'ea0df35a30b5378a8d9e77132fa52c28f49a338d1199d12ef9758f7a8b9b6252',
    'localllm/core/engine_safety.py': '95cfd54a2a894b221c216a1918c24b8c30880912f70a6972e37fcd7f11b8b282',
    'localllm/strata/strata_launcher.py': '84b4b0ac58d2079450f9142345da09430f96b1ef7bf5daa716c2589c7c8d36bf',
    'localllm/qwen4/qwen4_release_compare.py': '3d5fb26a752606f734279a83eebdcd5bf9fc46c1adc32e69d8c0b841d60161bd',
}


def require(ok, message):
    if not ok:
        raise E.SafetyError('Qwen4 .74 source pair: '+message)


def engine(case):
    require(case in CASES, 'unknown arm')
    return ROOT/ARMS[case]/'strata'


def configure(case, cfg):
    require(cfg['exe'] == str(stock.ENGINE) and cfg['cwd'] == str(stock.FRONTEND) and
            (cfg['host'],cfg['port'],cfg['parallel']) == ('127.0.0.1',18080,4) and
            cfg['drafting'] == 'off' and cfg['env']['STRATA_Q4_OPT'] == '1' and
            cfg['sampling'] == {'temperature':1.0, 'top_p':.95, 'top_k':20}, 'not the stock loopback recipe')
    return dict(cfg, exe=str(engine(case)))


def _check(path, mode, size=None, digest=None):
    st = path.lstat()
    require(st.st_uid == 1000 and path.resolve(strict=True) == path and st.st_mode == mode, 'unsafe '+path.name)
    if size is not None:
        require(st.st_nlink == 1 and st.st_size == size, 'size/links '+path.name)
        if digest is not None:
            require(stock.digest(path) == digest and path.lstat().st_ctime_ns == st.st_ctime_ns, 'bytes '+path.name)


def checked_payload(*, full=False):
    for parent in ROOT.parents:
        st = parent.lstat()
        require(stat.S_ISDIR(st.st_mode) and st.st_uid in (0, 1000) and not st.st_mode & 0o022,
                'unsafe package parent')
    _check(ROOT, stat.S_IFDIR | 0o700)
    require({p.name for p in ROOT.iterdir()} == set(NOTICES) | set(ARMS.values()) | {'pair.json'}, 'inventory')
    manifest = ROOT/'pair.json'
    _check(manifest, stat.S_IFREG | 0o600, 1175, BUNDLE)
    raw = manifest.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == BUNDLE, 'manifest changed')
    desc = json.loads(raw)
    require(desc['signed_release'] is False and desc['activation_allowed'] is False and
            desc['source'] == SOURCE and desc['version'] == VERSION and desc['geometry'] == 'q4_lite' and
            desc['cuda_arch'] == '86-real' and set(desc['notices']) == set(NOTICES), 'wrong build')
    for name, size in NOTICES.items():
        _check(ROOT/name, stat.S_IFREG | 0o600, size, desc['notices'][name])
    for case in CASES:
        path = engine(case)
        _check(path.parent, stat.S_IFDIR | 0o700)
        require(list(path.parent.iterdir()) == [path], 'engine directory')
        size, digest = ENGINES[case]
        row = desc['engines'][ARMS[case]]
        require((row['bytes'], row['sha256']) == (size,digest), 'unmatched arm')
        _check(path, stat.S_IFREG | 0o700, size, digest if full else None)


def cpu_probe(case):
    from localllm.qwen4 import qwen4_heretic_profile as P
    require(os.getuid() == os.geteuid() == 1000 and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'devices not hidden')
    checked_payload(full=True)
    env = dict(P.cpu_environment(), NVIDIA_VISIBLE_DEVICES='void', LD_LIBRARY_PATH=str(P.TOOLKIT/'lib64'))
    for args, want in [(('--version',), 'strata '+VERSION), (('--geometry',), 'q4_lite'),
                       (('--families',), 'qwen4exp qwen35moe'), (('--expert-support','8,8,2048,512'), 'supported')]:
        res = subprocess.run([engine(case), *args], check=True, capture_output=True, text=True,
                             timeout=8, cwd=ROOT, env=env, stdin=subprocess.DEVNULL)
        require(res.stdout.strip() == want and not res.stderr, 'native metadata '+args[0])


def verify_process(case, proc, environment, cfg):
    """Pin the open executable, not just its path. Reject extra tuning variables."""
    from localllm.qwen4 import qwen4_heretic_profile as P
    require(cfg == P.configuration(case,trial=True) and proc['uid'] == 1000 and
            proc['exe'] == cfg['exe'] and E.proc(proc['pid']) == proc, 'native owner changed')
    path = engine(case)
    running = Path('/proc')/str(proc['pid'])/'exe'
    require(running.samefile(path) and stock.digest(running) == ENGINES[case][1] and
            E.proc(proc['pid']) == proc and running.samefile(path), 'wrong executable bytes')
    expected = P.serving_environment(P.case_state(case,True))
    expected.update(cfg['env'], STRATA_OFFLINE='1', STRATA_BATCH_TELEMETRY='1',
                    CUDA_VISIBLE_DEVICES=','.join(map(str,cfg['gpu'])))
    seen = set()
    for item in environment:
        if not item:
            continue
        key, sep, value = item.partition(b'=')
        require(sep and key not in seen, 'duplicate or malformed environment')
        seen.add(key)
        if key.startswith((b'STRATA_',b'CUDA_',b'NVIDIA_',b'CUBLAS_',b'LD_')):
            if key == b'LD_LIBRARY_PATH':
                require(value.split(b':') in ([os.fsencode(P.TOOLKIT/'lib64')]*n for n in (1,2)), 'library search path')
            else:
                require(expected.get(key.decode('ascii')) == value.decode('ascii'), 'unapproved native setting')
    require(b'LD_LIBRARY_PATH' in seen and all(f'{k}={v}'.encode() in environment for k,v in cfg['env'].items()),
            'missing release environment')


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False)+'\n').encode()


def commissioning(case, deadline, boot):
    from localllm.qwen4 import qwen4_heretic_profile as P
    from localllm.layout import source_hashes
    require(case in CASES and type(deadline) is int and boot == P.boot(), 'scope/boot')
    original = P.contract(stock.OVERLAP)
    require(STOCK_POLICY.keys() <= original['policy'].keys(), 'incomplete normal policy')
    policy = dict(original['policy'])
    policy.update(source_hashes(('localllm/qwen4/cuda74_pair.py','localllm/hive/switch_status.py',
                                 'localllm/qwen4/cuda74_pair_limits.py'), P.F.digest, repo=P.REPO))
    original['policy'].update(STOCK_POLICY)
    require(canonical(P.checked_json(P.APPROVAL,0)) == canonical(original), 'normal rollback grant differs')
    return dict(scope='QWEN4-HERETIC-Q8-74-SM86-LOOPBACK', phase='hive-commissioning', case=case,
                boot=boot, deadline_monotonic=deadline, owner_uid=1000, lease_id=None,
                reference_sha256=P.F.digest(P.APPROVAL), manifest_sha256=original['manifest_sha256'],
                runtime_source=SOURCE, bundle_sha256=BUNDLE, engine_sha256=ENGINES[case][1],
                configurations={case:P.configuration(case,trial=True)}, policy=policy)


def verify(grant):
    from localllm.qwen4 import qwen4_heretic_profile as P
    case, until = grant['case'], grant['deadline_monotonic']
    now = time.monotonic()
    require(type(until) is int and now < until <= now+1800, 'invalid window')
    expected = commissioning(case,until,P.boot())
    require(canonical(expected) == canonical(grant) == PERMISSION.read_bytes(), 'noncanonical permission')
    require(not any(os.path.lexists(p) for p in (P.TRIAL_APPROVAL,OTHER,PENDING)), 'coordination conflict')
    return expected


def claim_path(grant):
    # Changing a deadline or even relaunching the same permission cannot buy
    # another attempt at this arm on this boot. The sibling has its own claim.
    return Path('/run') / ('localllm-qwen4-sm86-'+BUNDLE+'-'+ARMS[grant['case']])


def attempt(grant, token_hash, *, create=False):
    from localllm.core import hosting_lifecycle as H
    from localllm.hive import switch_status as status
    from localllm.qwen4 import qwen4_heretic_profile as P
    require(grant['phase'] == 'hive-commissioning' and grant['case'] in CASES and
            re.fullmatch('[a-f0-9]{64}', token_hash) and verify(grant) == grant, 'unbound identity')
    mark = status.checkpoint(P.PROFILE)
    run = H.RUN.lstat()
    permit = PERMISSION.lstat()
    require(mark and mark[1] == status.stamp(run) and stat.S_ISREG(run.st_mode) and not run.st_uid and
            run.st_nlink == 1 and not run.st_mode & 0o022 and run.st_ctime_ns >= permit.st_ctime_ns and
            stat.S_ISREG(permit.st_mode) and not permit.st_uid and permit.st_nlink == 1 and
            stat.S_IMODE(permit.st_mode) == 0o644, 'untrusted or earlier RUN')
    proof = hashlib.sha256(canonical([grant,status.stamp(permit),mark,token_hash])).hexdigest().encode()
    path = claim_path(grant)
    if create:
        require(os.geteuid() == 0, 'only the stock supervisor may consume a permission')
        with path.open('xb') as f:
            os.fchmod(f.fileno(), 0o644)
            f.write(proof)
            f.flush()
            os.fsync(f.fileno())
    st = path.lstat()
    require(st.st_mode == stat.S_IFREG | 0o644 and st.st_uid == 0 and st.st_nlink == 1 and
            st.st_size == len(proof) and st.st_ctime_ns >= run.st_ctime_ns and path.read_bytes() == proof and
            status.stamp(PERMISSION.lstat()) == status.stamp(permit) and status.checkpoint(P.PROFILE) == mark,
            'changed owner, RUN or permission')
