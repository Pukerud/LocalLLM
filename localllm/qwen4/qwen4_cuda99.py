"""One isolated Qwen4 v0.2.47 CUDA 12 release. No updater, draft, model or service writes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile

from localllm.core.engine_safety import SafetyError
from localllm.qwen4 import qwen4_cuda74 as base, qwen4_cuda89 as prior
from localllm.qwen4.fetch_qwen4_heretic_q8 import FOLDER

VERSION = '0.1.99'
SOURCE = '03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3'
TAG = 'v0.2.47'
CASE = 'quad-4-cuda99-overlap'
CASES = (CASE,)
ROOT = FOLDER.parent / 'cuda99-20261230'
RELEASE = ROOT / 'release'
PAYLOAD = ROOT / 'payload'
FRONTEND = ROOT / 'terminal-owned'
ENGINE = PAYLOAD / 'strata'
ASSET = 'strata-q4-lite-0.1.99-linux-x86_64-cuda-cuda12.tar.gz'
CONTROL = 'strata-control-0.1.99-linux-x86_64.tar.gz'
FEED_SHA256 = '27646acfcf9501923d771058ba9459765a9a416aa50b95b44634a8e237fc14a6'
MANIFEST_SHA256 = 'cb9d18929f644cde727e431b4e9cffbffddd0cde5e64dc3e830f4331dfc2a99b'
ENGINE_SHA256 = '43766f984e1243dcbe1690176b6a57fc4ebc6626991f51ccc98a01e8098743da'
ASSETS = {ASSET: (1305443370, 'ea3c0ed545b952d575aa20bc95902a8c4086c39e03cd7c25038748454e3f6e85'),
          CONTROL: (97434847, '504921c9c8ca5d14fdffc2a4e6e9547a57ae09312ceca32c1c6e05c40e5c2fd5')}
CONTROL_TREE = '4e5d9c064de4d6af98b7945690866fa0b69394752954c948d2bef8cfa22b6b17'
FRONTEND_TREE = 'cbc18df877f6a4db674d033efba0ab33ae12b2cacca74829082f3bd3968e3749'
PREIMAGES = {
    'serve/server.py': 'c7d130c729186f76d8709c68cf5e89c3360d5f33cfa359f6fbc8933385b6822d',
    'serve/server_parts/engines.py': 'd18b91ff4fe2ca42369fbb1cdd5f87e4d4735789c6f0fabe7a8ff27debdd97d9',
    'strata_control/engine_component.py': '2f0e2173edc85dbe837998230b19729ae64c08834a8b00732c8a762f011420e7',
    'strata_control/tune_machine.py': '385b1934c4a0252f9111cd460bfba507831935f8a39c3f03fdf909f902873dec',
}


def require(ok, reason):
    if not ok:
        raise SafetyError('Qwen4 .99: ' + reason)


def patched(name, data):
    """Reapply the external owner guards, and refuse N8 substitution on first-start failure."""
    require(hashlib.sha256(data).hexdigest() == PREIMAGES[name], 'Control source changed')
    edits = prior.PATCHES[name][1]
    if name == 'serve/server.py':
        restart = '        info = dict(self.info)\n        prev_rc = '
        rollback = '        rolled = _try_rollback_unproven_first_start('
        edits = ((restart, prior.GUARD + restart), *edits[1:],
                 (rollback, '        if os.environ.get("STRATA_EXTERNAL_LIFECYCLE") == "1":\n            raise\n' + rollback))
    for old, new in edits:
        require(data.count(old.encode()) == 1, 'non-unique Control edit')
        data = data.replace(old.encode(), new.encode())
    compile(data, name, 'exec')
    return data


def claim_path(grant):
    digest = hashlib.sha256(json.dumps(grant, sort_keys=True).encode()).hexdigest()
    return Path('/run') / ('localllm-qwen4-cuda99-attempt-' + digest)


def attempt(grant, token_hash, *, create=False):
    """One stock start per permission, including if Hive cycles during the trial."""
    from localllm.core import hosting_lifecycle as H
    from localllm.hive import switch_status as status
    from localllm.qwen4 import qwen4_heretic_profile as P
    require(grant['case'] == CASE and grant['phase'] == 'hive-commissioning', 'not this trial')
    marker = H.RUN.lstat()
    require(stat.S_ISREG(marker.st_mode) and not marker.st_uid and not marker.st_mode & 0o022 and
            marker.st_nlink == 1 and not os.path.lexists(H.STOP), 'untrusted RUN')
    proof = hashlib.sha256(json.dumps([status.stamp(marker), token_hash]).encode()).hexdigest().encode()
    path = claim_path(grant)
    if create:
        require(os.geteuid() == 0 and status.checkpoint(P.PROFILE) is not None, 'no real stock run')
        with path.open('xb') as f:
            os.fchmod(f.fileno(), 0o644)
            f.write(proof)
            f.flush()
            os.fsync(f.fileno())
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_uid == 0 and info.st_nlink == 1 and
            stat.S_IMODE(info.st_mode) == 0o644 and info.st_size == len(proof) and path.read_bytes() == proof and
            info.st_ctime_ns >= marker.st_ctime_ns and status.stamp(H.RUN.lstat()) == status.stamp(marker),
            'changed run or launch identity')


def checked_payload(*, full=False):
    prior.check(ROOT, True)
    require(ROOT.resolve(strict=True) == ROOT, 'noncanonical release root')
    files = prior.inventory(PAYLOAD)
    manifest = PAYLOAD / 'engine-component.json'
    require(files.get(manifest.name, 65537) <= 65536 and base.digest(manifest) == MANIFEST_SHA256, 'manifest')
    entries = {q['path']: q for q in json.loads(manifest.read_bytes())['files']}
    require(entries['strata']['sha256'] == ENGINE_SHA256 and set(files) == set(entries) | {manifest.name}, 'coverage')
    for name, row in entries.items():
        require(files[name] == row['bytes'] and (not full or base.digest(PAYLOAD / name) == row['sha256']), name)
    require(prior.fingerprint(FRONTEND) == FRONTEND_TREE, 'Control changed')


def stage():
    """CPU only; fixed files from the publisher's signed feed into two new directories."""
    prior.cpu_only()
    from localllm.qwen4 import qwen4_heretic_profile as profile
    sys.path.insert(0, str(profile.SOURCE))
    from strata_control import signing, engine_component
    os.umask(0o077)
    prior.check(ROOT, True)
    prior.check(RELEASE, True)
    require(RELEASE.resolve(strict=True) == RELEASE, 'noncanonical intake')
    keys = signing.load_trusted_keys(environ={})
    data = (RELEASE / 'strata-feed.json').read_bytes()
    signature = json.loads((RELEASE / 'strata-feed.json.sig').read_bytes())
    require(hashlib.sha256(data).hexdigest() == FEED_SHA256 and
            signing.verify_bytes(keys, data, signature) == base.SIGNER, 'feed signature')
    feed = json.loads(data)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for name, dest, group in ((CONTROL, FRONTEND, 'control'), (ASSET, PAYLOAD, 'shape_engines')):
            require(not os.path.lexists(dest), 'destination already exists')
            row, = [p for p in feed[group]['packages'] if p['url'] == name]
            archive = RELEASE / name
            require((prior.check(archive), base.digest(archive)) == ASSETS[name] == (row['size'], row['sha256']), name)
            out = Path(tmp) / dest.name
            out.mkdir()
            with tarfile.open(archive, 'r|gz') as stream:
                for member in stream:
                    rel = Path(member.name)
                    require(rel.parts and not rel.is_absolute() and '..' not in rel.parts, 'archive path')
                    if member.isdir() or (name == CONTROL and rel.parts[0] in (
                            'python', 'bin', 'bench', 'third_party', 'metal', 'docs', 'ref')):
                        continue
                    require(member.isreg(), 'nonregular payload')
                    path = out / rel
                    path.parent.mkdir(exist_ok=True, parents=True)
                    with path.open('xb') as f:
                        shutil.copyfileobj(stream.extractfile(member), f, 1048576)
                    path.chmod(0o700 if member.mode & 0o111 else 0o600)
            if name == CONTROL:
                require(prior.fingerprint(out) == CONTROL_TREE, 'original Control')
                for key in PREIMAGES:
                    path = out / key
                    path.write_bytes(patched(key, path.read_bytes()))
                require(prior.fingerprint(out) == FRONTEND_TREE, 'external Control')
            else:
                p = out / 'engine-component.json'
                m = json.loads(p.read_bytes())
                require(base.digest(p) == MANIFEST_SHA256 == row['manifest_sha256'] and
                        signing.verify_bytes(keys, engine_component.signing_payload(m), m['signature']) == base.SIGNER,
                        'component signature')
        for dest in (PAYLOAD, FRONTEND):
            require(not os.path.lexists(dest), 'release appeared')
            (Path(tmp) / dest.name).rename(dest)
    checked_payload(full=True)


def cpu_probe(environment):
    prior.cpu_only()
    require(environment.get('CUDA_VISIBLE_DEVICES') == '', 'GPU-visible probe')
    for option, expected in (('--geometry', 'q4_lite'), ('--version', 'strata ' + VERSION)):
        out = subprocess.check_output([ENGINE, option], cwd=ROOT, timeout=12, text=True,
                                      env=dict(environment, LD_LIBRARY_PATH=str(PAYLOAD)))
        require(out.strip() == expected, 'metadata')


def configure(cfg):
    require((cfg['host'], cfg['port']) == ('127.0.0.1', 18080), 'loopback only')
    require(cfg['gpu'] == [0, 1, 3, 2] and cfg['parallel'] == 4 and cfg['layer_split'] == '8,20,32' and
            cfg['drafting'] == 'off' and not cfg['vision']['gpu'], 'wrong reference')
    # No automatic mapping (disables concurrent prefill), draft, precision or KV changes.
    env = dict(cfg['env'], STRATA_RTX30_Q4_EXACT='1', STRATA_KV_GROW='0', STRATA_KQP_CUDA_FAST='0',
               STRATA_PF_GEMM_W8A8='0', STRATA_PA_I8_TR='0')
    return dict(cfg, exe=str(ENGINE), cwd=str(FRONTEND), lib_dirs=[str(PAYLOAD)], env=env, draft_costs=False)
