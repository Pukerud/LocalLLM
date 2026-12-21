"""Strata v0.2.37: signed CUDA12 GGUF engine and matching Control, without self-update.

Only reviewed four-card Qwen4 splits. No permission, service or selector writes.
The application bundles its own Python; we use the existing pinned local Python
and CPU vision reader. Keep the previous releases and their state independent.
"""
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
from localllm.qwen4 import qwen4_cuda74 as old

VERSION = '0.1.89'
TAG = 'v0.2.37'
SOURCE = '7c98495a367b22cd968bb46f0a474058dbaf377b'
ROOT = old.ROOT.parent / '0.1.89-qwen4-cuda12-20261221'
PAYLOAD = ROOT / 'payload'
ENGINE = PAYLOAD / 'strata'
FRONTEND = ROOT / 'terminal-owned'
RELEASE = ROOT / 'release'
OVERLAP = 'quad-4-cuda89-exact'
NATIVE = 'quad-4-cuda89-engine'
# New-engine trials use the same Control, full host arena, GPUs and isolated
# engine-only namespace. These recipes do not accept caller-supplied flags.
# Values: layer boundaries, prefill cap, pipeline cost ratio, batch kernels,
# maximum prompt-lookup verify window (zero leaves the stock policy alone).
FUSED = 'quad-4-cuda89-fused'
BALANCED = 'quad-4-cuda89-balanced'
SMALL = 'quad-4-cuda89-pf1024'
BATCH = 'quad-4-cuda89-batch'
PIPE = 'quad-4-cuda89-pipe3072'
LOOKUP = 'quad-4-cuda89-lookup6'
COMPAT = 'quad-4-cuda89-compat'
# nv_defaults.cpp adds these independently of RTX30_Q4_EXACT on SM86.
# Isolate the group on the balanced split; no claim of bitwise .74 parity.
AMPERE_ADDITIONS = ('KQP_CUDA', 'HC_BF16TC', 'K256_CPASYNC', 'DQ_FAST',
                    'Q8_V70', 'MMVQ_IL_86Q', 'ATTN_PF', 'UC_SWZ')
TUNING = {
    FUSED:    ('8,20,32',  2048,    0, False, 0),
    BALANCED: ('9,20,31',  2048,    0, False, 0),
    SMALL:    ('9,20,31',  1024,    0, False, 0),
    BATCH:    ('9,20,31',  2048,    0, True,  0),
    PIPE:     ('10,20,30', 3072, 1024, True,  0),
    LOOKUP:   ('9,20,31',  2048,    0, True,  6),
    COMPAT:   ('9,20,31',  2048,    0, False, 0),
}
ENGINE_ONLY = (NATIVE, *TUNING)
CASES = (OVERLAP, *ENGINE_ONLY)
RETAINED_CONTROL = '59918f2d714d70af3285e2274cb3ad87d3ddf9d73a2680d2a48e4ae21ffdbd03'
FEED_SHA256 = '20ce54b25060fc396cab0534047ca08b620e32202a6376fa2ca600273d8bac2b'
MANIFEST_SHA256 = 'b037d4d4904b92b090fffd4f78bcca4b3be73aef7361b22b5ddec4591dc88d52'
ENGINE_SHA256 = 'bd54eb7a921b7cad3471e3f8527338870cc56d55d9d09c7ac35f5d03a7586181'
ASSET = 'strata-q4-lite-0.1.89-linux-x86_64-cuda-cuda12.tar.gz'
CONTROL = 'strata-control-0.1.89-linux-x86_64.tar.gz'
ASSETS = {ASSET: (925376688, '9c149d303920f76c4f6bb6a982fd46787a8953e51d5d6ed1d6692a8e5af4b1b4'),
          CONTROL: (97029606, 'f76fff2b277b762dfcae1237a57a59d3e19999c2263652c3d63dec3be849d5c4')}
CONTROL_TREE = '07cf4c12c5ba7ab3377ffe8e89a8da905fe40b3c9d21edbf28b22c3bc5644f45'
FRONTEND_TREE = 'ea6a5c4bedb2db54555e5ad2e9bdebde937bccdd20a7ab4f8eef870d77bfd1df'
# These are the only edits to Control. Isolate short read-only metadata probes,
# not the vision or inference children. Require explicit external lifecycle for
# reload. Fail rather than silently dropping vision, retrying or changing model.
REFUSE = 'Engine restart requires a fresh HostLLM/Hive ownership, rental and hardware check'
GUARD = '        if os.environ.get("STRATA_EXTERNAL_LIFECYCLE") == "1":\n            raise EngineDied("'+REFUSE+'")\n'
POST = '            if path == "/settings":\n                self._settings()'
PATCHES = {
    'serve/server.py': ('982fce94f7ad1fef74da53541b83b0e5ffea039f73ddf2d25cf05f3373539535', (
        ('        info = dict(self.info)\n        self.starting = True ', GUARD+'        info = dict(self.info)\n        self.starting = True '),
        ('        hook_failed = None\n        if self.before_load:', GUARD+'        hook_failed = None\n        if self.before_load:'),
        (POST, '            if (os.environ.get("STRATA_EXTERNAL_LIFECYCLE") == "1" and\n'
               '                    path in ("/load", "/unload", "/v1/load", "/v1/unload", "/v1/vram", "/config")):\n'
               '                self._json(409, {"error": {"type": "server_error", "message": "'+REFUSE+'"}})\n'
               '                return\n'+POST),
        ('retry_args=mtp_retry_args(cfg, exe, extra or None), retry_vram_args=nodraft_retry_args(cfg, exe, extra or None),',
         'retry_args=None, retry_vram_args=None,'),
        ('                cfg = text_only_after_reader_failure(cfg, e)\n                vision = None',
         '                raise RuntimeError("Required Qwen4 BF16 vision unavailable") from e'),
    )),
    'serve/server_parts/engines.py': ('4418d927763a9330d9e071e22e1093f5b701b8bdcac6dd7c0d81bd030022d463', (
        ('errors="replace", timeout=10)\n            cards =', 'errors="replace", timeout=10, start_new_session=True)\n            cards ='),
    )),
    'strata_control/engine_component.py': ('b166e2c455baf7f67d15214342f1db43445fe62c8066c07f24aec467503ae5af', (
        ('[tool, *command[1:]], capture_output=True, timeout=8,', '[tool, *command[1:]], start_new_session=True, capture_output=True, timeout=8,'),
        ('[tool, f"--query-gpu={field_name}", "--format=csv,noheader"], capture_output=True,',
         '[tool, f"--query-gpu={field_name}", "--format=csv,noheader"], start_new_session=True, capture_output=True,'),
    )),
    'strata_control/tune_machine.py': ('311a8d456d8eefb09090294e15fe25966b7eda31da3893fdcfb1e25b76cb714f', (
        ('subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout)',
         'subprocess.run(argv, start_new_session=True, capture_output=True, text=True, errors="replace", timeout=timeout)'),
    )),
}


def require(ok, msg):
    if not ok:
        raise SafetyError('Qwen4 0.1.89: '+msg)


def patched(name, data):
    before, edits = PATCHES[name]
    require(hashlib.sha256(data).hexdigest() == before, 'Control preimage differs: '+name)
    for a,b in edits:
        require(data.count(a.encode()) == 1, 'Control patch anchor differs: '+name)
        data = data.replace(a.encode(), b.encode())
    compile(data, name, 'exec')
    return data


def check(path, directory=False):
    s = path.lstat()
    kind = stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode) and s.st_nlink == 1
    require(kind and s.st_uid == 1000 and not s.st_mode & 0o022, 'unsafe entry: '+path.name)
    return s.st_size


def inventory(folder):
    check(folder, True)
    files = {}
    for p in folder.rglob('*'):
        if p.is_dir():
            check(p, True)
        else:
            files[p.relative_to(folder).as_posix()] = check(p)
    return files


def fingerprint(folder):
    rows = sorted((name, size, old.digest(folder/name)) for name,size in inventory(folder).items())
    return hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()


def checked_payload(*, full=False):
    check(ROOT, True)
    require(not any(x.is_symlink() for x in ROOT.parents), 'noncanonical root')
    files = inventory(PAYLOAD)
    path = PAYLOAD/'engine-component.json'
    require(files.get(path.name, 65537) <= 65536 and old.digest(path) == MANIFEST_SHA256, 'manifest differs')
    entries = {f['path']:f for f in json.loads(path.read_bytes())['files']}
    require(entries['strata']['sha256'] == ENGINE_SHA256 and set(files) == set(entries) | {path.name}, 'unexpected payload')
    for name,f in entries.items():
        require(files[name] == f['bytes'] and (not full or old.digest(PAYLOAD/name) == f['sha256']), 'payload differs: '+name)
    require(fingerprint(FRONTEND) == FRONTEND_TREE, 'private Control tree changed')


def cpu_only():
    require(os.geteuid()==1000 and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and sys.platform.startswith('linux'),
            'requires GPU-hidden UID1000 on Linux')


def cpu_probe(environment, *, case=OVERLAP):
    cpu_only()
    require(case in CASES and environment.get('CUDA_VISIBLE_DEVICES') == '', 'invalid offline probe')
    from localllm.qwen4 import qwen4_heretic_profile as P
    libraries = P.TOOLKIT/'lib64' if case in ENGINE_ONLY else PAYLOAD
    for flag, value in (('--version','strata '+VERSION),('--geometry','q4_lite')):
        z = subprocess.run([ENGINE,flag], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True,
                           env=dict(environment, LD_LIBRARY_PATH=str(libraries)))
        require(z.stdout.strip()==value, 'unexpected native metadata')


def stage():
    """GPU-hidden extraction from the two signed release archives. No installs or network access."""
    cpu_only()
    from localllm.qwen4 import qwen4_heretic_profile as P
    sys.path.insert(0,str(P.SOURCE))
    from strata_control import signing, engine_component
    check(ROOT, True); check(RELEASE, True)
    os.umask(0o077)
    feed = (RELEASE/'strata-feed.json').read_bytes()
    keys = signing.load_trusted_keys(environ={})
    require(hashlib.sha256(feed).hexdigest()==FEED_SHA256 and
            signing.verify_bytes(keys,feed,json.loads((RELEASE/'strata-feed.json.sig').read_bytes()))==old.SIGNER, 'feed differs')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for name,dest,group in ((CONTROL,FRONTEND,'control'), (ASSET,PAYLOAD,'shape_engines')):
            require(not os.path.lexists(dest), 'destination exists')
            row, = [q for q in json.loads(feed)[group]['packages'] if q['url']==name]
            archive = RELEASE/name
            require((check(archive),old.digest(archive)) == ASSETS[name] == (row['size'],row['sha256']), 'archive differs')
            out = Path(tmp)/dest.name; out.mkdir()
            with tarfile.open(archive,'r|gz') as tf:
                for m in tf:
                    rel=Path(m.name)
                    require(not rel.is_absolute() and '..' not in rel.parts and rel.parts, 'archive path')
                    if m.isdir() or (name == CONTROL and rel.parts[0] in ('python','bin','bench','third_party','metal','docs','ref')):
                        continue
                    require(m.isreg(), 'nonregular archive entry')
                    path = out/rel; path.parent.mkdir(exist_ok=True, parents=True)
                    with path.open('xb') as f:
                        shutil.copyfileobj(tf.extractfile(m), f, 1048576)
                    path.chmod(0o700 if m.mode & 0o111 else 0o600)
            if name == CONTROL:
                require(fingerprint(out)==CONTROL_TREE,'Control source')
                for key in PATCHES:
                    p=out/key; p.write_bytes(patched(key,p.read_bytes()))
                require(fingerprint(out)==FRONTEND_TREE,'Control overlay')
            else:
                p=out/'engine-component.json'; manifest=json.loads(p.read_bytes())
                require(old.digest(p)==MANIFEST_SHA256==row['manifest_sha256'] and
                        signing.verify_bytes(keys,engine_component.signing_payload(manifest),manifest['signature'])==old.SIGNER,
                        'component signature')
        for dest in (PAYLOAD,FRONTEND):
            (Path(tmp)/dest.name).rename(dest)
    checked_payload(full=True)


def recipe(base, case):
    require(case in CASES, 'unknown release profile')
    if case not in TUNING:
        return base
    cuts, cap, _, _, _ = TUNING[case]
    slots, groups, _, resident, _, spec, draft, overlap = base
    return slots, groups, cap, resident, cuts, spec, draft, overlap


def configure(base, case):
    # The engine-only comparison keeps the original host arena and frontend.
    # A mapped GGUF saves RAM but disables concurrent pipelined reads here.
    require(case in CASES, 'unknown release profile')
    env = dict(base['env'], STRATA_RTX30_Q4_EXACT='1', STRATA_KV_GROW='0',
               STRATA_KQP_CUDA_FAST='0', STRATA_PF_GEMM_W8A8='0', STRATA_PA_I8_TR='0')
    if case in TUNING:
        cuts, cap, pipe, batch, lookup = TUNING[case]
        args = list(base['args'])
        args[args.index('--prefill')+1] = str(cap)
        # Restore two Ampere defaults overridden by the old profile. QFUSE
        # writes the existing q8_1 image in its producer; compact PLE sends
        # the original rows to the GPU, not a lower-precision Engram table.
        env.update(STRATA_QFUSE='1', STRATA_PLE_COMPACT='1', STRATA_PLE_COPY_STREAM='1',
                   STRATA_PREFILL_PIPE=str(pipe))
        if case == COMPAT:
            env.update({'STRATA_'+name:'0' for name in AMPERE_ADDITIONS})
        if batch:
            env.update(STRATA_BATCH_QSA_STREAM_OPT='1', STRATA_BATCH_SIDE_MIXER='1',
                       STRATA_BATCH_SLOT_RUNS='1')
        if lookup:
            # Extend only target-verified suffix speculation, not MTP or DFlash2.
            args += ['--lookup-max-t', str(lookup)]
        return dict(base, exe=str(ENGINE), env=env, args=args, layer_split=cuts)
    if case == NATIVE:
        return dict(base, exe=str(ENGINE), env=env)
    return dict(base, exe=str(ENGINE), cwd=str(FRONTEND), lib_dirs=[str(PAYLOAD)], env=env,
                args=[*base['args'],'--mmap-experts'], draft_costs=False)


if __name__ == '__main__':
    require(sys.argv[1:]==['--stage'], 'expected --stage')
    stage()
