"""Pinned native-1M Q8/Q8-Engram + BF16 vision profile; offline data never grants launch."""
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import time

from localllm.layout import REPO, source_hashes
from localllm.core.engine_safety import SafetyError
from localllm.qwen4 import fetch_qwen4_heretic_q8 as F
from localllm.qwen4 import qwen4_heretic_overlay as O

from localllm.qwen4 import cuda74_frontend as FO, qwen4_cuda74 as C74, qwen4_cuda89 as C89, qwen4_cuda99 as C99

RELEASE_CASES = (*C74.CASES, *C89.CASES, C99.CASE)

PROFILE = F.PROFILE
HIVE_PROFILE = PROFILE
VERSION = '0.1.73'
CONTEXT = 1_048_576
HOME = Path('/home/user')
RUNTIME = F.DATA/'runtimes/0.1.73-q4lite-20261204'
SOURCE = RUNTIME/'source/terminal'
PYTHON = RUNTIME/'venv/bin/python'
ENGINE = RUNTIME/'build-sm86/strata'
VISION = RUNTIME/'build-vision-cpu/bin/strata-vision'
TOOLKIT = Path('/usr/local/cuda-12.9')
DATA = F.FOLDER.parent
DERIVED = DATA/'derived'
TRUNK = DERIVED/'trunk-q8.gguf'
PACK = DERIVED/'pack'
MTP = DATA/'mtp-rt'
SEED = DERIVED/'uniform-40x256.bin'
MANIFEST = DATA/'prepared.json'
STATE_BASE = HOME/'.local/state/locallm-strata'
STATE_HOME = STATE_BASE/PROFILE
TRIAL_HOME = STATE_BASE/(PROFILE+'-qualification-20261204')
CUDA74_HOME = STATE_BASE/(PROFILE+'-v0174')
CUDA74_TRIAL_HOME = STATE_BASE/(PROFILE+'-v0174-qualification')
CUDA89_HOME = STATE_BASE/(PROFILE+'-v0189')
CUDA89_TRIAL_HOME = STATE_BASE/(PROFILE+'-v0189-qualification')
ENGINE89_HOME = STATE_BASE/(PROFILE+'-v0189-engine')
ENGINE89_TRIAL_HOME = STATE_BASE/(PROFILE+'-v0189-engine-qualification')
CUDA99_TRIAL_HOME = STATE_BASE/(PROFILE+'-v0199-qualification-20261230')
ALL_STATES = (STATE_HOME, TRIAL_HOME, CUDA74_HOME, CUDA74_TRIAL_HOME, CUDA89_HOME, CUDA89_TRIAL_HOME,
              ENGINE89_HOME, ENGINE89_TRIAL_HOME, CUDA99_TRIAL_HOME)
APPROVAL = Path('/var/lib/localllm-strata/approvals/qwen4-heretic-q8.json')
TRIAL_APPROVAL = APPROVAL.with_name('qwen4-heretic-q8-qualification-20261204.json')
CUDA99_PERMISSION = APPROVAL.with_name('qwen4-heretic-v0199-loopback-20261230.json')
BENCH_PORT = 18080
SCOPE = 'OPERATOR-APPROVED-QWEN4-HERETIC-Q8-NATIVE1M-20261204'
POLICIES = ('localllm/qwen4/qwen4_heretic_profile.py', 'qwen4_heretic_profile.py','localllm/qwen4/qwen4_heretic_strata_launcher.py', 'qwen4_heretic_strata_launcher.py','localllm/qwen4/qwen4_heretic_overlay.py',
            'localllm/qwen4/qwen4_heretic_prepare.py','localllm/qwen4/qwen4_hive_supervisor.py', 'qwen4_hive_supervisor.py','scripts/qwen4/prepare_qwen4_heretic_runtime.sh', 'scripts/run.py','localllm/qwen4/fetch_qwen4_heretic_q8.py',
            'localllm/strata/strata_launcher.py', 'strata_launcher.py','localllm/core/engine_safety.py', 'engine_safety.py','localllm/core/hosting_lifecycle.py', 'hosting_lifecycle.py','localllm/strata/strata_v0213_activation.py', 'strata_v0213_activation.py',
            'localllm/hive/hive_profile_switch.py', 'hive_profile_switch.py','localllm/qwen4/qualify_qwen4_heretic.py','localllm/qwen4/commission_qwen4_hive.py','tests/qwen4_heretic_client.py',
            'localllm/qwen4/qwen4_cuda74.py','localllm/qwen4/cuda74_frontend.py','localllm/qwen4/qwen4_cuda89.py',
            'hive-llm-miner/profiles/'+PROFILE+'/h-run.sh')
# Test candidates change only scheduling / placement / verified draft settings. No degree of precision,
# layer, context, expert route, n-gram or image encoder is replaced across arms.
CASES = {
    'base': (1, 1, 2048, 32768, '10,20,30', 2, False, False),
    'prefill4096': (1, 1, 4096, 32768, '10,20,30', 2, False, False),
    'mtp2': (1, 1, 4096, 32768, '10,20,30', 2, True, False),
    'mtp4': (1, 1, 4096, 32768, '10,20,30', 4, True, False),
    'pair': (2, 2, 4096, 32768, '10,20,30', 2, False, True),
    'pair64k': (2, 2, 4096, 65536, '10,20,30', 2, False, True),
    'pair-balanced': (2, 2, 4096, 32768, '9,20,31', 2, False, True),
    'four': (4, 2, 4096, 32768, '10,20,30', 2, False, True),
    'recover-2gpu': (1, 1, 1024, 32768, '20', 2, False, False),
    'recover-2gpu-mtp': (1, 1, 1024, 32768, '20', 2, True, False),
    'recover-2gpu-pair': (2, 2, 1024, 32768, '20', 2, False, False),  # observed headroom refusal; not a commissioning choice
    'recover-2gpu-pair-headroom': (2, 2, 1024, 32768, '20', 2, False, False),
}
RECOVERY_CASES=('recover-2gpu','recover-2gpu-mtp','recover-2gpu-pair','recover-2gpu-pair-headroom')
RECOVERY_PAIR_RUN='recover-2gpu-pair-headroom'
PAIR_RESERVE_MIB=4096
RECOVERY_GPUS=(0,2)  # PCI 01:00 then 07:00, on the same independently verified four-card inventory

# Native multi-agent paths, all on the unchanged four-card PCI inventory.
# Balance endpoint work by giving input/output stages fewer layers in the four-slot arms.
# Physical GPU 2 owns the output head there; compare batching with placement held fixed.
QUICK_LAYOUTS={
    'quad-2-pipe':(2,2,'10,20,30',(0,1,2,3)),
    'quad-4-pipe':(4,2,'8,20,32',(0,1,3,2)),
    'quad-4-wide':(4,1,'8,20,32',(0,1,3,2)),
}
QUICK_RESERVE_MIB=4096
for _name,(_slots,_groups,_cuts,_gpu) in QUICK_LAYOUTS.items():
    CASES[_name]=(_slots,_groups,2048,32768,_cuts,2,False,False)


def case_recipe(case):
    if case == C99.CASE:
        return case_recipe(C74.OVERLAP)
    if case in C89.CASES:
        return C89.recipe(case_recipe(C74.OVERLAP), case)
    return C74.recipe(CASES[C74.BASE],case) if case in C74.CASES else CASES[case]


def case_runtime(case):
    if case == C99.CASE:
        return C99.VERSION, C99.SOURCE, C99.ENGINE
    if case in RELEASE_CASES:
        release = C89 if case in C89.CASES else C74
        return release.VERSION, release.SOURCE, release.ENGINE
    return VERSION, O.SOURCE_PIN, ENGINE


def case_state(case, isolated):
    if case == C99.CASE:
        C99.require(isolated is True, 'no normal state')
        return CUDA99_TRIAL_HOME
    if case in C89.ENGINE_ONLY:
        return ENGINE89_TRIAL_HOME if isolated else ENGINE89_HOME
    if case == C89.OVERLAP:
        return CUDA89_TRIAL_HOME if isolated else CUDA89_HOME
    if case in C74.CASES:
        return CUDA74_TRIAL_HOME if isolated else CUDA74_HOME
    return TRIAL_HOME if isolated else STATE_HOME


def boot():
    return hashlib.sha256(Path('/proc/sys/kernel/random/boot_id').read_bytes()).hexdigest()


def checked_json(path, uid, *, private=False):
    s = path.lstat()
    if (not stat.S_ISREG(s.st_mode) or s.st_uid != uid or s.st_nlink != 1 or
            s.st_mode & (0o077 if private else 0o022) or s.st_size > 2_000_000):
        raise SafetyError('Unsafe Qwen4 data: '+path.name)
    return json.loads(path.read_text())


def state_check(state):
    if state not in ALL_STATES or any(x.is_symlink() for x in (state,*state.parents)):
        raise SafetyError('Refusing noncanonical Qwen4 state')
    s = state.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != 1000 or s.st_mode & 0o077:
        raise SafetyError('Qwen4 state must be private to UID1000')


def configuration(case, *, trial=False):
    if case == C99.CASE:
        C99.require(trial is True, 'no LAN profile')
        return C99.configure(configuration(C74.OVERLAP, trial=True))
    if case in C89.CASES:
        return C89.configure(configuration(C74.OVERLAP,trial=trial),case)
    if case in C74.CASES:
        return C74.configure(configuration(C74.BASE, trial=trial),case,MTP)
    if case not in CASES:
        raise SafetyError('Unknown tuning recipe')
    slots,groups,prefill,resident,cuts,spec,draft,piped = CASES[case]
    reserve=(QUICK_RESERVE_MIB if case in QUICK_LAYOUTS else PAIR_RESERVE_MIB if case==RECOVERY_PAIR_RUN else 1536)
    args = ['--pack',str(PACK),'--native',str(TRUNK),'--native-dense-gguf',str(TRUNK),
            '--ple-gguf',str(F.FOLDER/F.MODEL),'--ple-io','ram','--expert-profile',str(SEED),'--expert-cache','auto',
            '--max-context',str(CONTEXT),'--kv','int8','--kv-resident',str(resident),'--prefill',str(prefill),
            '--vram-reserve-mib',str(reserve),'--conversation-cache-mib','16384','--conversation-cache-slots','8',
            '--conversation-cache-min-free-mib','16384','--spec',str(spec),'--trim-stage-weights']
    env = {'CUDA_DEVICE_ORDER':'PCI_BUS_ID','STRATA_PIPED_CONCURRENT':str(int(piped)),
           'STRATA_GDN_TC':'0','STRATA_GDN_CONVL2':'0','STRATA_HC_Q8':'0','STRATA_ROUTE_TAIL_SKIP':'0',
           'STRATA_ADAPT_FETCH':'0','STRATA_QFUSE':'0','STRATA_SPLIT_CPU_SHARE':'0','STRATA_VHEAD_BITPLANE':'0',
           'STRATA_NO_ARENA_THP':'1','STRATA_PLE_COMPACT':'0','STRATA_MTP_STAGE0':'1'}
    if case in RECOVERY_CASES:
        # Do not alter the Q8 model or 1M context. Reduce hand-off boundaries and
        # halve the previous allocation chunk; deliberately avoid optional overlap.
        env.update(STRATA_HANDOFF_PIPE='0',STRATA_P2P_HANDOFF='0',STRATA_PREFILL_PIPE='0',STRATA_PREFILL_HELP='0')
        args += ['--no-prefill-borrow']
    if case in QUICK_LAYOUTS:
        # Grouped decode is independent of optional prompt/DMA overlap. Keep
        # experimental overlap off so these brief trials change batching, not kernels.
        env.update(STRATA_HANDOFF_PIPE='0',STRATA_P2P_HANDOFF='0',STRATA_PREFILL_PIPE='0',STRATA_PREFILL_HELP='0')
    if slots > 1:
        args += ['--batch-groups',str(groups)]
        if case not in RECOVERY_CASES:args += ['--no-prefill-borrow']
    if draft:
        args += ['--mtp',str(MTP)]
    return {'arch':'qwen4exp','model_name':PROFILE,'aliases':[], 'exe':str(ENGINE),'cwd':str(SOURCE),
            'lib_dirs':[str(TOOLKIT/'lib64')], 'args':args,'tokenizer':str(PACK/'tokenizer'),
            'gpu':list(QUICK_LAYOUTS[case][3] if case in QUICK_LAYOUTS else RECOVERY_GPUS if case in RECOVERY_CASES else (0,1,2,3)),
            'layer_split':cuts,'parallel':slots,'env':env,
            'host':'127.0.0.1' if trial else '0.0.0.0','port':BENCH_PORT if trial else 8080,
            'vision':{'exe':str(VISION),'mmproj':str(F.FOLDER/F.VISION),'model':str(TRUNK),
                      'gpu':False,'max_tokens':1024,'threads':6,'elastic':False},
            'sampling':{'temperature':1.0,'top_p':0.95,'top_k':20},'effort_position':'start',
            'drafting':'mtp' if draft else 'off','lazy_load':False,'idle_unload_s':0,'engine_silence_s':0,'engine_ready_s':480,
            'api_monitor':False,'strict_model':True,'fit_max_tokens':True,'undeclared_tool_calls':'text'}


def cpu_environment():
    return {'HOME':str(HOME),'USER':'user','LOGNAME':'user','PATH':'/usr/bin:/bin',
            'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':''}


def serving_environment(state, token=None):
    e = cpu_environment()
    del e['CUDA_VISIBLE_DEVICES']  # exact original PCI order comes from the run config
    e.update({'STRATA_STATE_ROOT':str(state),'STRATA_RUNTIME_DIR':str(state/'upstream-runtime'),
              'LD_LIBRARY_PATH':str(TOOLKIT/'lib64'),'STRATA_EXTERNAL_LIFECYCLE':'1',
              'STRATA_KEEP_LEFTOVERS':'1','STRATA_START_RETRIES':'0','STRATA_ENGINE_NICE':'0',
              'STRATA_VISION_DEFAULTS':'0','SETUPTOOLS_USE_DISTUTILS':'stdlib'})
    if state in (CUDA89_HOME, CUDA89_TRIAL_HOME):
        e.update(STRATA_OOMD_PACER='0', STRATA_OOMD_ROOM='0', STRATA_OOMD_TRIM='0',
                 LD_LIBRARY_PATH=str(C89.PAYLOAD))
    if state == CUDA99_TRIAL_HOME:
        e.update(STRATA_OOMD_PACER='0', STRATA_OOMD_ROOM='0', STRATA_OOMD_TRIM='0', LD_LIBRARY_PATH=str(C99.PAYLOAD))
    if token is not None:
        e['HIVE_STRATA_LAUNCH_ID'] = token
    return e


def record(p):
    st = p.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise SafetyError('Runtime/data file is not a unique regular file: '+p.name)
    return [str(p),st.st_size,F.digest(p)]


def expected_paths():
    root_paths=(ENGINE,VISION,PYTHON.resolve(),RUNTIME/'venv/pyvenv.cfg',SEED,TRUNK,*[F.FOLDER/n for n in F.ASSETS])
    libs=tuple((TOOLKIT/'lib64'/n).resolve() for n in ('libcudart.so.12','libcublas.so.12','libcublasLt.so.12'))
    extras=tuple(p for d in (PACK,MTP) for p in sorted(d.rglob('*')) if p.is_file() or p.is_symlink())
    runtime_sources=tuple(p for name in ('serve','strata_control','tools')
                          for p in (SOURCE/name).rglob('*')
                          if (p.is_file() or p.is_symlink()) and '__pycache__' not in p.parts
                          and p.suffix in ('.py','.jinja','.json','.html','.css','.js'))
    return tuple(sorted(set(root_paths+libs+extras+runtime_sources)))


def ready(*, full=False, manifest=None):
    m = checked_json(MANIFEST if manifest is None else manifest,1000,private=True)
    if (m.get('source'),m.get('serve'),m.get('model_revision'),m.get('arch'),m.get('context'),m.get('activation_allowed')) != (O.SOURCE_PIN,O.SERVE_PIN,F.REVISION,'qwen4exp/q4_lite',CONTEXT,False):
        raise SafetyError('Qwen4 preparation provenance differs; offline receipt grants no activation')
    for root in (RUNTIME,DATA,DERIVED,PACK,MTP,F.FOLDER,RUNTIME/'venv',SOURCE):
        if root.is_symlink() or not root.is_dir():
            raise SafetyError('Qwen4 data directory differs')
    O.verify(RUNTIME/'source')
    paths = expected_paths()
    if [r[0] for r in m['files']] != list(map(str,paths)):
        raise SafetyError('Unrecorded/missing candidate runtime or pack file')
    for path,(_,size,sha) in zip(paths,m['files']):
        st=path.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or size != st.st_size or (full and F.digest(path)!=sha):
            raise SafetyError('Pinned prepared file differs: '+path.name)
        if path.parent == F.FOLDER and (size,sha) != F.ASSETS[path.name]:
            raise SafetyError('Publisher byte pin differs: '+path.name)
    if full:
        for p,size,sha in m['python_packages']:
            path=RUNTIME/'venv'/p
            if not path.is_relative_to(RUNTIME/'venv') or '..' in Path(p).parts or not path.is_file() or path.is_symlink() or path.stat().st_size!=size or F.digest(path)!=sha:
                raise SafetyError('Pinned Python dependency changed')
    return m


def contract(case, *, trial=False, lease=None, boot_id=None):
    if case == C99.CASE:
        raise SafetyError('The .99 qualification branch has no normal or standalone .99 grant')
    if trial and case not in CASES:
        raise SafetyError('The CUDA12 release is only evaluated through ordinary Hive commissioning')
    cases = list(CASES) if trial else [case]
    upgraded = case in RELEASE_CASES
    release = C89 if case in C89.CASES else C74
    extra = {'release_component_sha256':release.MANIFEST_SHA256} if upgraded else {}
    if release is C89:
        extra['control_tree_sha256'] = C89.RETAINED_CONTROL if case in C89.ENGINE_ONLY else C89.FRONTEND_TREE
    policies = POLICIES + ('localllm/qwen4/qwen4_release_compare.py','localllm/qwen4/qwen4_night_sweep.py',
                         'tests/qwen4_release_client.py','tests/qwen4_quick_client.py') if upgraded else POLICIES
    return {**extra,'scope':('QWEN4-HERETIC-Q8-CUDA89' if release is C89 else 'QWEN4-HERETIC-Q8-CUDA74') if upgraded else SCOPE,
            'phase':'qualification' if trial else 'normal-hive','case':case,
            'boot':boot_id if trial else None,'lease_id':lease if trial else None,
            'manifest_sha256':F.digest(MANIFEST), 'runtime_source':case_runtime(case)[1],'owner_uid':1000,
            'configurations':{c:configuration(c,trial=trial) for c in cases},
            'policy':source_hashes(policies, F.digest, repo=REPO)}


def commissioning_contract(case,deadline,*,boot_id):
    # Ordinary Hive owns this one bounded launch, but no unverified LAN service or data reuse.
    if case == C99.CASE:
        policies = (*POLICIES, 'localllm/qwen4/qwen4_cuda99.py', 'localllm/qwen4/qwen4_release_compare.py',
                    'localllm/qwen4/cuda99_telemetry.py', 'localllm/hive/switch_status.py')
        reference = checked_json(APPROVAL, 0)
        C99.require(reference.get('phase') == 'normal-hive' and reference.get('case') == C74.OVERLAP and
                    reference.get('manifest_sha256') == F.digest(MANIFEST) and
                    reference.get('configurations') == {C74.OVERLAP: configuration(C74.OVERLAP)}, 'reference changed')
        return dict(scope='QWEN4-HERETIC-Q8-CUDA99-LOOPBACK', phase='hive-commissioning', case=case,
                    boot=boot_id, deadline_monotonic=deadline, owner_uid=1000, lease_id=None,
                    reference_sha256=F.digest(APPROVAL), manifest_sha256=F.digest(MANIFEST),
                    runtime_source=C99.SOURCE, release_component_sha256=C99.MANIFEST_SHA256,
                    control_tree_sha256=C99.FRONTEND_TREE, configurations={case: configuration(case, trial=True)},
                    policy=source_hashes(policies, F.digest, repo=REPO))
    c=contract(case)
    c.update(phase='hive-commissioning',boot=boot_id,deadline_monotonic=deadline,
             configurations={case:configuration(case,trial=True)})
    return c


def authorize_activation(*, trial=False, lease=None):
    path = TRIAL_APPROVAL if trial else APPROVAL
    if os.path.lexists(CUDA99_PERMISSION):
        C99.require(not trial and not os.path.lexists(TRIAL_APPROVAL), 'conflicting trial')
        path = CUDA99_PERMISSION
    try:
        for parent in path.parents:
            info = parent.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid or info.st_mode&0o022:
                raise SafetyError('Unsafe Qwen4 approval parent')
        grant = checked_json(path,0)
        if path == CUDA99_PERMISSION:
            until = grant.get('deadline_monotonic')
            now = time.monotonic()
            C99.require(type(until) is int and now < until <= now + 1800, 'expired or invalid window')
            expected = commissioning_contract(C99.CASE, until, boot_id=boot())
            C99.require(path.read_bytes() == (json.dumps(expected, sort_keys=True)+'\n').encode(), 'noncanonical permission')
            return expected
        if grant.get('case') == C99.CASE:
            raise SafetyError('Separate loopback permission required')
        if (not trial and grant.get('case') not in (*CASES,*RELEASE_CASES)) or (trial and (not lease or grant.get('boot')!=boot())):
            raise SafetyError('Qwen4 approval scope differs')
        if not trial and grant.get('phase')=='hive-commissioning':
            until=grant.get('deadline_monotonic');now=time.monotonic()
            if type(until) is not int or not now<until<=now+7200:
                raise SafetyError('Bounded Qwen4 commissioning approval expired or changed')
            expected=commissioning_contract(grant['case'],until,boot_id=boot())
        else:
            expected=contract(grant['case'],trial=trial,lease=lease,boot_id=boot() if trial else None)
        if grant!=expected:
            raise SafetyError('Qwen4 exact runtime/config/lease approval differs')
        return grant
    except (OSError,ValueError,TypeError,KeyError) as exc:
        raise SafetyError('Qwen4 [25] locked: independent exact root approval required') from exc


def case_ready(case, *, full=False):
    ready(full=full)
    if case == C99.CASE:
        C99.checked_payload(full=full)
    elif case in C89.CASES:
        C89.checked_payload(full=full)
        if case in C89.ENGINE_ONLY:
            FO.verify(SOURCE,C74.FRONTEND)
            if C89.fingerprint(C74.FRONTEND)!=C89.RETAINED_CONTROL:
                raise SafetyError('Retained Qwen4 Control differs')
    elif case in C74.CASES:
        C74.checked_payload(full=full)
        FO.verify(SOURCE,C74.FRONTEND)


def preflight(*, offline=False, full=False, case=None):
    if os.geteuid()!=0:
        raise SafetyError('Root Hive readiness preflight requires the normal operator handoff')
    if not offline:
        granted=authorize_activation()['case']
        if case is not None and case!=granted:
            raise SafetyError('Qwen4 offline case differs from granted startup case')
        case=granted
    if case is not None and case not in (*CASES,*RELEASE_CASES):
        raise SafetyError('Unknown Qwen4 readiness case')
    res=subprocess.run(['/usr/sbin/runuser','-u','user','--','/usr/bin/env','-i',
                        *[f'{k}={v}' for k,v in cpu_environment().items()],
                        '/usr/bin/nice','-n','19','/usr/bin/ionice','-c','3','/usr/bin/python3','-B',
                        str(REPO/'qwen4_heretic_strata_launcher.py'),'--check-ready',
                        *(['--case-ready',case] if case else []),
                        *(['--full-readiness'] if full else [])],
                       check=False,capture_output=True,text=True,timeout=1200 if full else 90)
    if res.returncode or res.stdout.strip()!='Qwen4 native 1M Q8/BF16 CPU readiness passed; no start permission implied.':
        raise SafetyError('Exact UID1000 Qwen4 offline readiness failed; nothing stopped')
