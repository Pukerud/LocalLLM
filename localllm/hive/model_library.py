"""The HostLLM disk catalogue. Metadata only: no imports of launchers to fetch or build data."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import stat

from localllm.core.engine_safety import SafetyError
from localllm.hive import ajax_assets as ajax, hive_profile_switch as switch, switch_status as status
from localllm.models.sc117 import iq3_s_sc117_abliterated_assets as sc, ple_q8_assets as ple
from localllm.models.unsloth import unsloth_v31_assets as unsloth
from localllm.qwen4 import fetch_qwen4_heretic_q8 as q4

SHARE = Path('/home/user/.local/share')
STRATA = SHARE / 'localllm-strata'
GIB = 1 << 30
RESERVE = 128 * GIB
FLOOR = RESERVE + GIB  # private staging margin, not available to downloads


def size(n):
    if n is None:
        return 'unknown'
    if not n or n >= GIB:
        return f'{n / GIB:.1f} GiB'
    return f'{n / (1 << 20):.1f} MiB' if n >= (1 << 20) else f'{n:,} B'


@dataclass(frozen=True)
class Asset:
    path: Path
    length: int
    sha256: str
    source: str = ''  # only public revision-pinned publisher assets may be downloaded
    removable: bool = False
    mode: int = 0o600

    @property
    def part(self):
        return self.path.with_name('.' + self.path.name + '.hostllm-part')


@dataclass(frozen=True)
class Model:
    number: int
    key: str
    title: str
    assets: tuple
    setup: tuple = ()  # non-empty local files; these are never downloaded or removed
    approvals: tuple = ()  # retained receipts, never deletion targets
    guidance: str = ''
    manual: str = ''  # no automatic download; deletion is a separate per-file decision
    download_locks: tuple = ()
    interlocks: tuple = ()  # commissioning or conflicting authority, not ordinary receipts


def catalog(glimmer_case=None):
    """Each file has exactly one publisher and destination. Nothing comes from user input."""
    swift, glimmer, hy, nano = status.swift, switch.glimmer, switch.hy41, switch.nano95
    swift_root = SHARE / 'localllm-qwen38/models/swift15-uncensored'
    uq = unsloth.folder(STRATA)
    q = switch.q4h

    def remote(repo, revision, name):
        return f'https://huggingface.co/{repo}/resolve/{revision}/{name}'

    def local(folder, pins, removable):
        return tuple(Asset(folder / name, *pin, removable=name in removable) for name, pin in pins.items())

    guard = status.hy41_guard

    # The projector, runtime MTP and original-Qwen PLE table are shared. The tiny
    # dense.txt Git blob has no SHA-256 pin here; leave it to the SC117 preparer.
    sc_pins = tuple(Asset(sc.asset_path(STRATA, row), row.size, row.sha256,
                          remote(sc.REPOSITORY, sc.REVISION, row.repo_path),
                          row.role.startswith('model_shard_'), 0o444)
                    for row in sc.ASSETS if row.sha256)
    support = tuple(sc.asset_path(STRATA, a) for a in sc.ASSETS
                    if a.role.startswith('mtp_runtime_') or a.role == 'vision_projector')
    return (
        Model(12, status.SWIFT, 'Swift 1.5 Uncensored Q8',
              tuple(Asset(swift_root / name, *pin, remote(swift.REPOSITORY, swift.REVISION, name),
                          name == swift.MODEL) for name, pin in swift.PINS.items()),
              guidance='The BF16 projector is shared. The llama.cpp runtime must already be prepared.'),
        Model(18, status.SC117.HIVE_PROFILE, 'SC117 Q8 PLE',
              sc_pins + (Asset(ple.table_path(STRATA), ple.SIZE, ple.SHA256, ple.url()),),
              (sc.manifest_path(STRATA), sc.pack_manifest_path(STRATA), sc.pack_root(STRATA) / 'dense.bin',
               sc.pack_root(STRATA) / 'native_experts.txt', sc.mtp_runtime_root(STRATA) / 'dense.txt',
               ple.folder(STRATA) / 'prepared.json'),
              (switch.sc117_two.SC.TRUSTED_QUALIFICATION_PATH,),
              'SC117 needs separate .46 pack and PLE preparation. Keep shared vision, MTP and PLE.',
              download_locks=(ple.folder(STRATA) / 'prepare.lock',)),
        Model(24, switch.v3166.HIVE_PROFILE, 'Unsloth V3.1 IQ4_XS',
              tuple(Asset(uq / dest, n, sha, remote(unsloth.REPOSITORY, unsloth.REVISION, src), True)
                    for _, src, dest, n, sha in unsloth.ASSETS),
              (uq / 'downloaded.json', uq / 'prepared.json', uq / 'native-pack/native_experts.txt',
               uq / 'native-pack/dense.bin', uq / unsloth.VECTOR_NAME, *support),
              (switch.v3159.APPROVAL, switch.v3159_tuned.APPROVAL, switch.v3166.APPROVAL),
              'Deleting these files affects Unsloth .59, .59 tuned and .66. Shared SC117 vision and MTP stay.',
              download_locks=(uq / 'prepare.lock',)),
        Model(25, q.HIVE_PROFILE, 'Qwen4 Heretic Q8_0',
              tuple(Asset(q4.FOLDER / name, *pin, remote(q4.PUBLISHER, q4.REVISION, name), True)
                    for name, pin in q4.ASSETS.items()),
              (q.MANIFEST, q.TRUNK, q.PACK / 'dense.bin', q.MTP / 'dense.bin'),
              (q.APPROVAL,),
              'Publisher files only. The derived trunk, pack, runtime and approval are separate.',
              download_locks=(q.DATA / 'prepare.lock', q4.FOLDER / 'fetch-attachments.lock',
                              q4.FOLDER / 'fetch-model.lock'), interlocks=(q.TRIAL_APPROVAL,)),
        Model(26, nano.PROFILE, 'NemoChonk Nano 95B Heretic',
              local(nano.WEIGHTS, nano.ASSETS, (nano.STEM + '00001-of-00002.gguf', nano.STEM + '00002-of-00002.gguf',
                                               'mmproj-NemoChonk-Nano-95B-A7B-Heretic-BF16.gguf')),
              approvals=(nano.APPROVAL,), interlocks=(nano.TRIAL_APPROVAL,),
              manual='RETIRED', guidance='Retired on the reference host. No automatic restoration.'),
        Model(27, glimmer.PROFILE, 'Muse Glimmer 1.5 30B Uncensored',
              local(glimmer.WEIGHTS, glimmer.assets(glimmer_case or 'q8-p7'), ('glimmer-Q4_K_M.gguf', 'glimmer-Q8_0.gguf')),
              approvals=(glimmer.APPROVAL,), interlocks=(glimmer.TRIAL_APPROVAL,),
              manual='RETIRED', guidance='Retired local conversion. Shared projector and draft stay.'),
        Model(28, hy.PROFILE, 'Hy4.1-Flash 220B GSQ-RCO Q3_K_S + GCSA',
              local(hy.A.WEIGHTS, hy.A.PINS, (hy.A.FIRST, hy.A.ENGRAM, hy.A.VISION)),
              approvals=(hy.APPROVAL, guard.STRATA_APPROVAL),
              interlocks=(hy.TRIAL_APPROVAL, guard.TRIAL_RECORD, *guard.OTHER_RECORDS),
              manual='OFFLINE BUILD', guidance='Merged trunk, BF16 Engram and Q8 vision. Original backbone and adapter stay.\n'
              '  Restoring requires offline intake, a new merge and approval review. No automatic download.'),
        Model(29, ajax.PROFILE, 'Ajax 9B Q8_0 + Odysseus',
              tuple(Asset(ajax.DATA / name, *pin, ajax.url(name), True) for name, pin in ajax.PINS.items()),
              setup=(ajax.ROOT / 'runtime.json',), approvals=(ajax.APPROVAL,), interlocks=(ajax.PENDING, ajax.COMMISSION),
              guidance='Ajax, vision, LoRA, both routers and Jeff v1.3. Agent data and runtime are never removed.'),
    )


def metadata(path):
    """No file payloads or directory walks. Never treat an unreadable path as absent."""
    try:
        for parent in reversed(path.parents):
            if not stat.S_ISDIR(parent.lstat().st_mode):
                raise ValueError('Unsafe parent')
        st = path.lstat()
    except FileNotFoundError:
        return None
    if (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_mode & 0o022 or
            st.st_uid not in (0, 1000) or not os.access(path, os.R_OK)):
        raise ValueError('Unsafe file')
    return st


def identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_uid, st.st_mode


def deletion_records(model):
    """Remember ordinary receipts for the preview; never grant, revoke or delete them."""
    records = []
    for path in (*model.interlocks, *model.approvals):
        try:
            st = path.lstat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise SafetyError('Cannot inspect approval state.') from exc
        if path in model.interlocks:
            raise SafetyError('Commissioning or conflicting approval present.')
        if (not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or st.st_nlink != 1 or st.st_mode & 0o022):
            raise SafetyError('Untrusted approval record.')
        # Normal and temporary Qwen4 commissioning use the same filename. Check
        # the phase here so the owner preview and privileged recheck agree.
        if path == switch.q4h.APPROVAL:
            try:
                if path.resolve(strict=True) != path or st.st_size >= 65536:
                    raise SafetyError('Untrusted Qwen4 approval record.')
                grant = json.loads(path.read_bytes(), object_pairs_hook=status._unique_fields)
            except (OSError, ValueError, RecursionError, SafetyError) as exc:
                raise SafetyError('Cannot verify Qwen4 approval phase.') from exc
            if not isinstance(grant, dict) or grant.get('phase') != 'normal-hive':
                raise SafetyError('Qwen4 approval is not a normal serving receipt.')
        records.append((path, identity(st)))
    if model.key == switch.hy41.PROFILE and len(records) > 1:
        raise SafetyError('Conflicting HY4.1 approvals.')
    return tuple(records)


@dataclass(frozen=True)
class Inventory:
    model: Model
    present: tuple  # (asset, identity) pairs
    missing: tuple  # (asset, resumable part identity or None) pairs
    invalid: tuple
    setup: tuple

    @property
    def group(self):
        if self.invalid:
            return 'CHECK FILES'
        if self.missing:
            # An offline build still needs its inputs restored. Only retired
            # profiles belong under UNAVAILABLE; neither gets a download URL.
            return 'UNAVAILABLE' if self.model.manual == 'RETIRED' else 'NEEDS DOWNLOAD'
        return 'ON DISK'

    @property
    def downloaded(self):
        return sum(a.length for a, _ in self.present) + sum(part[2] for _, part in self.missing if part)

    @property
    def remaining(self):
        return sum(a.length - (part[2] if part else 0) for a, part in self.missing)

    @property
    def deletable(self):
        return tuple((a, stamp) for a, stamp in self.present if a.removable and stamp[5] == 1000)

    @property
    def delete_size(self):
        return sum(a.length for a, _ in self.deletable)


def scan(model):
    found, missing, invalid, setup = [], [], [], []
    for asset in model.assets:
        try:
            st = metadata(asset.path)
        except (OSError, ValueError):
            invalid.append(asset.path)
            continue
        try:
            part = metadata(asset.part) if asset.source else None
            if part and (st or part.st_size > asset.length or part.st_uid != 1000 or stat.S_IMODE(part.st_mode) != 0o600):
                raise ValueError('Ambiguous partial')
        except (OSError, ValueError):
            invalid.append(asset.part)
            continue
        if st is None:
            missing.append((asset, identity(part) if part else None))
        elif st.st_size != asset.length:
            invalid.append(asset.path)
        else:
            found.append((asset, identity(st)))
    for path in model.setup:
        try:
            st = metadata(path)
            if st is None or not st.st_size:
                setup.append(path)
        except (OSError, ValueError):
            invalid.append(path)
    return Inventory(model, tuple(found), tuple(missing), tuple(invalid), tuple(setup))


def inventory(glimmer_case=None):
    return {m.key: scan(m) for m in catalog(glimmer_case)}


def ordered(items):
    groups = ('ON DISK', 'CHECK FILES', 'NEEDS DOWNLOAD', 'UNAVAILABLE')
    return sorted(items, key=lambda row: (groups.index(row.group), row.model.number))


def free_space():
    try:
        return shutil.disk_usage(SHARE).free
    except OSError:
        return None
