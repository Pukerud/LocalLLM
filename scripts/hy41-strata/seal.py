"""Read-only target checks for the separate trial; never publish a package or grant.

A trusted operator supplies the offline.json digest out of band. A root-published
runtime differs from the offline review tree only by owner/modes. Hashing large
files runs solely in a GPU-hidden, low-priority UID1000 process.
"""
import json
import os
from pathlib import Path
import re
import stat
import sys

import bundle
import candidate as c
import host_review
from dependencies import DEP_PIN, inventory
from trial_frontend import HOME, PAYLOAD, DEPENDENCIES, PYTHON
from localllm.hive.llama_files import checked_file, need
from localllm.models.hy41 import assets as A, supervisor as fixed

KIT = c.HERE
BOOT = Path('/proc/sys/kernel/random/boot_id')
NATIVE = PAYLOAD / 'strata-hy4'
ENTRY = KIT / 'trial_frontend.py'
CUDA = Path('/usr/local/cuda-12.9/lib64')
AUTH = HOME / 'hive-commissioning.json'
PREVIOUS, ASYNC = fixed.BASE, fixed.ASYNC
PREVIOUS_AUTH = PREVIOUS / 'hive-commissioning.json'
# Inactive installations are audit inputs, never alternative executable paths.
RETAINED = ((PREVIOUS, '4a784b40b78b488e8ee00b11556e6b5d8f17505d7ca3f313f47160aace31a42a'),
            (ASYNC, host_review.CONTROL),
            (fixed.COMBINED, 'd412d005ccf03717a6cd0d4d2e56b4946897ac390d717ea91b0a8c14e181092e'),
            (fixed.NATIVE_TRIAL, 'da6b20018f31c1c2f252c8d75fe8113d0ce5904c0f3932f780a9a4f2352262a9'))


def stamp(st):
    return (st.st_dev, st.st_ino, st.st_size, st.st_mode, st.st_uid, st.st_gid, st.st_ctime_ns, st.st_mtime_ns)


def root_dir(folder):
    st = folder.lstat()
    need(stat.S_ISDIR(st.st_mode) and not st.st_uid and not st.st_mode & 0o022 and folder.resolve() == folder,
         'untrusted trial directory')


def model_stamp():
    result = {}
    for name, (size, _) in A.PINS.items():
        st = checked_file(A.WEIGHTS / name, 1000, private=True)
        need(st.st_size == size, 'GSQ model size changed')
        result[name] = stamp(st)
    return result


def release_stamp():
    """No additions, redirections, linked aliases or writable code. Capture before and after hashing."""
    return _stamps(HOME, PAYLOAD, DEPENDENCIES, NATIVE)


def previous_stamp():
    """Publication guard only. A previous installation is never a launch alternative."""
    return _stamps(PREVIOUS, PREVIOUS / 'runtime', PREVIOUS / 'deps310', PREVIOUS / 'runtime/strata-hy4')


def async_stamp():
    return _stamps(ASYNC, ASYNC / 'runtime', ASYNC / 'deps310', ASYNC / 'runtime/strata-hy4')


def installation_ids():
    """Track physical roots, not just names. A grant changes HOME's ctime, not its inode."""
    ids = []
    for root in (HOME, *(path for path, _ in RETAINED)):
        for folder in (root, root / 'runtime', root / 'deps310'):
            root_dir(folder)
            st = folder.lstat()
            ids.append((st.st_dev, st.st_ino))
    need(len(ids) == len(set(ids)) == 15, 'missing or aliased GSQ releases')
    return ids


def retained_stamp():
    """Bind all four inactive trees to the normal grant and every live check."""
    ids = installation_ids()
    stamps = {}
    for root, pin in RETAINED:
        payload, deps = root / 'runtime', root / 'deps310'
        files = _stamps(root, payload, deps, payload / 'strata-hy4', retained=True)
        need(len(files) == 695 and set(root.iterdir()) == {payload, deps}, 'unexpected retained release')
        stamps[pin] = inventory(files)
    need(len(stamps) == 4 and ids == installation_ids(), 'changed GSQ installation')
    return inventory([ids, stamps])


def check_retained():
    """GPU-hidden owner audit. Never import code or load libraries from these trees."""
    c.offline()
    for root, pin in RETAINED:
        payload = root / 'runtime'
        files = c.manifest(payload)
        need(files.pop('offline.json', None) == pin and len(files) == 498 and
             json.loads((payload / 'offline.json').read_bytes())['files'] == files and
             inventory(c.manifest(root / 'deps310')) == DEP_PIN, 'retained GSQ bytes changed')


def _stamps(home, payload, dependencies, native, *, retained=False):
    for ancestor in (*home.parents, home):
        root_dir(ancestor)
    records = {}
    for base in (payload, dependencies):
        root_dir(base)
        for path in sorted(base.rglob('*')):
            if path.is_dir():
                root_dir(path)
                if retained:
                    need(any(path.iterdir()), 'unsealed empty directory')
                continue
            st = checked_file(path, 0)
            need(stat.S_IMODE(st.st_mode) == (0o555 if path == native else 0o444), 'wrong trial file mode')
            records[str(path)] = stamp(st)
    for path in (PYTHON, *((CUDA / n).resolve(strict=True) for n in bundle.LIBS)):
        for ancestor in path.parents:
            root_dir(ancestor)
        records[str(path)] = stamp(checked_file(path, 0))
    return records


def check_payload(pin, payload, deps, cuda):
    c.offline()
    need(re.fullmatch('[a-f0-9]{64}', pin) and c.sha(payload / 'offline.json') == pin, 'unreviewed inventory')
    saved = host_review.inventory(pin, payload)
    files = c.manifest(payload)
    need(files.pop('offline.json') == pin and len(files) == 498 and files == saved['files'] and
         saved['sources'] == bundle.INPUTS and all(c.sha(KIT / k) == v for k, v in bundle.INPUTS.items()) and
         saved['build_tools'] == host_review.tools(True) and
         saved['abi']['external_sha256'] == bundle.CUDA_PINS and saved['abi']['sm86_cubins'] == 61 and
         saved['abi']['arch'] == '86-real' and saved['abi']['glibc_floor'] == '2.34' and
         all(saved[k] == v for k, v in json.loads(json.dumps(c.recipe())).items()) and
         saved['external_python'] == {'python': '3.10.12', 'regex_module': '2026.9.10', 'Pillow': '12.3.0',
                                      'Jinja2': '3.1.6', 'MarkupSafe': '3.0.3'} and
         c.manifest(payload / 'tokenizer') == bundle.TOKENS and inventory(c.manifest(deps)) == DEP_PIN,
         'unsealed Strata review payload')
    for name, digest in bundle.CUDA_PINS.items():
        lib = (cuda / name).resolve(strict=True)
        need(lib.name == saved['abi']['versions'][name] and c.sha(lib) == digest, 'unverified CUDA dependency')


def audit(pin, *, normal=False):
    c.offline()
    need(sys.flags.isolated and sys.flags.no_site and sys.version_info[:3] == (3, 10, 12) and
         sys.executable == str(PYTHON) and os.getgid() == os.getegid() == 1000, 'wrong preflight interpreter')
    need(not normal or (not fixed.TRIAL_ONLY and pin == host_review.PIN), 'wrong normal audit release')
    check_payload(pin, PAYLOAD, DEPENDENCIES, CUDA)
    host_review.compare(ASYNC, PAYLOAD)
    if normal:
        check_retained()
    # No executable or CUDA probe. Always verify all serving weights.
    A.verify(full=True, normal_strata=normal)
