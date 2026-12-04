"""Isolate the signed-package frontend's read-only discovery children on Linux.

No helper is added to the managed process family. This is a separate exact
copy of the retained frontend, not an edit to the serving .73 source or GPU
engine. The only changes are session creation for three metadata call sites.
"""
import hashlib
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

from localllm.core.engine_safety import SafetyError

ARCH = 'serve/server_parts/engines.py'
COMPONENT = 'strata_control/engine_component.py'
PATCHES = {
    ARCH: ('984361079f696ef9b58319a474026c4e4800a5546d5b74b0cd09621988a2f886', (
        (b'errors="replace", timeout=10)\n            cards = {int(i):',
         b'errors="replace", timeout=10, start_new_session=sys.platform.startswith("linux"))\n            cards = {int(i):'),
    )),
    COMPONENT: ('08ded6a466bfa1ce7a8166ee16ea727d004eb269f9e0550c673f9c38033a068b', (
        (b'timeout=8, text=True, errors="replace",\n                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))\n        except (OSError, subprocess.SubprocessError):\n            continue\n        if done.returncode',
         b'timeout=8, text=True, errors="replace",\n                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),\n                                  start_new_session=sys.platform.startswith("linux"))\n        except (OSError, subprocess.SubprocessError):\n            continue\n        if done.returncode'),
        (b'timeout=8, text=True, errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))\n    except (OSError, subprocess.SubprocessError):\n        return []\n    return [line.strip()',
         b'timeout=8, text=True, errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),\n                              start_new_session=sys.platform.startswith("linux"))\n    except (OSError, subprocess.SubprocessError):\n        return []\n    return [line.strip()'),
    )),
}


def patched(name, data):
    if name not in PATCHES:
        return data
    before, edits = PATCHES[name]
    if hashlib.sha256(data).hexdigest() != before:
        raise SafetyError('Strata metadata-session patch has a different source: '+name)
    for old, new in edits:
        if data.count(old) != 1:
            raise SafetyError('Strata metadata-session anchor differs: '+name)
        data = data.replace(old,new)
    return data


def files(root):
    result={}
    if root.is_symlink() or not root.is_dir():
        raise SafetyError('Invalid isolated frontend tree')
    for folder,dirs,names in os.walk(root):
        for name in list(dirs):
            p=Path(folder)/name
            if p.is_symlink():raise SafetyError('Symlink in isolated frontend tree')
            if name=='__pycache__':dirs.remove(name)
        for name in names:
            p=Path(folder)/name
            s=p.lstat()
            if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1 or s.st_uid!=1000 or s.st_mode&0o022:
                raise SafetyError('Untrusted frontend file: '+name)
            result[str(p.relative_to(root))]=p
    return result


def verify(source, overlay):
    a,b=files(source),files(overlay)
    if set(a)!=set(b) or not set(PATCHES)<=set(a):
        raise SafetyError('Isolated .74 frontend file set differs')
    for name,path in a.items():
        if patched(name,path.read_bytes())!=b[name].read_bytes():
            raise SafetyError('Isolated .74 frontend differs: '+name)


def stage(source, overlay):
    if os.geteuid()!=1000 or os.environ.get('CUDA_VISIBLE_DEVICES')!='' or overlay.exists() or overlay.is_symlink():
        raise SafetyError('Use GPU-hidden UID1000 and a new .74 frontend directory')
    with tempfile.TemporaryDirectory(prefix='.frontend-stage-',dir=overlay.parent) as tmp:
        dst=Path(tmp)/'terminal'
        shutil.copytree(source,dst,ignore=shutil.ignore_patterns('__pycache__'))
        for name in PATCHES:
            p=dst/name
            p.write_bytes(patched(name,p.read_bytes()))
        verify(source,dst)
        dst.rename(overlay)


if __name__=='__main__':
    from localllm.qwen4 import qwen4_heretic_profile as P
    if sys.argv[1:]!=['--cpu-stage']:
        sys.exit('Use --cpu-stage with CUDA devices hidden; no activation operation')
    if not sys.platform.startswith('linux'):
        sys.exit('This isolated frontend lifecycle overlay is Linux-only')
    P.ready()
    stage(P.SOURCE,P.C74.FRONTEND)
    print('Exact isolated .74 frontend metadata sessions staged; no live changes.')
