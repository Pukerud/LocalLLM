#!/usr/bin/env python3
"""Actual Linux procfs/session reproduction using a fake GPU metadata command only."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from localllm.qwen4 import qwen4_heretic_profile as P
from localllm.core import engine_safety as E
from localllm.strata import strata_launcher as L


def until(check):
    deadline=time.monotonic()+8
    while time.monotonic()<deadline:
        value=check()
        if value:return value
        time.sleep(.02)
    raise RuntimeError('CPU lifecycle fixture deadline')


def discovery(work, frontend, isolated):
    marker=work/'metadata.pid'; release=work/'release'
    fake=work/'nvidia-smi'
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$$" > "$MARKER"\nfor i in 1 2 3 4 5 6 7 8; do\n  [ ! -f "$RELEASE" ] || break\n  /bin/sleep 0.5\ndone\nprintf "0, 8.6\\n"\n')
    fake.chmod(0o700)
    env={**P.cpu_environment(),'PATH':str(work)+':/usr/bin:/bin','MARKER':str(marker),'RELEASE':str(release)}
    code=('from serve.server_parts.engines import engine_arch_note; '
          'import sys; assert engine_arch_note({"gpu":[0],"exe":sys.argv[1]}) is None')
    with subprocess.Popen([P.PYTHON,'-B','-c',code,P.C74.ENGINE],cwd=frontend,env=env,start_new_session=True) as job:
        try:
            audit=until(lambda:marker.read_text().strip() if marker.is_file() else None)
            leader=E.proc(job.pid);child=E.proc(int(audit))
            assert leader and child and child['ppid']==leader['pid']
            st={'identity':leader,'allowed_executables':[leader['exe']],'profile':P.PROFILE,'runtime_version':P.VERSION}
            if isolated:
                assert child['sid']!=leader['sid'] and L.family(st)==[leader]
            else:
                assert child['sid']==leader['sid']
                try:L.family(st)
                except E.SafetyError as x:assert 'Unidentified process in Strata session' in str(x)
                else:raise AssertionError('Old path did not reproduce family refusal')
        finally:release.touch()
        assert job.wait(timeout=9)==0
    marker.unlink();release.unlink()


def lifetime(work):
    # The enclosing runner exits naturally after its stub has installed the
    # signal handler. No pidfile, kill(2), or real frontend/engine is involved.
    child='''import os,signal,sys,time
from pathlib import Path
out=Path(sys.argv[1]); ready=Path(sys.argv[2])
def got(*_):
    out.write_text('TERM from parent death')
    sys.exit(0)
signal.signal(signal.SIGTERM,got)
ready.write_text(str(os.getpid()))
for _ in range(60):time.sleep(.1)
'''
    parent='''from localllm.qwen4.qwen4_heretic_strata_launcher import parent_death_check
import os,subprocess,sys
p=subprocess.Popen([sys.executable,'-B','-c',sys.argv[1],sys.argv[2],sys.argv[3]],start_new_session=True,
                   preexec_fn=parent_death_check(os.getpid()))
sys.stdin.readline()
os._exit(0)
'''
    out,ready=work/'closed',work/'ready'
    with subprocess.Popen([sys.executable,'-B','-c',parent,child,out,ready],cwd=P.REPO,stdin=subprocess.PIPE,text=True) as job:
        try: until(lambda:ready.is_file())
        finally:
            job.stdin.write('\n');job.stdin.flush()
        assert job.wait(timeout=8)==0
        until(lambda:out.is_file() and out.read_text()=='TERM from parent death')


if __name__=='__main__':
    if os.geteuid()!=1000 or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        sys.exit('Exact GPU-hidden unprivileged CPU fixture required')
    P.FO.verify(P.SOURCE,P.C74.FRONTEND)
    with tempfile.TemporaryDirectory(prefix='q4-host-lifecycle-') as d:
        work=Path(d)
        discovery(work,P.SOURCE,False)
        discovery(work,P.C74.FRONTEND,True)
        lifetime(work)
    print('Old exact .74 BUILD.json query reproduced strict same-session refusal; patched metadata child isolated; kernel parent-death SIGTERM verified on CPU.')
