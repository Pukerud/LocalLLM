"""Once-only, GPU-hidden build into an empty operator-created runtime. Never used by a serving worker."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
from urllib.request import urlopen
import zipfile

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from localllm.hive import ajax_profile as P, llama_files as F
from localllm.hive.llama_files import need
from localllm.models.glimmer import profile as G

UV = 'https://files.pythonhosted.org/packages/82/2e/71128f4d8235d7d82560f0c9ab305f26880a2122e4402f464dff7aae14f1/uv-0.14.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl'
BWRAP = 'https://archive.ubuntu.com/ubuntu/pool/main/b/bubblewrap/bubblewrap_0.6.1-1ubuntu0.3_amd64.deb'
LOCKS = {'app': '348cc900a89afc67c3fa11894cd732608bccff5cd3ffd3d61383ebd23a13de10',
         'router': P.ROUTER_LOCK}
RT = P.RT
BROWSER = 'b7a28c3a43a7008dd02585e2e60c391c08983f7a099149caed63c9f13f57b752'
CHROME_TREE = 'e0c22ef65335c0251dabab292bbd743cee16223b6f9d822acc8fdf4bd5592310'


# Import only. No availability query, CUDA context, checkpoint or server during preparation.
ROUTER_PROBE = '''
from pathlib import Path
import os, sys
rt = Path(sys.argv[1])
assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['NVIDIA_VISIBLE_DEVICES'] == 'void'
assert sys.version_info[:3] == (3, 12, 12) and Path(sys.prefix) == rt / 'router'
sys.path.insert(0, str(rt / 'jeff/src'))
import jeff.server, jeff.models, jeff.lora, peft, torch, torchvision, transformers
assert Path(jeff.server.__file__).resolve().is_relative_to(rt / 'jeff/src')
assert all(Path(m.__file__).resolve().is_relative_to(rt / 'router') for m in (torch, torchvision, transformers, peft))
assert torch.__version__ == '2.14.0+cu130' and torchvision.__version__ == '0.29.0+cu130'
assert torch.version.cuda == '13.0' and 'sm_86' in torch._C._cuda_getArchFlags().split()
assert not torch.cuda.is_initialized() and jeff.server.service.model is None
'''


def check_browser(folder):
    digest = hashlib.sha256()
    for f in sorted(folder.rglob('*')):
        need(not f.is_symlink() and (f.is_dir() or f.is_file()), 'Unsafe browser entry')
        if f.is_file():
            digest.update(str(f.relative_to(folder)).encode() + b'\0' + bytes.fromhex(F.digest(f)))
    need(digest.hexdigest() == CHROME_TREE and (folder / P.CHROME / 'chrome').is_file(), 'Chrome release changed')


def download(url, pin):
    with urlopen(url, timeout=60) as r:
        data = r.read(128 << 20)
        need(r.status == 200 and r.url.startswith('https://') and hashlib.sha256(data).hexdigest() == pin,
             'Pinned runtime download mismatch')
        return data


def release(repo, commit, digest):
    data = download('https://codeload.github.com/' + repo + '/tar.gz/' + commit, digest)
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as src:
        need(hasattr(tarfile, 'data_filter'), 'Safe tar filter required')
        src.extractall(path=RT, filter='data')
    name = repo.split('/')[1]
    (RT / (name + '-' + commit)).rename(RT / name)


def run(*args, cwd=None):
    subprocess.run(args, check=True, cwd=cwd, stdin=subprocess.DEVNULL, timeout=750)


def build():
    need(sys.flags.isolated and sys.flags.no_site and os.getuid() == os.geteuid() == 1000 and
         os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('NVIDIA_VISIBLE_DEVICES') == 'void',
         'Build requires GPU-hidden owner')
    P.safe_dir(RT, 1000)
    tmp = Path.cwd()
    need(tmp.parent == P.A.ROOT and not any(RT.iterdir()) and not any(tmp.iterdir()), 'Fresh isolated build required')
    os.umask(0o077)
    os.environ.clear()
    os.environ.update(HOME=str(tmp), PATH='/usr/bin:/bin', LANG='C.UTF-8', CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void',
                      UV_CACHE_DIR=str(tmp / 'cache'), UV_LINK_MODE='copy', UV_NO_CONFIG='1', UV_NO_PROGRESS='1',
                      UV_PYTHON_INSTALL_DIR=str(RT / 'python'), UV_CONCURRENT_DOWNLOADS='3', UV_CONCURRENT_INSTALLS='2')
    for app, pin in LOCKS.items():
        need(F.digest(P.MENU / 'scripts/ajax' / (app + '.lock')) == pin, 'Unexpected dependency resolution')
    need(F.digest(G.SEAL) == P.CUDA_SEAL and F.checked_json(G.SEAL) ==
         {'commit': P.CUDA, 'sha256': F.runtime_hashes(G.RUNTIME)}, 'CUDA source seal changed')
    shutil.copytree(G.RUNTIME, RT / 'cuda')
    need(all(F.digest(RT / 'cuda' / f) == h for f, h in F.checked_json(G.SEAL)['sha256'].items()), 'CUDA copy mismatch')
    print('CUDA copy verified', flush=True)
    release('odysseus-dev/odysseus', P.ODY, '2f1e22c117a8355de94a8601b9a4e89a77c4ced02dd5dfbd3b7141afb5dc3d66')
    release('firelex/jeff', P.JEFF, '3397b61148c48f540f25e1084276b4ab3abcbe4e276e4f6c9fad75e3cf8d06f4')
    (RT / 'hosts').write_text('127.0.0.1 localhost\n')
    (RT / 'passwd').write_text('agent:x:1000:1000:Agent:/work:/bin/sh\n')
    (RT / 'group').write_text('agent:x:1000:\n')
    (RT / 'odysseus/logs').mkdir(exist_ok=True)
    (tmp / 'b.deb').write_bytes(download(BWRAP, '706763714e5d19fc7ab2572a6418506e3a4a5d5960e99309707b58117e6b40cb'))
    run('/usr/bin/dpkg-deb', '-x', 'b.deb', 'b')
    shutil.copy2(tmp / 'b/usr/bin/bwrap', RT / 'bwrap')
    need(F.digest(RT / 'bwrap') == 'bf6cf3d4456665f5d80c14eb79a76e0ce87b39a0883e614a161658b4ec33492c', 'Wrong sandbox')
    uv = tmp / 'uv'
    with zipfile.ZipFile(io.BytesIO(download(UV, 'db600d1278ae358b79cad74f956e1e147a9d234303dbf67c2749bb9f0446bb66'))) as wheel:
        name, = [f for f in wheel.namelist() if f.endswith('/scripts/uv')]
        uv.write_bytes(wheel.read(name))
    uv.chmod(0o700)
    run(uv, 'python', 'install', '3.12.12', '--no-bin')
    interpreter, = (RT / 'python').glob('cpython-3.12.12-*/bin/python3.12')
    for name in LOCKS:
        run(uv, 'venv', '--python', interpreter, RT / name)
        py = RT / name / 'bin/python'
        extra = ['--torch-backend', 'cu130'] if name == 'router' else []
        run(uv, 'pip', 'sync', '--require-hashes', '--only-binary', ':all:', '--python', py, *extra,
            P.MENU / 'scripts/ajax' / (name + '.lock'))
        run(uv, 'pip', 'check', '--python', py)
        print(name + ' dependencies verified', flush=True)
    run(RT / 'router/bin/python', '-IB', '-c', ROUTER_PROBE, RT)
    run(RT / 'app/bin/python', '-IB', RT / 'odysseus/scripts/install_agent_browser.py', tmp / 'browser')
    shutil.copy2(tmp / 'browser/0.35.0/agent-browser-linux-x64', RT / 'agent-browser')
    need(F.digest(RT / 'agent-browser') == BROWSER, 'Agent browser changed')
    shutil.copytree(tmp / '.agent-browser/browsers', RT / 'browsers', symlinks=True)
    check_browser(RT / 'browsers')
    for f in RT.rglob('*'):
        st = f.lstat()
        if not f.is_symlink():
            need(not st.st_mode & 0o6000 and (f.is_dir() or f.is_file()), 'Unsafe runtime file type or mode')
            if f.is_file() and st.st_nlink != 1:
                copy = f.with_name(f.name + '.single')
                need(not copy.exists(), 'Unexpected runtime copy')
                shutil.copy2(f, copy)
                copy.replace(f)
            f.chmod(0o755 if f.is_dir() or st.st_mode & 0o111 else 0o644)
    print(json.dumps(P.runtime_seal(P.tree(RT, owner=1000))), flush=True)


if __name__ == '__main__':
    build()
