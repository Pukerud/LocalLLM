"""Exact Qwen4 frontend overlay: PR #7782 plus external Hive lifecycle ownership."""
import hashlib
import os
from pathlib import Path
import subprocess

SOURCE_PIN = 'ac85058cad203cbd5aa2ea726fe2156a162eb0ef'  # Strata PR #7774 on v0.2.25
SERVE_PIN = '411887d787fba198e1753dae8a2aa558e6eec40c'  # PR #7782; do not follow moving branches
SERVE_REPO = 'https://github.com/zacharyblasczyk/Strata.git'
BASE = 'terminal/serve/'
SERVER = BASE + 'server.py'
RAW_SERVER = '0a7b7545a460b70b23def8a0d50bfb10fda47b4c7251f125718ba88eb2742fb0'
RAW_FRONTEND = '8f655aaccd3749d3e3e89ef5872678d301a96efd34be2af11b690ff6c251faa3'
PR = {
    BASE+'frontend.py': 'ab0acc7c7031554b97af57f495bcde519e342a948d705c4684eb5a830f148e85',
    SERVER: 'f69faa0b8671611bddc483ea6d6dfd264dc58f2f8980ff95caeadf917bb1acaa',
    BASE+'test_tool_format.py': '49428a5f47054796fa2c3140ec33838c4b628b97cd426648826636446ba9fc71',
    BASE+'test_qwen4_template.py': 'e2b7a6d54f80b0f3c1f85e95d85b838abc7214b4d7e24f1bf5e71f78ef13153d',
}
GATE = b'Engine restart requires a fresh HostLLM/Hive ownership, rental and hardware check'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def final_server(data):
    if sha(data) != PR[SERVER]:
        raise ValueError('Pinned Qwen4 serve preimage differs')
    edits = (
        (b'        info = dict(self.info)\n        self.starting = True ',
         b'        if os.environ.get("STRATA_EXTERNAL_LIFECYCLE") == "1":\n'
         b'            raise EngineDied("'+GATE+b'")\n'
         b'        info = dict(self.info)\n        self.starting = True '),
        (b'        hook_failed = None\n        if self.before_load:',
         b'        if os.environ.get("STRATA_EXTERNAL_LIFECYCLE") == "1":\n'
         b'            raise EngineDied("'+GATE+b'")\n'
         b'        hook_failed = None\n        if self.before_load:'),
        (b'            if path == "/settings":\n                self._settings()',
         b'            if (os.environ.get("STRATA_EXTERNAL_LIFECYCLE") == "1" and\n'
         b'                    path in ("/load", "/unload", "/v1/load", "/v1/unload", "/v1/vram", "/config")):\n'
         b'                self._json(409, {"error": {"type": "server_error", "message": "'+GATE+b'"}})\n'
         b'                return\n'
         b'            if path == "/settings":\n                self._settings()'),
    )
    for old, new in edits:
        if data.count(old) != 1:
            raise ValueError('External lifecycle patch anchor differs')
        data = data.replace(old, new)
    return data


def verify(source):
    source = Path(source)
    git = ['git', '-c', 'safe.directory='+str(source), '-C', str(source)]
    if subprocess.check_output(git+['rev-parse','HEAD'], text=True).strip() != SOURCE_PIN:
        raise ValueError('Qwen4 engine checkout identity differs')
    changed = set(subprocess.check_output(git+['diff','HEAD','--name-only'], text=True).splitlines())
    if changed != {SERVER,BASE+'frontend.py',BASE+'test_tool_format.py'}:
        raise ValueError('Unexpected edits in Qwen4 engine checkout')
    stray = set(subprocess.check_output(git+['ls-files','--others','--exclude-standard','--','terminal'], text=True).splitlines())
    if stray != {BASE+'test_qwen4_template.py'}:
        raise ValueError('Unexpected untracked Qwen4 runtime sources')
    for name, want in (PR | {SERVER: FINAL_SERVER_SHA}).items():
        p = source/name
        if p.is_symlink() or sha(p.read_bytes()) != want:
            raise ValueError('Qwen4 overlay differs: '+name)


def apply(source):
    if os.geteuid() != 1000 or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Overlay preparation must use unprivileged GPU-hidden owner')
    source = Path(source)
    git = ['git','-C',str(source)]
    if subprocess.check_output(git+['rev-parse','HEAD'], text=True).strip() != SOURCE_PIN:
        raise ValueError('Qwen4 engine checkout identity differs')
    original = {SERVER:RAW_SERVER, BASE+'frontend.py':RAW_FRONTEND,
                BASE+'test_tool_format.py':'c049906f604ba1b1f75dfe528304b074a3364e2665f0a2076a30ce1032da3482'}
    for path, expected in PR.items():
        out = source/path
        want = FINAL_SERVER_SHA if path == SERVER else expected
        if out.exists() and not out.is_symlink() and sha(out.read_bytes()) == want:
            continue
        if out.is_symlink() or (out.exists() and sha(out.read_bytes()) != original.get(path)):
            raise ValueError('Qwen4 overlay preimage differs: '+path)
        data = subprocess.check_output(git+['show', SERVE_PIN+':'+path])
        if sha(data) != expected:
            raise ValueError('Qwen4 upstream PR blob changed: '+path)
        if path == SERVER:
            data = final_server(data)
        if sha(data) != want:
            raise ValueError('Qwen4 overlay postimage differs: '+path)
        out.write_bytes(data)
    verify(source)


FINAL_SERVER_SHA = 'ec3be3ad4343a2ca34f1cdbd49d01d3b1398b9f23f9289966384c9ecffbb67d5'

if __name__ == '__main__':
    import sys
    apply(Path(sys.argv[1]))
