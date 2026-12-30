"""Derive a fresh, qualification-only tree. No worker imports, network or GPU access."""
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

HERE = Path(__file__).resolve().parent
KIT = HERE.parent / 'hy41-strata'
sys.path.insert(0, str(KIT))
import bundle
import candidate as c
import host_review as host
from candidate import require, sha
from dependencies import inventory

BASE = 'f07f19adcbf4155fa9a96fdc000acf5b2e80f40d354cd43b2a6080718d421a21'
EXTRA = {
    'hy41-followup/turn.patch': '536dec2af89ed5830377ee79c881a1dd29264f4311f6de14883d17df6663a899',
    'hy41-followup/gsq_turn.inc': 'f6a8e5e45611a3d36380d0d2a0cc2627e5dcbc756e889c4eb1b1bf33ea32ae09',
    'hy41-decode/widths.patch': '434c29e9b4f7e79d684c2c56b8d64496e3c4dd4f7a0408f8aba0bb41ddd458ba',
    'hy41-combined/gsq_replay.inc': '57d6dadcd6edfc2dadc1d00aeddf1d287478d60f5878f6b9f52212a601b66dac',
    'hy41-combined/qualification.patch': '6526daadb57c23ae2f0ed3348e52e364ea156e905378aef4194c5e9b07dd28ce',
}
NATIVE = 'engine/src/hy4flash_gguf/'
SERVER = 'terminal/serve/server.py'
ROUTER = '8dba7445f02493cd5c360681ab2f441be6298a765ca98a76f8c34bc62f9d77ba'


def apply(folder, patch):
    for flags in (['--check'], [], ['--reverse', '--check']):
        sp.run(['git', 'apply', '--no-index', '--whitespace=error', *flags, patch],
               cwd=folder, check=True, timeout=12)


def prepare(repo, tree):
    c.offline()
    require(c.HERE == KIT and sha(KIT / 'bundle.py') == host.CONTROL_BUILDER and
            all(sha(KIT / k) == v for k, v in bundle.INPUTS.items()) and
            all(sha(host.INPUT_DIR / k) == v for k, v in host.INPUTS.items()) and
            all(sha(HERE.parent / k) == v for k, v in EXTRA.items()), 'source input mismatch')
    bundle.prepare(repo, tree)
    native = tree / NATIVE
    for name in host.INPUTS:
        if name.endswith('.patch'):
            apply(native, host.INPUT_DIR / name)
        else:
            require(not (native / name).exists(), 'duplicate tuning include')
            shutil.copyfile(host.INPUT_DIR / name, native / name)
    original = c.manifest(tree)
    require(len(original) == 5200 and inventory(original) == BASE, 'not the complete tuned source')
    # turn.patch uses flat paths. Only move the three reviewed results back.
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        entries = [tree / SERVER, native / 'serve.cpp', native / 'gsq_dual.inc']
        for path in entries:
            shutil.copyfile(path, stage / path.name)
        apply(stage, HERE.parent / 'hy41-followup/turn.patch')
        for path in entries:
            shutil.copyfile(stage / path.name, path)
    for name in EXTRA:
        if name.endswith('.inc'):
            dest = native / Path(name).name
            require(not dest.exists(), 'duplicate checkpoint include')
            shutil.copyfile(HERE.parent / name, dest)
    apply(native, HERE.parent / 'hy41-decode/widths.patch')
    require(sha(native / 'mat.cu') == '957cf7a60b129b290ef426f1031707831dc22473891717286887b3287334b4bc' and
            sha(native / 'gsq_dual.inc') == '4cab31b864f2de2b1c9f50411b47e86c9a339bf335948e67817eb6821b4ce436' and
            sha(native / 'serve.cpp') == '4cf8cfa939e324a301e7868e27a2abed2bfb6d18dbeae22b850aac8f9bbc64c2' and
            sha(tree / SERVER) == ROUTER, 'not the independently screened experiments')
    apply(native, HERE / 'qualification.patch')
    combined = c.manifest(tree)
    changed = {k for k in original.keys() | combined.keys() if original.get(k) != combined.get(k)}
    require(len(combined) == 5202 and changed == {SERVER} | {NATIVE + k for k in
            ('serve.cpp', 'gsq_dual.inc', 'gsq_turn.inc', 'mat.cu', 'gsq_replay.inc')}, 'unreviewed source changes')
    print('COMBINED_SOURCE', len(combined), inventory(combined), flush=True)
    return combined


if __name__ == '__main__':
    repo, out = map(Path, sys.argv[1:])
    prepare(repo.resolve(strict=True), out.absolute())
