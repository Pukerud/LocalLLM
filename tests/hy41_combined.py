"""GPU-hidden combined-build tests. Only the CPU fixture is ever executed."""
from pathlib import Path
import argparse
import os
import shutil
import sys
import tempfile
from unittest.mock import patch

import hy41_strata_dual as dual
sys.path.insert(0, str(dual.KIT.parent / 'hy41-combined'))
import source
from source import c, require, sha

TREE = '4fe1350af1d4a4d943ae25180bc9d79bf29c1b74dbd0360924464a2a888c5a89'
FIXTURE = {
    'hy41_strata_mock.cpp': 'cd641337232f29512cc316faa6e70b70388500ea7e23cf5aaa10a11381ba8dd0',
    'hy41_strata_turn_mock.inc': '2e9245f644a492b4566296a0d0c9f347982e61af92c1214ce06eb15dc2c45e9d',
    'hy41_strata_turn_mock.patch': '974a8b78c4a857becdd2e3a5e091d76023e658bb9517c1f3e3805cb42f651bc2',
}


def compile_combined(native, dest):
    c.offline()
    original = Path(__file__).resolve().parent
    require(source.inventory(c.manifest(native.parents[2])) == TREE and
            all(sha(original / name) == pin for name, pin in FIXTURE.items()), 'unreviewed tree or CPU fixture')
    # Do not edit the patched scheduler for tests. Supply only its mocked CUDA/forward interfaces.
    fixture = dest / 'combined-fixture'
    fixture.mkdir()
    for name in FIXTURE:
        if not name.endswith('.patch'):
            shutil.copyfile(original / name, fixture / name)
    source.apply(fixture, original / 'hy41_strata_turn_mock.patch')
    mock = fixture / 'hy41_strata_mock.cpp'
    stale = '        logits.resize(120832);'
    require(mock.read_text().count(stale) == 1, 'ambiguous mock logits')
    mock.write_text('#include <cmath>\n' + mock.read_text().replace(stale, stale + '''
        if (rewinds == 1 && std::getenv("TURN_BAD_LOGITS")) logits.back() = 1;
        if (rewinds == 1 && std::getenv("TURN_NAN_LOGITS")) logits.back() = std::nanf("");'''))
    cache = fixture / 'hy41_strata_turn_mock.inc'
    text = 'static int rewinds = 0;\n' + cache.read_text()
    for kind in ('COPY', 'TRUNCATE', 'REWIND'):
        key = 'TURN_' + kind + '_ERROR'
        test = f'std::getenv("{key}")'
        require(text.count(test) == 1, 'ambiguous mock fault')
        text = text.replace(test, f'({test} || (rewinds >= 2 && std::getenv("AFTER_{key}")))')
    require(text.count('idx.advance(pos);') == 1, 'ambiguous rewind')
    cache.write_text(text.replace('idx.advance(pos);', 'idx.advance(pos); ++rewinds;'))
    with patch.object(dual, 'HERE', fixture):
        return dual.compile_fixture(native, dest)


def main():
    c.offline()
    import hy41_strata_followup as turn
    import hy41_strata_http as http
    import hy41_strata_monitor as monitor
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('test', choices=('protocol', 'http'))
    ap.add_argument('tree', type=Path)
    ap.add_argument('header', type=Path)
    ap.add_argument('--packaged', type=Path)
    args = ap.parse_args()
    tree = args.tree.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        if args.test == 'protocol':
            native = tree / source.NATIVE
            dual.placement(native, args.header)
            exe = compile_combined(native, stage)
            turn.protocol(exe, preflight=True)
            dual.server_roundtrip(tree, exe)
        else:
            original = monitor.check

            def check(svc, request):
                original(svc, request)
                turn.turns(svc, request, True, stage / 'turn-counts')

            if args.packaged:
                require(sha(args.packaged / source.SERVER) == source.ROUTER, 'unreviewed router')
            with patch.object(monitor, 'check', check), patch.dict(os.environ, TURN_TRACE='1'):
                http.run(tree, args.header, stage, args.packaged, compiler=compile_combined)
        print('COMBINED_CPU_OK', args.test, 'synthetic data only')


if __name__ == '__main__':
    main()
