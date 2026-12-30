"""Development-host CPU only: compare scheduling decisions, never estimate GPU tok/s."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
from unittest.mock import patch

from hy41_strata_dual import compile_fixture, compile_mock, KIT, pipe, require
from hy41_strata_vision import http, protocol_checks

TUNE = KIT.parent / 'hy41-tuning'


def variant(native, dest, files, change):
    dest.mkdir(mode=0o700)
    for file, sha in files.items():
        require(http.kit.sha(native / file) == sha, 'unreviewed baseline: ' + file)
        shutil.copyfile(native / file, dest / file)
    args = ['git', 'apply', '--no-index', '--whitespace=error', TUNE / change]
    for options in (['--check'], [], ['--reverse', '--check']):
        sp.run(args + options, cwd=dest, check=True, timeout=10)


def observe(exe, chunk, short, *, both=False, skew=0, join_stride=None, replay=False):
    joining = join_stride is not None
    require(not joining or (not both and chunk == 32 and join_stride in (1, 4)), 'unexpected mid-stream fixture')
    admitted_at = None
    lengths = [7092, 7092]
    caps = [24, 24]
    if both:
        # Model admission jitter deterministically as a gap in remaining work.
        lengths[short] -= skew * chunk
    else:
        lengths[short], caps[short] = 45, 128
    prompts = [','.join([tag]*n) for tag, n in zip(('31', '41'), lengths)]
    requests = [f'BGEN {i} {caps[i]} {prompts[i]}' for i in (0, 1)]
    with tempfile.TemporaryFile('w+t') as trace, patch.dict(os.environ, MOCK_GSQ_TRACE='1', MOCK_GSQ_CHUNK=str(chunk)):
        with pipe(exe, trace=trace) as (send, read):
            send(requests[short] if joining else '\n'.join(requests))
            got, done = [0, 0], set()
            while len(done) != 2:
                f = read()
                if f[0] in ('DONE', 'BADM'):
                    if joining and f == ['BADM', str(1-short), '1']:
                        # Pipe delivery can take additional turns. Use the actual
                        # admission point, not a wall-clock assumption or sleep.
                        require(admitted_at is None and 8 <= got[short] < 64, 'late or repeated admission')
                        admitted_at = got[short]
                    continue
                slot = int(f[1])
                require(slot not in done, 'late emissions')
                if f[0] == 'BT':
                    require(int(f[2]) == (31, 41)[slot], 'mixed slot content')
                    got[slot] += 1
                    if joining and slot == short and got[slot] == 8:
                        send(requests[1-short])
                else:
                    require(f[:4] == ['BDONE', str(slot), str(caps[slot]), 'length'], 'missing final sample')
                    if both:
                        stats = dict(field.split('=', 1) for field in f[5:])
                        require(int(stats['gsq_overlap']) > 0, 'lost paired retrieval decode overlap')
                    done.add(slot)
            require(got == caps, 'incomplete output')
        trace.seek(0)
        steps = [tuple(map(int, s.split())) for s in trace]
    prime = [(b, phase * chunk, 1 if phase else chunk, 1) for _ in range(2) for phase in (0, 1) for b in (0, 1)]
    if replay:
        require(chunk == 32, 'wrong replay geometry')
        tails = [(0, 2048, 1, 1), (1, 2048, 32, 1)]
        for b, pos, size, emit in tails:
            prime.extend((b, at, 32, 0) for at in range(0, pos, 32))
            prime.extend([(b, pos, size, emit), (b, pos+size, 32, 0), (b, pos+size+32, 32, 0)])
        prime.extend(tails)
    require(steps[:len(prime)] == prime, 'unexpected pre-READY calls')
    steps = steps[len(prime):]
    seen, emitted, reads = [0, 0], [0, 0], [0, 0]
    interruptions = []
    between = longest = 0
    for b, at, size, emit in steps:
        require(at == seen[b] and 1 <= size <= chunk, 'hole, replay or wrong step')
        if not emitted[b]:
            reads[b] += 1
            if b != short and 0 < emitted[short] < caps[short]:
                interruptions.append(emitted[short])
                longest = max(longest, between)
                between = 0
        else:
            require(size == 1 and emit, 'wrong decode quantum')
        seen[b] += size
        require(emit == int(seen[b] >= lengths[b]), 'unscored emission')
        if emit:
            emitted[b] += 1
            if b == short:
                between += 1
    require(emitted == caps and seen == [n + cap - 1 for n, cap in zip(lengths, caps)], 'skipped work')
    if joining:
        require(admitted_at is not None and reads[1-short] == 222, 'lost joining prompt')
        # Slot 0 advances first each pass. A long read in slot 0 can
        # interrupt at admission; slot 1 can interrupt only one token later.
        eligible = range(admitted_at + 1 - short, caps[short])
        require(interruptions == [n for n in eligible if n % join_stride == 0], 'unexpected mid-stream scheduling')
        print('MOCK_JOINING', chunk, 'short slot', short, 'stride', join_stride, 'admitted after', admitted_at,
              'competing reads', len(interruptions), 'total long reads', reads[1-short])
    return reads, len(interruptions), longest


def scheduler(tree):
    native = tree / 'engine/src/hy4flash_gguf'
    with tempfile.TemporaryDirectory() as tmp:
        here = Path(tmp)
        alt = here / 'tuned'
        variant(native, alt, {'gsq_dual.inc': '8a79a91cae7e1eb87b854e356c5dde536c0f8bf05d1255be1310fbb99dc853b6',
                               'serve.cpp': '47166b53d304fdb5d7fb92d67dd1c883b3a2c21475c0720773257912cdcfa2b0',
                               'main.cpp': '15a051107e061ccf9637ff34a320793c12ccbaab463bf898c9d458fd37f7013b'},
                'turns.patch')
        baseline, candidate = compile_mock(native, here), compile_fixture(alt, alt)
        protocol_checks(candidate)
        for chunk in (32, 64, 128):
            old_reads, _, _ = observe(baseline, chunk, 0, both=True)
            new_reads, _, _ = observe(candidate, chunk, 0, both=True)
            want = (7092 + chunk - 1) // chunk
            require(old_reads == new_reads == [want, want], 'unexpected paired passes')
            print('MOCK_PAIRED', chunk, 'prompt steps', old_reads, new_reads)
            for short in (0, 1):
                skewed, _, _ = observe(candidate, chunk, short, both=True, skew=8)
                require(skewed[short] == want - 8 and skewed[1-short] == want, 'extra passes in the read tail')
                print('MOCK_STAGGERED_OVERLAP', chunk, 'short slot', short, 'prompt steps', skewed)
                _, old, _ = observe(baseline, chunk, short)
                _, new, longest = observe(candidate, chunk, short)
                require(old >= min(126, want-2) and 31 <= new <= 32 and longest <= 4,
                        'unbounded read starvation or no reduction in competing reads')
                print('MOCK_COMPETING', chunk, 'short slot', short, 'read steps between first/last emission', old, new,
                      'largest write burst', longest)
                if chunk == 32:
                    observe(baseline, chunk, short, join_stride=1)
                    observe(candidate, chunk, short, join_stride=4)
    print('MOCK_TURNS_OK: native scheduler with synthetic forward only, not GPU throughput')


if __name__ == '__main__':
    http.kit.offline()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tree', type=lambda s: Path(s).resolve(strict=True))
    scheduler(parser.parse_args().tree)
