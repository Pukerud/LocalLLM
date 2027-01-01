"""CPU-only shape replay after the .74 differential test. No engine launch.

python3 -ISB tests/check_qwen4_legs.py SOURCE CUDA_BUILD NEW_SCRATCH
The original .74 host compiler and hidden GPUs are required. Each timing
is a sum of 65 reset+prompt calls, NOT a time to first token or inference.
"""
import hashlib
from pathlib import Path
import os
import re
import stat
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_qwen4_suffix as proof

PARITY = 'parity 65 607355 105240'
ORDER = (0, 1, 1, 0)
PARTS = {'all': range(13), 'short': (0,), 'long': (1,), 'four': range(2, 7), 'mixed': range(7, 13)}


def parse(text, enabled):
    """Require every event, in order. Times are positive integer nanoseconds."""
    if type(enabled) is not bool or type(text) is not str or not text.isascii() or not text.endswith('\n'):
        raise ValueError('Incomplete suffix timing log')
    lines = text[:-1].split('\n')
    if (len(lines) != (1042 if enabled else 2) or lines[0] != PARITY or
            lines[-1] != f'complete {int(enabled)}'):
        raise ValueError('Wrong suffix parity, length or completion')
    if not enabled:
        return {}
    samples = {}
    source = iter(lines[1:-1])
    for cache in range(2):
        for group in range(2):
            for turn, arm in enumerate(ORDER):
                rows = []
                for i in range(65):
                    prefix = f'leg {cache} {group} {turn} {arm} {i} '
                    m = re.fullmatch(prefix + r'([1-9][0-9]{0,11}) ([1-9][0-9]{0,11})', next(source))
                    if not m:
                        raise ValueError('Invalid leg timing or changed ABBA order')
                    reset, append = map(int, m.groups())
                    rows.append((reset, append, reset+append))
                samples[cache, group, turn] = rows
    return samples


def summarize(samples):
    """Median of per-pass sums; paired differences are separate statistics."""
    result = {}
    for cache in range(2):
        for name, indices in PARTS.items():
            def cost(group, turn):
                data = samples[cache, group, turn]
                return tuple(sum(row[k] for j, row in enumerate(data) if j % 13 in indices) / 1e6
                             for k in range(3))
            pairs = [(cost(g, a), cost(g, b)) for g in range(2) for a, b in ((0,1), (3,2))]
            diff = [a[2] - b[2] for a, b in pairs]
            result[cache, name] = {
                'reference_ms': tuple(map(median, zip(*(x[0] for x in pairs)))),
                'candidate_ms': tuple(map(median, zip(*(x[1] for x in pairs)))),
                'paired_ms': (min(diff), median(diff), max(diff)),
                'wins': sum(d > 0 for d in diff),
            }
    return result


def report(text):
    for (cache, name), row in summarize(parse(text, True)).items():
        print('disturbance MiB', cache*64, name, 'reference / sparse (reset,append,total), paired min/med/max',
              *[','.join(f'{v:.4f}' for v in row[k]) for k in ('reference_ms','candidate_ms','paired_ms')],
              'wins', row['wins'], '/4')


def check(src, build, out):
    # This also checks the original object, geometry, preprocessing, full reset
    # contents, header-instrumented object, policy and host-only dependencies.
    proof.check(src, build, out)
    exe = out/'shapes'
    proof.run(os.environ['CXX'], '-I'+str(out/'inspect'), '-O3', '-std=c++20', '-I'+str(src/'engine/include'),
              '-DSTRATA_Q4_OPT=1', '-UNDEBUG', '-Wall', '-Wextra', '-Werror',
              # Match the original relative __FILE__ strings in assertion diagnostics.
              '-fmacro-prefix-map='+str(HERE.parent)+'/=', HERE/'qwen4_suffix_legs.cpp',
              out/'inspect.o', out/'reference.o', '-o', exe, cwd=out)
    st = exe.lstat()
    assert st.st_uid == 1000 and st.st_nlink == 1 and st.st_mode == (stat.S_IFREG | 0o700)
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    if digest != 'c5b8a826f33208e5beb662bf4ad48f5ac24df99e5391be1982bf14824e18c11f':
        raise ValueError('Shape executable differs from the measured CPU fixture')
    print('host-only shapes', digest)
    dyn = proof.run('readelf', '-d', exe, cwd=out).decode()
    libs = re.findall(r'\(NEEDED\).*?\[(.*?)\]', dyn)
    assert set(libs) == {'libstdc++.so.6','libgcc_s.so.1','libc.so.6'} and len(libs) == 3
    assert not re.search('RPATH|RUNPATH|AUDIT|FILTER|TEXTREL', dyn)
    assert not re.search(rb'cuda|\bcu[A-Z]|strata|dlopen|fork|system|fopen|socket|exec',
                         proof.run('nm','-Du',exe,cwd=out), re.I)
    for switch in ('0', '1'):
        env = dict(PATH='/usr/bin:/bin', CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void', STRATA_Q4_OPT=switch)
        data = proof.run(exe, cwd=out, env=env)
        with (out/f'legs-{switch}.log').open('xb') as f:
            f.write(data)
        parse(data.decode('ascii'), switch == '1')
    report(data.decode('ascii'))
    print('PASS host-only synthetic shapes; no inference')


if __name__ == '__main__':
    src, build, out = map(Path, sys.argv[1:])
    check(src.resolve(strict=True), build.resolve(strict=True), out)
