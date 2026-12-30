"""Separate Linux CPU host only. Exercise the patched protocol with a synthetic forward.

Use a fresh pinned, patched source tree, NOT the CUDA executable or a live server.
No ports, model payloads, credentials, requests to Hive or GPU clients.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess as sp
import sys
import tempfile
import threading
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
KIT = HERE.parent / 'scripts/hy41-strata'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def placement(native, path):
    with path.open('rb') as f:
        data = f.read(5491328)
    require(hashlib.sha256(data).hexdigest() == '0616b481d47ac9739a93f25182d88b98dc10b7549a5b4149c4aaf79853d70fd7',
            'wrong GCSA-F16 directory')
    text = (native / 'peer_tier.cu').read_text()
    owners = list(map(int, re.search(r'constexpr int owner\[42\] = \{([0-3,]+)\}', text)[1].split(',')))
    require(len(owners) == 42 and owners[0] == 0, 'bad layout')
    sizes = [0] * 4
    by_block = [0] * 42
    seen = set()
    targets = set()
    at = data.index(struct.pack('<Q', 13) + b'output.weight')
    for _ in range(1379):
        n, = struct.unpack_from('<Q', data, at)
        name = data[at + 8:at + 8 + n].decode()
        at += 8 + n
        dims, = struct.unpack_from('<I', data, at)
        shape = struct.unpack_from('<' + 'Q' * dims, data, at + 4)
        at += 4 + 8 * dims
        kind, = struct.unpack_from('<I', data, at)
        at += 12
        m = re.fullmatch(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight', name)
        if m:
            block = int(m[1])
            require(shape == (1536, 1536, 512), 'bad expert dimensions')
            size = 1536 * 1536 * 512 // 256 * {10: 84, 11: 110, 12: 144, 23: 136}[kind]
            sizes[owners[block]] += size
            by_block[block] += size
            seen.add((block, m[2]))
        m = re.fullmatch(r'blk\.(\d+)\.(attn_output|ffn_down_shexp|ffn_routed_up)\.weight', name)
        if m and 8 <= int(m[1]) < 40:
            require(kind == 1 and len(shape) == 2 and shape[1] == 3072 and
                    shape[0] in ((8192, 16384) if m[2] == 'attn_output' else (1536,)), 'bad projection')
            targets.add(name)
    require(len(targets) == 96 and seen == {(i, role) for i in range(1, 42) for role in ('gate', 'up', 'down')},
            'missing projection')
    require(sizes == [m << 20 for m in (3987, 18252, 18171, 18171)], 'unexpected partition')
    print('HEADER_ONLY: 96 F16 targets; 123 expert stacks; routed MiB', [n >> 20 for n in sizes])
    require(all(n % (1 << 20) == 0 for n in by_block), 'non-integral payload MiB')
    return tuple(owners), tuple(n >> 20 for n in by_block)


def compile_mock(native, dest):
    import host_review as review
    if (native / 'gsq_row.inc').exists():
        from hy41_native import fixture
        return fixture(native, dest)
    if (native / 'gsq_replay.inc').exists():
        from hy41_combined import compile_combined
        return compile_combined(native, dest)
    require(review.c.sha(native / 'gsq_dual.inc') == '93c85247ec8b8318485f6769ebbf1f3280297370aba3a16e341f1318b8587058'
            and all(review.c.sha(review.INPUT_DIR / name) == pin for name, pin in review.INPUTS.items()),
            'candidate loop or host inputs differ')
    return compile_fixture(native, dest)


def compile_fixture(native, dest):
    """Call after proving the exact scheduler variant; only the CPU mock links here."""
    src = (native / 'serve.cpp').read_text()
    lines = src[src.index('class Lines {'):src.index('#include "gsq_dual.inc"')]
    (dest / 'lines.inc').write_text(lines)
    main = (native / 'main.cpp').read_text()
    (dest / 'gate.inc').write_text(main[main.index('// LocalLLM gate:'):main.index('// End LocalLLM gate.')])
    exe = dest / 'strata-hy4'
    sp.run([*shlex.split(os.environ.get('CXX', 'c++')), '-std=c++17', '-O1', '-pthread', '-I', dest,
            '-I', native, HERE / 'hy41_strata_mock.cpp', '-o', exe], check=True)
    return exe


@contextmanager
def pipe(exe, *, trace=None):
    p = sp.Popen([exe], stdin=sp.PIPE, stdout=sp.PIPE, stderr=trace, text=True)
    def send(line):
        p.stdin.write(line + '\n')
        p.stdin.flush()
    def read():
        msg = p.stdout.readline().split()
        require(msg, 'early EOF')
        return msg
    try:
        require('batch_slots=2' in read() and read() == ['READY', '1048576', 'stop'], 'ready')
        yield send, read
    finally:
        if p.poll() is None:
            send('QUIT')
        p.stdin.close()
        p.stdout.close()
        require(p.wait(timeout=4) == 0, 'fixture failed')


def protocol(exe):
    for flag in ('LOW_HEADROOM', 'NO_SECOND_KV', 'PARTIAL_EXPERTS', 'BAD_PRIME', 'PARITY_FAIL'):
        retired = sp.run([exe], env={**os.environ, flag: '1'}, input=b'', capture_output=True, timeout=5)
        require(retired.returncode == 2 and b'READY' not in retired.stdout, 'false readiness')
    for fault in ('FORWARD_FAULT', 'NONFINITE'):
        bad = sp.run([exe], env={**os.environ, fault: '1'}, input=b'BGEN 0 1 7\n', capture_output=True, timeout=5)
        require(bad.returncode == 3 and b'BT ' not in bad.stdout, 'forward failure not propagated')
    eof = sp.run([exe], input=b'', capture_output=True, timeout=5)
    require(eof.returncode == 0 and b'READY' in eof.stdout, 'unclean EOF')
    with pipe(exe) as (send, read):
        for line in ('BGEN 2 1 3', 'BGEN 1 1 120832', 'BGEN 0 1048575 1,2', 'BGENI 0 3 missing 4', 'GEN 2 3',
                     'BGEN 0 1 1,,2', 'BGEN 0 1 2a', 'BGEN 0 4294967297 1', 'BGEN 0 1 4294967297', 'BGENI 0 1 7'):
            send(line)
            require(read()[0] == 'ERR', 'invalid input accepted')
        send('BGEN 0 70 31,2,3\nBGEN 1 16 ' + ','.join(['41'] * 129))
        trace, finished = [], set()
        while len(finished) != 2:
            f = read()
            if f[0] == 'BT':
                b = int(f[1])
                require(int(f[2]) == (31, 41)[b], 'history leak')
                trace.append(b)
                if b == 1 and trace.count(1) == 3:
                    send('BSTOP 0')
            elif f[0] == 'BDONE':
                b = int(f[1])
                require(f[3] == ('cancel', 'length')[b], 'misdirected stop')
                finished.add(b)
        require(trace.count(1) == 16 and 5 <= trace.count(0) < 70 and
                [0, 1, 0, 1] in [trace[i:i+4] for i in range(len(trace))], 'no fair interleave')
        for b, file, expected in ((0, 'left.bin', 50), (1, 'right.bin', 54)):
            send(f'BGENI {b} 1 {file} 43,5')
            require([read()[0], read()[0], read(), read()[0]] == ['DONE', 'BADM', ['BT', str(b), str(expected)], 'BDONE'],
                    'picture dispatch')
        for ids, reused in (('43,5', 0), ('43,5,43,14', 3), ('43,7', 0), ('99', 0)):
            send('BGEN 0 2 ' + ids)
            if reused:
                require(read() == ['RESUME', str(reused)], 'lost text prefix')
            require(read()[0] == 'DONE' and read()[0] == 'BADM', 'admission')
            require(read() == ['BT', '0', ids.split(',')[0]], 'prefix mismatch')
            if ids != '99':
                require(read()[0] == 'BT', 'missing token')
            require(read()[3] == ('stop' if ids == '99' else 'length'), 'finish')
    print('MOCK_PIPE_OK: context, errors, two admissions, chunk fairness, targeted stop, images, text prefixes, EOS')


def server_roundtrip(tree, exe):
    sys.path.insert(0, str(tree / 'terminal'))
    from serve import server, hy4_kind
    require(Path(server.__file__).resolve() == tree / 'terminal/serve/server.py', 'wrong server')
    cfg = {'arch': 'hy4-flash', 'exe': str(exe), 'backend': 'cuda', 'parallel': 2, 'drafting': 'off',
           'args': ['--native', 'fixture.gguf', '--context', '1048576', '--localllm-gsq-dual']}
    args = hy4_kind.engine_args(cfg, announce=False)
    require(args[args.index('--parallel') + 1] == '2', 'parallel not forwarded')
    def forbidden(*a, **kw):
        raise AssertionError('no desktop management in trial')
    def confirm_mock(p):
        require(p.poll() is None and Path(f'/proc/{p.pid}/exe').resolve() == exe and
                p.args == [str(exe), '--serve', *args], 'incorrect synthetic child')
        return True
    with patch.object(server.lifeline, 'popen', forbidden), patch.object(server, 'end_leftover_engines', forbidden), \
            patch.object(server.oomd_pacer, 'make_room', forbidden), patch.object(server.oomd_pacer, 'start', forbidden):
        with patch.object(sp.Popen, 'terminate', forbidden), patch.object(sp.Popen, 'kill', forbidden):
            for kw in ({'env': {**os.environ, 'FALSE_READY': '1'}}, {'lazy': True}, {'retry_args': ['--fit']},
                       {'env': {**os.environ, 'BAD_PRIME': '1'}}, {'gsq_confirm': None}, {'gsq_confirm': lambda p: False}):
                try:
                    server.StrataEngine(str(exe), args, cwd=str(exe.parent), **{'gsq_confirm': confirm_mock, **kw})
                except RuntimeError as exc:
                    require('GSQ trial:' in str(exc), 'unexpected startup error')
                else:
                    raise RuntimeError('start gate accepted unsafe config or readiness')
            engine = server.StrataEngine(str(exe), args, cwd=str(exe.parent), env=dict(os.environ), gsq_confirm=confirm_mock)
    try:
        require(engine.batch == 2 and engine.max_context == 1048576 and engine.hy4_engine, 'wrong server route')
        def one(label, pic=None):
            stamp = []
            cancel = threading.Event()
            for token in engine.generate([label] * 151, 34, {'temperature': 0.0}, cancel, pic):
                if token is not None:
                    require(token == label + {None: 0, 'left.bin': 7, 'right.bin': 11}[pic], 'slot crossover')
                    stamp.append(time.monotonic_ns())
            require(len(stamp) == 34, 'incomplete request')
            return stamp
        one(24)
        for images in (False, True):
            with ThreadPoolExecutor(2) as pool:
                a = pool.submit(one, 22, 'left.bin' if images else None)
                b = pool.submit(one, 33, 'right.bin' if images else None)
                stamps = [a.result(timeout=8), b.result(timeout=8)]
                require(max(s[2] for s in stamps) < min(s[-3] for s in stamps), 'no overlapped token delivery')
        ready = threading.Event()
        def stop_one():
            cancel = threading.Event()
            seen = 0
            for token in engine.generate([17] * 71, 128, {'temperature': 0}, cancel):
                if token is not None:
                    require(token == 17, 'cancel crossed slots')
                    seen += 1
                    if seen == 1:
                        ready.set()
                    if seen == 7:
                        cancel.set()
            return seen
        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(stop_one)
            require(ready.wait(3), 'no token before cancellation')
            keep = pool.submit(one, 27)
            require(a.result(timeout=6) == 7 and len(keep.result(timeout=6)) == 34, 'cancelled peer or extra tokens')
        one(37)
        require(not any(engine.slot_busy) and not getattr(engine, 'stale_frames', 0), 'stale slot')
        with patch.object(sp.Popen, 'terminate', forbidden), patch.object(sp.Popen, 'kill', forbidden):
            for method in (engine.unload, engine.restart):
                try:
                    method()
                except RuntimeError as exc:
                    require('GSQ trial' in str(exc), 'unexpected lifecycle error')
                else:
                    raise RuntimeError('engine accepted a lifecycle change')
            engine.end_for_restart()
            require(engine.proc.poll() is None and not engine.alive(), 'lost ownership on failure')
            engine._silent('mock stall')
    finally:
        proc = engine.proc
        with patch.object(sp.Popen, 'terminate', forbidden), patch.object(sp.Popen, 'kill', forbidden):
            engine.close()
        require(proc.returncode == 0 and engine.proc is None, 'mock failed to close')
    print('MOCK_SERVER_OK: patched HY4 launcher arguments, actual StrataEngine, one CPU fixture, solo and dual text/image routing')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('patched_source', type=Path)
    p.add_argument('gcsa_header', type=Path)
    args = p.parse_args()
    require(os.getuid() == os.geteuid() == os.getgid() == os.getegid() == 1000 and
            os.getenv('CUDA_VISIBLE_DEVICES') == '' and os.getenv('NVIDIA_VISIBLE_DEVICES') == 'void',
            'use GPU-hidden UID/GID 1000')
    tree = args.patched_source.resolve()
    native = tree / 'engine/src/hy4flash_gguf'
    placement(native, args.gcsa_header)
    with tempfile.TemporaryDirectory() as d:
        exe = compile_mock(native, Path(d))
        protocol(exe)
        server_roundtrip(tree, exe)


if __name__ == '__main__':
    main()
