"""Offline CPU comparison of the tuned scheduler and optional GSQ turn checkpoints.

Run each arm in a separate interpreter. No TCP, inference, deployment, or CUDA.
The compiled child is the synthetic CPU fixture, never the packaged executable.
"""
import argparse
from functools import partial
from pathlib import Path
import os
import shutil
import subprocess as sp
import tempfile
from unittest.mock import patch

import hy41_strata_dual as dual
import hy41_strata_http as http
import hy41_strata_monitor as monitor
from hy41_strata_dual import require
from hy41_strata_vision import protocol_checks
import host_review as review

HERE = Path(__file__).resolve().parent
TURN = dual.KIT.parent / 'hy41-followup'
PINS = {
    'main.cpp': '15a051107e061ccf9637ff34a320793c12ccbaab463bf898c9d458fd37f7013b',
    'serve.cpp': '47166b53d304fdb5d7fb92d67dd1c883b3a2c21475c0720773257912cdcfa2b0',
    'gsq_dual.inc': '93c85247ec8b8318485f6769ebbf1f3280297370aba3a16e341f1318b8587058',
    'server.py': '72f97288b2775c38fd8f9ab2d9a465af92a7a6760b852ce6c3073820c970ef82',
    'hy41_strata_mock.cpp': 'cd641337232f29512cc316faa6e70b70388500ea7e23cf5aaa10a11381ba8dd0',
}


def overlay(tree, package, dest, enabled):
    review.inventory(review.PIN, package, offline_copy=True)
    native = tree / 'engine/src/hy4flash_gguf'
    for name, digest in PINS.items():
        original = (package / 'terminal/serve' if name == 'server.py' else
                    HERE if name.endswith('_mock.cpp') else native) / name
        require(http.kit.sha(original) == digest, 'unexpected tuned source: ' + name)
        shutil.copyfile(original, dest / name)
    shutil.copyfile(HERE / 'hy41_strata_turn_mock.inc', dest / 'hy41_strata_turn_mock.inc')
    changes = [HERE / 'hy41_strata_turn_mock.patch']
    if enabled:
        changes.append(TURN / 'turn.patch')
        shutil.copyfile(TURN / 'gsq_turn.inc', dest / 'gsq_turn.inc')
    for change in changes:
        for flags in (['--check'], [], ['--reverse', '--check']):
            sp.run(['git', 'apply', '--no-index', '--whitespace=error', *flags, change], cwd=dest, check=True, timeout=10)
    target = dest / 'terminal/serve/server.py'
    shutil.copytree(package / 'terminal', dest / 'terminal', copy_function=shutil.copyfile)
    target.write_bytes((dest / 'server.py').read_bytes())
    print('TURN_SOURCES', 'checkpoint' if enabled else 'control',
          {n: http.kit.sha(dest / n) for n in (*PINS, 'gsq_turn.inc') if (dest / n).is_file()})


def protocol(exe, *, preflight=False):
    protocol_checks(exe)
    for key in ('TURN_NO_BANK', 'TURN_BAD_RING', 'TURN_BAD_INDEX', 'MOCK_GSQ_CHUNK'):
        failed = sp.run([exe], input=b'', env={**os.environ, key: '64'}, capture_output=True, timeout=5)
        require(failed.returncode == 2 and b'READY' not in failed.stdout, 'unsafe startup: ' + key)

    def cmd(b, n, tag, cap=3, suffix='', options=''):
        return f'BGEN {b} {cap} {options} ' + ','.join([str(tag)] * n) + suffix

    def complete(send, read, line, reuse=0):
        b, limit = line.split()[1:3]
        send(line)
        if reuse:
            require(read() == ['RESUME', str(reuse)], 'wrong checkpoint position')
        adm = read()
        require(adm[0] == 'DONE' and int(adm[8]) == reuse and read() == ['BADM', b, '1'], 'bad cold or warm read')
        for _ in range(int(limit)):
            require(read()[:2] == ['BT', b], 'lost token')
        require(read()[:4] == ['BDONE', b, limit, 'length'], 'lost completion')

    with patch.dict(os.environ, TURN_FAST_FIXTURE='1'), dual.pipe(exe) as (send, read):
        turn = partial(complete, send, read)

        # Every final-tile length, all four indexer carries, both slots. Enough
        # decoded tokens to overwrite the predecessor rows, including a full wrap.
        for final in range(1, 33):
            n = 4096 + final
            for b in (0, 1):
                turn(cmd(b, n, 22 + 2 * final + b, cap=551 if final in (1, 32) else 64 + final % 4))
            for b in (1, 0):
                turn(cmd(b, n, 22 + 2 * final + b, suffix=',17,13'), 4096)
        for n, reuse in ((2048, 0), (2049, 2048), (8192, 8160), (8193, 8192), (65534, 65504), (65535, 0), (65537, 0)):
            turn(cmd(1, n, 9))
            turn(cmd(1, n, 9, suffix=',10,11'), reuse)
        # The held decode alone can move the slot beyond the resident range.
        turn(cmd(1, 65530, 19, cap=8))
        turn(cmd(1, 65530, 19, suffix=',10,11'))
        turn(cmd(0, 2701, 17))
        turn(cmd(0, 2703, 17, suffix=',18'), 2703)  # full held state wins
        turn(cmd(0, 2704, 18))
        turn(cmd(0, 2703, 18, suffix=',19,21'))  # last previous prompt token differs
        for key in ('cache_prompt=0', 'ckpt=0'):
            turn(cmd(0, 3031, 41))
            turn(cmd(0, 3031, 41, suffix=',10,11', options=key))
            turn(cmd(0, 3031, 41, suffix=',10,11,12'))
        turn(cmd(1, 2331, 9))
        turn('BGENI 1 2 left.bin ' + '9,' * 2331 + '15')
        turn(cmd(1, 2331, 9, suffix=',15,16'))
        # A slot cannot borrow its neighbour's checkpoint, even after a wrap.
        turn(cmd(1, 2121, 82, cap=550))
        turn(cmd(0, 2121, 82, suffix=',10,11'))
        turn(cmd(1, 2121, 82, suffix=',17,18'), 2112)
    with dual.pipe(exe) as (send, read):
        send(cmd(1, 2080, 39, cap=128))
        require(read()[0] == 'DONE' and read()[0] == 'BADM' and read()[0] == 'BT', 'missing stream')
        send('BSTOP 1')
        while (f := read())[0] == 'BT':
            pass
        require(f[0] == 'BDONE' and f[3] == 'cancel', 'lost text stop')
        complete(send, read, cmd(1, 2080, 39, suffix=',10,11'))
        for b in (0, 1):
            complete(send, read, cmd(b, 3079, 29 + b, cap=48))
        send('\n'.join(cmd(b, 3079, 29 + b, suffix=',10,11', cap=32) for b in (1, 0)))
        got, done, resumed = [0, 0], set(), 0
        while len(done) < 2:
            f = read()
            if f[0] == 'RESUME':
                require(f == ['RESUME', '3072'], 'wrong paired resume')
                resumed += 1
            elif f[0] not in ('DONE', 'BADM'):
                b = int(f[1])
                require(b in (0, 1) and b not in done, 'wrong paired slot')
                if f[0] == 'BT':
                    require(int(f[2]) == 29 + b, 'mixed replies')
                    got[b] += 1
                else:
                    fields = dict(x.split('=', 1) for x in f[5:])
                    require(f[:4] == ['BDONE', str(b), '32', 'length'] and int(fields['gsq_overlap']) > 0,
                            'serialized follow-ups')
                    done.add(b)
        require(resumed == 2 and got == [32, 32], 'missing paired checkpoint or emissions')
        print('TURN_OVERLAP_OK: two independent 3072-token restores, both decoding')
    faults = ('TURN_COPY_ERROR', 'TURN_TRUNCATE_ERROR', 'TURN_REWIND_ERROR')
    if preflight:
        # The combined build exercises both stores and both restores before READY.
        for fault in (*faults, 'TURN_BAD_LOGITS', 'TURN_NAN_LOGITS'):
            p = sp.run([exe], env={**os.environ, 'TURN_FAST_FIXTURE': '1', fault: '1'},
                       input=b'', capture_output=True, timeout=5)
            require(p.returncode == 2 and not p.stdout, 'accepted failed replay primer: ' + fault)
        print('TURN_PRIMER_REJECTION_OK: copy, truncation, rewind, changed and nonfinite logits')
    for fault in faults:
        if preflight:
            fault = 'AFTER_' + fault
        with sp.Popen([exe], stdin=sp.PIPE, stdout=sp.PIPE, text=True,
                      env={**os.environ, 'TURN_FAST_FIXTURE': '1', fault: '1'}) as p:
            p.stdin.write(cmd(0, 2051, 13) + '\n')
            p.stdin.flush()
            if not fault.endswith('TURN_COPY_ERROR'):
                for _ in range(8):  # INFO, READY, DONE, BADM, 3 BT, BDONE
                    f = p.stdout.readline().split()
                require(f[:4] == ['BDONE', '0', '3', 'length'], 'lost first prompt')
                p.stdin.write(cmd(0, 2051, 13, suffix=',45') + '\n')
                p.stdin.flush()
            require(p.wait(timeout=5) == 3 and 'BT ' not in p.stdout.read(), 'unsafe recovery: ' + fault)
    print('TURN_PROTOCOL_OK: both banks, 32 tails, wraps, exact, cold, images, cancel, bounds and faults')


def turns(svc, request, enabled, counts):
    engine = svc.engine
    for high in (True, False):
        def ask(messages):
            obj = {'model': http.kit.MODEL, 'stream': True, 'stream_options': {'include_usage': True},
                   'messages': messages, 'temperature': 0, 'max_tokens': 48, 'seed': 921, 'cache_prompt': True}
            if not high:
                obj['chat_template_kwargs'] = {'enable_thinking': False}
            offset = counts.stat().st_size
            events, _ = request('/v1/chat/completions', obj)
            timing, = [e['timings'] for e in events if e.get('timings')]
            usage, = [e['usage'] for e in events if e.get('usage')]
            choices = [item for e in events for item in e.get('choices', [])]
            text = ''.join(item['delta'].get('content') or '' for item in choices)
            has_thought = any(item['delta'].get('reasoning_content') for item in choices)
            require(has_thought == high and text == ('63' if high else '221') and choices[-1]['finish_reason'] == 'stop',
                    'scripted reply or reasoning differs')
            total = usage['prompt_tokens']
            require(timing['prompt_n'] + timing['cache_n'] == total and not any(engine.slot_busy), 'wrong accounting')
            # Independently reconstruct every call to synthetic forward_prefill,
            # rather than trusting the reported cache hit or usage alone.
            slot, position = timing['gsq']['slot'], timing['cache_n']
            expected = []
            while position < total:
                width = min(total - position, 32)
                expected.append((slot, position, width, int(position + width == total)))
                position += width
            passes = len(expected)
            expected.extend((slot, total + i, 1, 1) for i in range(timing['gsq']['emissions'] - 1))
            with counts.open('rb') as f:
                f.seek(offset)
                actual = [tuple(map(int, line.split())) for line in f]
            require(actual == expected, 'forward trace disagrees with usage')
            return text, total, slot, timing['cache_n'], passes

        prompt = 'Archive report. ' + 'Check the table.\n' * 1412
        prompt += 'What is ' + ('9 times 7' if high else '17 times 13') + '? Give only the integer.'
        first = [{'role': 'user', 'content': prompt}]
        text, prev, slot, reused, _ = ask(first)
        require(prev == (5685 if high else 5688) and not reused, 'initial prompt not cold')
        next_turn = first + [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': 'Repeat just that result.'}]
        kw = {} if high else {'enable_thinking': False}
        ids, _ = svc._encode_prompt_locked(next_turn, None, kw, store=False)
        held = engine.slot_held[slot]
        common = next((i for i, (x, y) in enumerate(zip(held, ids)) if x != y), min(len(held), len(ids)))
        require(common == (5685 if high else 5689) and len(held) == (5688 if high else 5689), 'changed template split')
        _, total, second, reused, passes = ask(next_turn)
        expected = (5664 if enabled else 0) if high else common
        print('TURN_HTTP', 'high' if high else 'off', 'prompt', total, 'shared', common,
              'reused', reused, 'read', total - reused, 'passes', passes, 'same_slot', slot == second)
        require(total == len(ids) == (5702 if high else 5705) and reused == expected and
                (not reused or second == slot), 'incorrect reuse or routing')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tree', type=Path)
    parser.add_argument('package', type=Path)
    parser.add_argument('header', type=Path)
    parser.add_argument('arm', choices=('control', 'checkpoint', 'protocol'))
    parser.add_argument('--suite', action='store_true', help='also run scripted quality and timing clients')
    args = parser.parse_args()
    http.kit.offline()
    enabled = args.arm != 'control'
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tree = args.tree.resolve()
        overlay(tree, args.package.resolve(), root, enabled)
        with patch.object(dual, 'HERE', root):
            if args.arm == 'protocol':
                protocol(dual.compile_fixture(root, root))
                return
            original = monitor.check

            def check(svc, request):
                original(svc, request)
                turns(svc, request, enabled, root / 'turn-counts')

            with patch.object(monitor, 'check', check), patch.dict(os.environ, TURN_TRACE='1'):
                http.run(tree, args.header.resolve(), root, root, compiler=lambda native, dest: dual.compile_fixture(root, dest),
                         vision_probe=None if args.suite else lambda resources: resources(True))
        print('TURN_HANDLER_OK', args.arm, 'synthetic only')


if __name__ == '__main__':
    main()
