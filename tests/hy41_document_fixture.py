"""CPU-only document pairs over private sockets; exercises the pinned Strata handler.

Run once per mode, in separate interpreters. Scripted native mock, never inference.
By default test whitespace loss. The BPE case feeds the parser two different
sequences of ids for identical text, keeping the rest of the history constant.
"""
import argparse
import os
from pathlib import Path
import secrets
import tempfile
from unittest.mock import patch

import hy41_document as doc
import hy41_chat as chat
import hy41_strata_dual as dual
import hy41_strata_followup as turn
import hy41_strata_http as http


def run(tree, package, header, mode, *, bpe=None, checkpoint=False):
    http.kit.offline()
    chat.require(bpe is None or (mode == 'high_exact' and bpe in ('canonical', 'split')))
    original = http.scripts

    def scripts(tk, path):
        original(tk, path)
        tokens = tk.encode('X\n', parse_special=True)
        if bpe:
            one = tk.encode('Hello', parse_special=True)
            two = tk.encode('H', parse_special=True) + tk.encode('ello', parse_special=True)
            chat.require(len(one) == 1 and len(two) == 2 and tk.decode(one) == tk.decode(two) == 'Hello')
            tokens = one if bpe == 'canonical' else two
        with path.open('a') as file:
            for marker, reply in [(' the dispatch code?', '50000000'), (' the batch identifier', '10000000')]:
                key = tk.encode(marker, parse_special=True)
                prefix = [] if mode == 'off' else tokens + [120030]
                response = prefix + tk.encode(reply, parse_special=True) + [120025]
                print(0, len(key), len(response), *key, *response, file=file)

    def probe(resources):
        def call(body, *, exact_history):
            resources(True)
            trace = stage / 'turn-counts'
            start = trace.stat().st_size
            if bpe and len(body['messages']) > 1:
                chat.require(body['messages'][1]['reasoning_content'] == 'Hello')
            reply = chat._turn(body, lambda _: None, timeout=10, exact_history=exact_history)
            resources(True)
            # Check the effective offset and every synthetic read independently
            # of what the HTTP API reported, including a complete cold control.
            row = reply[1]
            slot, total = row['slot'], row['total']
            expected = [(slot, pos, min(32, total - pos), int(pos + 32 >= total))
                        for pos in range(row['cached'], total, 32)]
            expected.extend((slot, total + j, 1, 1) for j in range(row['output'] - 1))
            with trace.open('rb') as log:
                log.seek(start)
                chat.require([tuple(map(int, line.split())) for line in log] == expected)
            return reply

        # The harness overrides HTTPConnection.connect with a local socket pair
        # and forbids socket.connect. Neither the LAN nor loopback is contacted.
        with patch.object(chat, 'HOST', '127.0.0.1'), patch.object(chat, 'PORT', 18080), \
                patch.object(secrets, 'randbelow', return_value=0):
            pair = doc._triplet(mode, call) if checkpoint else doc.dialogue(mode, call)
        setup, warm = pair['setup'], pair['warm']
        exact = setup['total'] + setup['output'] - 1
        rewind = ((setup['total'] - 1) // 32) * 32 if checkpoint else 0
        mismatch = mode == 'high' or bpe == 'split'
        chat.require(warm['cached'] == (rewind if mismatch else exact))
        if warm['cached']:
            chat.require(warm['slot'] == setup['slot'])
        print('MOCK_DOCUMENT_OK', mode, 'cached', warm['cached'], 'read', warm['read'],
              'calls', (warm['read'] + 31) // 32, 'committed', exact, 'bpe', bpe, 'checkpoint', checkpoint)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        # Only the fixture overlay resets scripted EOS on the next request.
        # Checkpoints are an explicitly requested offline overlay, never live.
        turn.overlay(tree, package, stage, checkpoint)
        with patch.object(http, 'scripts', scripts), patch.object(dual, 'HERE', stage), \
                patch.dict(os.environ, TURN_TRACE='1'):
            http.run(tree, header, stage, stage, compiler=lambda _, d: dual.compile_fixture(stage, d), vision_probe=probe)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('tree', 'package', 'header'):
        parser.add_argument(name, type=Path)
    parser.add_argument('mode', choices=('off', 'high', 'high_exact'))
    parser.add_argument('--bpe', choices=('canonical', 'split'), help='High exact-history cases only')
    parser.add_argument('--checkpoint', action='store_true', help='test the experimental prompt checkpoint')
    run(**vars(parser.parse_args()))
