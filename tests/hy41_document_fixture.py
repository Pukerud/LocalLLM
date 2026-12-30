"""CPU-only document pairs over private sockets; exercises the pinned Strata handler.

Run once per mode, in separate interpreters. Scripted native mock, never inference.
The line break before the reasoning terminator tests whitespace-sensitive reuse.
"""
import argparse
from pathlib import Path
import secrets
import tempfile
from unittest.mock import patch

import hy41_document as doc
import hy41_chat as chat
import hy41_strata_dual as dual
import hy41_strata_followup as turn
import hy41_strata_http as http


def run(tree, package, header, mode):
    http.kit.offline()
    original = http.scripts

    def scripts(tk, path):
        original(tk, path)
        with path.open('a') as file:
            for marker, reply in [(' the dispatch code?', '50000000'), (' the batch identifier', '10000000')]:
                key = tk.encode(marker, parse_special=True)
                prefix = [] if mode == 'off' else tk.encode('X\n', parse_special=True) + [120030]
                response = prefix + tk.encode(reply, parse_special=True) + [120025]
                print(0, len(key), len(response), *key, *response, file=file)

    def probe(resources):
        def call(body, *, exact_history):
            resources(True)
            reply = chat._turn(body, lambda _: None, timeout=10, exact_history=exact_history)
            resources(True)
            return reply

        # The harness overrides HTTPConnection.connect with a local socket pair
        # and forbids socket.connect. Neither the LAN nor loopback is contacted.
        with patch.object(chat, 'HOST', '127.0.0.1'), patch.object(chat, 'PORT', 18080), \
                patch.object(secrets, 'randbelow', return_value=0):
            pair = doc.dialogue(mode, call)
        warm = pair['warm']
        chat.require(warm['cached'] == 0 if mode == 'high' else warm['cached'] >= 14000)
        print('MOCK_DOCUMENT_OK', mode, 'cached', warm['cached'], 'read', warm['read'])

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        # Only the fixture overlay resets scripted EOS on the next request.
        # Keep the original scheduler and server; NO checkpoint patch.
        turn.overlay(tree, package, stage, False)
        with patch.object(http, 'scripts', scripts), patch.object(dual, 'HERE', stage):
            http.run(tree, header, stage, stage, compiler=lambda _, d: dual.compile_fixture(stage, d), vision_probe=probe)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('tree', 'package', 'header'):
        parser.add_argument(name, type=Path)
    parser.add_argument('mode', choices=('off', 'high', 'high_exact'))
    run(**vars(parser.parse_args()))
