"""UID1000 half of the supervised pair. No standalone or desktop service.

Run by the reviewed foreground coordinator with two private socketpairs. The
first releases the native child. The second controls the loopback listener and
its lifetime. Neither socket carries prompts, weights or credentials.
"""
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time

KIT = Path(__file__).resolve().parent
sys.path.insert(0, str(KIT))
import handoff as h
from candidate import recipe, require
from frontend import assemble as build_service

HOME = h.fixed.REVIEW
PAYLOAD = HOME / 'runtime'
DEPENDENCIES = HOME / 'deps310'
PYTHON = Path('/usr/bin/python3.10')


def assemble(engine, *args, **kwargs):
    svc = build_service(engine, *args, **kwargs)
    # The pinned GGUF has just tokenizer.ggml.eos_token_id; no eot/eom.
    # Service stops reading when it sees EOS. Tell the parallel drain about
    # the same ID so it consumes BDONE and preserves THIS request's stats.
    require(svc.tok.special_ids.get('eos') == 120025 and 120025 in svc.stop_ids,
            'HY4 stop metadata differs')
    engine._model_eos_ids = {120025}
    require(engine.batch_eos_ids == {120025}, 'parallel EOS mismatch')
    return svc


def run(payload, deps, start, control, chunk, expiry, *, make_server, normal=False):
    """Commissioning is always loopback. Only the separate normal entry has a LAN control channel."""
    from tempfile import TemporaryDirectory
    from bundle import python_deps
    from dependencies import DEP_PIN, inventory
    from candidate import manifest
    require(not (normal and h.fixed.TRIAL_ONLY), 'review build cannot bind LAN')
    terminal = payload / 'terminal'
    sys.path[:0] = [str(terminal), str(terminal / 'tools'), str(deps)]
    require(inventory(manifest(deps)) == DEP_PIN, 'private dependencies differ')
    from serve import server
    require(python_deps() == {'python': '3.10.12', 'regex_module': '2026.9.10', 'Pillow': '12.3.0',
                              'Jinja2': '3.1.6', 'MarkupSafe': '3.0.3'}, 'incompatible Python runtime')
    plan = recipe(chunk)
    require(all(os.environ.get(k) == v for k, v in plan['environment_overrides'].items()), 'wrong trial switches')
    with start, control, TemporaryDirectory(prefix='gsq-pictures-') as tmp:
        require(control.family == socket.AF_UNIX and control.type == socket.SOCK_SEQPACKET and
                (expiry is None if normal else 0 < expiry - time.monotonic() <= h.TRIAL_SECONDS),
                'bad lifecycle channel or deadline')
        endpoint = h.llama.LAN if normal else h.ENDPOINT
        engine = server.StrataEngine(str(payload / 'strata-hy4'), plan['native_args'][1:], cwd=str(payload),
                                     env=dict(os.environ), gsq_confirm=lambda p: h.confirm_child(start, p))
        try:
            svc = assemble(engine, terminal, payload / 'tokenizer', Path(tmp), chunk=chunk)
            control.settimeout(12)
            control.sendall(b'primed')
            require(control.recv(32) == (b'normal-lan' if normal else b'loopback') and
                    (normal or time.monotonic() < expiry) and engine.alive(), 'no listener permission')
            handler = server.make_handler(svc)
            if normal:
                from lan_http import trusted_handler
                svc.host_names = {endpoint[0]}
                handler = trusted_handler(handler)
            with make_server(endpoint, handler) as httpd:
                require(httpd.server_address == endpoint, 'wrong supervised endpoint')
                httpd.svc = svc
                thread = threading.Thread(target=httpd.serve_forever, kwargs={'poll_interval': .1}, daemon=True)
                thread.start()
                try:
                    control.sendall(b'listening')
                    # If the supervisor disappears or fails its checks, never continue
                    # accepting work on the basis of an old authorization.
                    while True:
                        remaining = 12 if normal else expiry - time.monotonic()
                        require(remaining > 0, 'trial deadline reached')
                        control.settimeout(min(12, remaining))
                        msg = control.recv(32)
                        if msg == b'drain':
                            break
                        require(msg == b'live' and thread.is_alive() and engine.alive() and
                                (normal or time.monotonic() < expiry), 'lost supervisor, listener or engine')
                        control.sendall(b'live')
                finally:
                    httpd.shutdown()
                    thread.join(timeout=2)
        finally:
            child = engine.proc
            engine.close()
        require(child is not None and child.poll() == 0 and engine.proc is None, 'unclean native exit')
        control.sendall(b'drained')


def main():
    from http.server import ThreadingHTTPServer
    # The exact serve.server argument also makes the pair visible to the existing
    # picker and launcher checks without changing any live profile-bound files.
    require(len(sys.argv) == 6 and sys.argv[1] == 'serve.server' and
            os.getuid() == os.geteuid() == os.getgid() == os.getegid() == 1000 and os.getppid() > 1 and
            Path(sys.executable) == PYTHON and sys.flags.isolated and sys.flags.no_site and
            sys.dont_write_bytecode and os.getcwd() == str(PAYLOAD) and
            re.fullmatch('[a-f0-9]{48}', os.environ.get(h.TOKEN_KEY, '')), 'not a direct trial start')
    start, control, chunk, expiry = map(int, sys.argv[2:])
    require(start != control and min(start, control) >= 3, 'invalid trial descriptors')
    run(PAYLOAD, DEPENDENCIES, socket.socket(fileno=start), socket.socket(fileno=control), chunk, expiry,
        make_server=ThreadingHTTPServer)


if __name__ == '__main__':
    main()
