"""Normal UID1000 frontend: trusted LAN only, no standalone CLI or public controls."""
import base64
from http.server import ThreadingHTTPServer
import ipaddress
import os
from pathlib import Path
import re
import socket
import struct
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trial_frontend as f
from candidate import require
from lan_monitor import Monitor, app_js

LAN = ('192.168.1.69', 8080)
HOST = '%s:%d' % LAN
NETWORK = ipaddress.IPv4Network('192.168.1.0/24')


def inline_image(source):
    prefix, comma, data = source.partition(',')
    if not comma or prefix.lower() not in ('data:image/png;base64', 'data:image/jpeg;base64', 'data:image/webp;base64'):
        raise ValueError('only inline PNG, JPEG and WebP are enabled')
    return base64.b64decode(data, validate=True)


class LanServer(ThreadingHTTPServer):
    def __init__(self, *args, **kwargs):
        self.monitor = Monitor()
        super().__init__(*args, **kwargs)

    def server_close(self):
        super().server_close()
        self.monitor.close()

    def verify_request(self, request, client_address):
        return ipaddress.IPv4Address(client_address[0]) in NETWORK


def trusted_handler(base):
    from serve import server
    # Isolated process, one service. No path or network image reads, even during token counting.
    server.Vision.load = staticmethod(inline_image)
    server.Vision.download = staticmethod(inline_image)
    admissions = threading.BoundedSemaphore(2)
    script = app_js(server)

    class Handler(base):
        def parse_request(self):
            if not super().parse_request():
                return False
            if self.headers.get_all('Host') != [HOST] or self.headers.get_all('Origin') not in (None, ['http://' + HOST]):
                self._json(403, {'error': {'message': 'untrusted host or origin'}})
                return False
            return True

        def do_GET(self):
            # Narrow normal-only extension. All other routes, including the
            # operator's loopback interface, retain the packaged restrictions.
            if self.path not in ('/metrics', '/metrics?requests=all', '/web/app.js'):
                return super().do_GET()
            if self._foreign_page(body=False):
                return
            if self.path == '/web/app.js':
                self.send_response(200)
                self.send_header('Content-Type', 'text/javascript; charset=utf-8')
                self.send_header('Content-Length', str(len(script)))
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.end_headers()
                self.wfile.write(script)
            elif self._authorized():
                data = self.server.monitor.read(self.server.svc, all_requests=self.path == '/metrics?requests=all')
                self._json(200, data, headers={'Cache-Control': 'private, no-store'})

        def do_POST(self):
            if not admissions.acquire(blocking=False):
                self._json(429, {'error': {'message': 'both slots occupied'}})
                return
            try:
                super().do_POST()
            finally:
                admissions.release()
    return Handler


def main():
    require(len(sys.argv) == 4 and sys.argv[1] == 'serve.server' and f.h.llama.LAN == LAN and
            sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode and Path(sys.executable) == f.PYTHON and
            os.getuid() == os.geteuid() == os.getgid() == os.getegid() == 1000 and Path.cwd() == f.PAYLOAD and
            re.fullmatch('[a-f0-9]{48}', os.environ.get(f.h.TOKEN_KEY, '')), 'invalid normal child')
    start, control = map(int, sys.argv[2:])
    require(start != control and min(start, control) >= 3 and os.getppid() > 1, 'missing release channels')
    with socket.socket(fileno=start) as first, socket.socket(fileno=control) as live:
        for ch in (first, live):
            require(ch.family == socket.AF_UNIX and ch.type == socket.SOCK_SEQPACKET and
                    struct.unpack('3i', ch.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)) == (os.getppid(), 0, 0),
                    'wrong normal parent')
        f.run(f.PAYLOAD, f.DEPENDENCIES, first, live, 32, None, make_server=LanServer, normal=True)


if __name__ == '__main__':
    main()
