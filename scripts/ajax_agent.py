"""Entry inside the Odysseus namespace. No host filesystem or network fallback."""
import asyncio
from functools import partial
import ipaddress
import os
from pathlib import Path
import re
import socket
import sys


async def pipe(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()


async def bridge(reader, writer, target):
    try:
        incoming, outgoing = await (asyncio.open_unix_connection('/broker/' + target) if isinstance(target, str)
                                    else asyncio.open_connection('127.0.0.1', target))
        tasks = [asyncio.create_task(pipe(reader, outgoing)), asyncio.create_task(pipe(incoming, writer))]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            outgoing.close()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    except OSError:
        pass
    finally:
        writer.close()


def panel_addresses(host):
    """Use the private gateway for name resolution, never a host resolver in the sandbox."""
    if not re.fullmatch(r'[a-zA-Z0-9.-]{1,253}', host):
        raise ValueError('Invalid browser destination')
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(8)
        client.connect('/broker/web')
        client.sendall(b'RESOLVE ' + host.encode('ascii') + b':443 HTTP/1.1\r\n\r\n')
        with client.makefile('rb') as source:
            raw = source.read(17)
    if not re.fullmatch(rb'[0-9.]{7,15}\n', raw):
        raise ValueError('No public IPv4 destination')
    address = ipaddress.IPv4Address(raw[:-1].decode('ascii'))
    if not address.is_global or address.is_reserved or address.is_multicast:
        raise ValueError('Non-public browser destination')
    return [str(address)]


class PanelTunnel:
    """Final dial for one checked browser request. The gateway rechecks the literal, with no DNS."""
    def __init__(self, transport, address):
        self.transport = transport
        self.address = address

    async def connect_tcp(self, host, port, *, timeout, local_address, socket_options):
        if host != self.address or port != 443 or local_address is not None or socket_options:
            raise ConnectionError('Browser destination changed')
        stream = await self.transport.connect_tcp('127.0.0.1', 8899, timeout=3)
        try:
            await stream.write(b'CONNECT ' + host.encode('ascii') + b':443 HTTP/1.1\r\n\r\n', timeout=3)
            expected = b'HTTP/1.1 200 Connection Established\r\n\r\n'
            while expected:
                part = await stream.read(len(expected), timeout=timeout)
                if not part or not expected.startswith(part):
                    raise ConnectionError('Browser tunnel refused')
                expected = expected[len(part):]
            return stream
        except BaseException:
            await stream.aclose()
            raise


class TunnelRequest:
    """Restrict the upstream proxy's first line before it parses or dials any destination."""
    def __init__(self, reader):
        self.reader = reader

    async def readuntil(self, delimiter):
        head = await self.reader.readuntil(delimiter)
        if not re.fullmatch(rb'CONNECT [a-zA-Z0-9.-]{1,253}:443 HTTP/1\.[01]', head.split(b'\r\n', 1)[0]):
            return b'\r\n\r\n'  # The pinned proxy rejects malformed requests with HTTP 400.
        return head

    async def read(self, size):
        return await self.reader.read(size)


def configure_panel():
    """Adapt only the pinned panel's transport, not global DNS, HTTP clients or address policy."""
    from src import live_browser as panel, live_browser_proxy as proxy, url_safety as safety
    if (panel.LiveBrowserProxy is not proxy.LiveBrowserProxy or panel.check_outbound_url is not safety.check_outbound_url
            or panel.live_browser._proxy is not None):
        raise RuntimeError('Unexpected Odysseus browser binding')

    class PanelProxy(proxy.LiveBrowserProxy):
        async def _serve(self, reader, writer):
            # A port check alone would also tunnel plain GET http://host:443/.
            # No private search exception: this deployment has no search server.
            await super()._serve(TunnelRequest(reader), writer)

        async def _connect(self, host, port):
            if port != 443:
                raise safety.OutboundAddressBlocked('Browser requires HTTPS')
            try:
                addresses = await asyncio.to_thread(panel_addresses, host)
            except (OSError, ValueError) as exc:
                raise safety.OutboundAddressBlocked('No public browser destination') from exc
            ok, reason = safety.check_outbound_host(host, block_private=True, resolver=lambda _: addresses)
            if not ok:
                raise safety.OutboundAddressBlocked(reason)
            # Keep upstream connect_tcp and its IP classification on every redirect and
            # resource. Only its per-request final transport can reach our fixed bridge.
            address, = addresses
            backend = safety.SafeAsyncOutboundBackend(block_private=True)
            backend._real = PanelTunnel(backend._real, address)
            return await asyncio.wait_for(backend.connect_tcp(address, port, timeout=12), 15)

    panel.check_outbound_url = partial(safety.check_outbound_url, resolver=panel_addresses)
    panel.LiveBrowserProxy = PanelProxy


async def serve():
    import uvicorn
    from contextlib import AsyncExitStack
    async with AsyncExitStack() as stack:
        for name, port in (('model', 8080), ('router', 8765), ('web', 8899)):
            await stack.enter_async_context(await asyncio.start_server(partial(bridge, target=name), '127.0.0.1', port))
        await stack.enter_async_context(await asyncio.start_unix_server(partial(bridge, target=7011), '/channel/ui'))
        server = uvicorn.Server(uvicorn.Config('app:app', host='127.0.0.1', port=7011, access_log=False,
                                               proxy_headers=False, log_level='warning'))
        server.config.load()
        configure_panel()
        await server.serve()


def main():
    os.umask(0o077)
    if (os.getuid() != 1000 or os.geteuid() != 1000 or os.getgroups() not in ([], [1000]) or
            any(Path(p).exists() for p in ('/home/user', '/hive', '/hive-config', '/run/docker.sock', '/dev/nvidia0')) or
            {line.split(':')[0].strip() for line in Path('/proc/net/dev').read_text().splitlines()[2:]} != {'lo'}):
        raise RuntimeError('Odysseus isolation check failed')
    os.environ.clear()
    rt = Path.cwd().parent
    proxy = 'http://127.0.0.1:8899'
    os.environ.update(HOME='/work', USER='agent', LANG='C.UTF-8', PATH=f'{rt}/app/bin:/bin',
                      ODYSSEUS_DATA_DIR='/work/data', ODYSSEUS_WORKSPACE_DEFAULT='/work/data/workspace',
                      AUTH_ENABLED='true', LOCALHOST_BYPASS='false', APP_BIND='127.0.0.1', APP_PORT='7011',
                      LLM_HOST='127.0.0.1', LLM_HOSTS='127.0.0.1', ODYSSEUS_ENABLE_HOST_DOCKER='false',
                      ODYSSEUS_SPEC_ROUTER_URL='http://127.0.0.1:8765', ODYSSEUS_SPEC_ROUTER_MODEL='ajax-router',
                      ODYSSEUS_SPEC_THINK_ROUTER='1', ODYSSEUS_SPEC_THINK_MODEL='ajax-think-router',
                      ODYSSEUS_SPEC_ROUTER_TIMEOUT='35', ODYSSEUS_SPEC_GRANULARITY='round',
                      AGENT_BROWSER_BIN=str(rt / 'agent-browser'), ODYSSEUS_BROWSER_AUTO_INSTALL='0',
                      AGENT_BROWSER_EXECUTABLE_PATH=str(rt / 'browsers/chrome-159.0.8154.112/chrome'),
                      AGENT_BROWSER_PROXY=proxy, AGENT_BROWSER_PROXY_BYPASS='<-loopback>',
                      SEARXNG_INSTANCE='http://127.0.0.1:18888', FASTEMBED_THREADS='2',
                      HTTPS_PROXY=proxy, https_proxy=proxy,
                      NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost',
                      CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void', HF_HUB_OFFLINE='1',
                      URLLIB3_NO_OVERRIDE='1', DO_NOT_TRACK='1', OMP_NUM_THREADS='2')
    sys.path.insert(0, str(Path.cwd()))
    if sys.argv[1:] == ['setup']:
        # Use the publisher's first-run credential flow, never a preset password.
        from setup import create_default_admin
        Path('/work/data').mkdir(mode=0o700, exist_ok=True)
        password = sys.stdin.readline(65).strip()
        if not 32 <= len(password) <= 64:
            raise RuntimeError('Missing bootstrap input')
        os.environ['ODYSSEUS_ADMIN_PASSWORD'] = password
        if Path('/work/data/auth.json').exists() or create_default_admin() != 'created':
            raise RuntimeError('Cannot create new administrator')
        return
    if sys.argv[1:] or not Path('/work/data/auth.json').is_file():
        raise RuntimeError('Missing authenticated workspace')
    asyncio.run(serve())


if __name__ == '__main__':
    main()
