"""UID1000 Ajax bridge. No host network in the agent. No LAN access to the router."""
import asyncio
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import sys
import time

LAN = '192.168.1.69'
NETWORK = ipaddress.ip_network('192.168.1.0/24')
HOP = {'connection', 'keep-alive', 'transfer-encoding', 'upgrade', 'proxy-authenticate', 'proxy-authorization',
       'te', 'trailer', 'host', 'forwarded', 'x-real-ip', 'content-length', 'expect',
       'x-odysseus-internal-token', 'x-odysseus-owner', 'cf-connecting-ip', 'cf-ray', 'cf-visitor'}
MODELS = {'/v1/models', '/health', '/props', '/metrics'}
INFERENCE = {'/v1/chat/completions', '/v1/completions', '/tokenize', '/detokenize', '/apply-template'}
ROUTERS = ('ajax-router', 'ajax-think-router')


def permitted(peer, port, hosts, origins):
    expected = f'{LAN}:{port}'
    try:
        return (ipaddress.ip_address(peer) in NETWORK and hosts == [expected] and
                origins in ([], ['http://' + expected]))
    except ValueError:
        return False


def external(address):
    ip = ipaddress.IPv4Address(address)
    return ip.is_global and not ip.is_multicast and not ip.is_reserved


async def public_ipv4(host):
    """Choose one public A record. Never return a private answer or dial by name."""
    host = host.lower().removesuffix('.')
    try:
        literal = ipaddress.IPv4Address(host)
    except ValueError:
        pass
    else:
        return str(literal) if external(str(literal)) else None
    labels = host.split('.')
    if (len(labels) < 2 or not labels[-1][0:1].isalpha() or labels[-1] in ('local', 'localhost', 'localdomain', 'lan') or
            host.endswith('.home.arpa') or not all(re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', s) for s in labels)):
        return None
    answers = await asyncio.wait_for(asyncio.get_running_loop().getaddrinfo(
        host + '.', 443, family=socket.AF_UNSPEC, type=socket.SOCK_STREAM), 6)
    selected = None
    for family, kind, protocol, _, address in answers:
        size = {socket.AF_INET: 2, socket.AF_INET6: 4}.get(family)
        if (kind != socket.SOCK_STREAM or protocol != socket.IPPROTO_TCP or not isinstance(address, tuple) or
                len(address) != size or not isinstance(address[0], str) or address[1] != 443):
            return None
        if family == socket.AF_INET and external(address[0]):
            selected = selected or str(ipaddress.IPv4Address(address[0]))
        elif family == socket.AF_INET6:
            # Never use AAAA. A private, scoped or transition answer also disqualifies its A records.
            ip = ipaddress.IPv6Address(address[0])
            # ipaddress can classify deprecated site-local fec0::/10 as global.
            if (not ip.is_global or ip.is_site_local or ip.is_multicast or ip.is_reserved or ip.ipv4_mapped or
                    ip.sixtofour or ip.teredo or ip.scope_id or address[2:] != (0, 0)):
                return None
        else:
            return None
    return selected


async def pump(reader, writer):
    while block := await asyncio.wait_for(reader.read(65536), 90):
        writer.write(block)
        await asyncio.wait_for(writer.drain(), 90)


async def connect(reader, client):
    """Private, sandbox-only HTTPS egress. Resolve once, connect only to a vetted numeric address."""
    try:
        request = await asyncio.wait_for(reader.readuntil(b'\r\n\r\n'), 6)
        match = re.fullmatch(rb'(CONNECT|RESOLVE) ([a-zA-Z0-9.-]{1,253}):443 HTTP/1\.[01]', request.split(b'\r\n')[0])
        if not match:
            return
        address = await public_ipv4(match[2].decode('ascii'))
        if not address:
            return
        if match[1] == b'RESOLVE':
            # Only the private web broker speaks this protocol, never the LAN API.
            client.write(address.encode('ascii') + b'\n')
            await asyncio.wait_for(client.drain(), 3)
            return
        incoming, outgoing = await asyncio.wait_for(asyncio.open_connection(address, 443), 8)
        # The tunnel counts as work until both halves are closed. Don't leave the
        # other pump running after cancellation, a stalled write or an early EOF.
        tasks = []
        try:
            client.write(b'HTTP/1.1 200 Connection Established\r\n\r\n')
            await asyncio.wait_for(client.drain(), 6)
            tasks.append(asyncio.create_task(pump(reader, outgoing)))
            tasks.append(asyncio.create_task(pump(incoming, client)))
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            outgoing.close()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
    except (ValueError, OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
        pass
    finally:
        client.close()


def local_media(value):
    # llama.cpp must never act as a network or local path reader for an agent or LAN client.
    if isinstance(value, dict):
        for key, obj in value.items():
            if key in ('image_data', 'audio_url', 'video_url', 'file', 'file_url'):
                return False
            if key == 'image_url':
                url = obj.get('url') if isinstance(obj, dict) else obj
                if not isinstance(url, str) or not url.startswith('data:image/'):
                    return False
            if not local_media(obj):
                return False
    elif isinstance(value, list):
        return all(local_media(v) for v in value)
    return True


def headers(source):
    return [(k, v) for k, v in source.items() if k.lower() not in HOP and not k.lower().startswith('x-forwarded-')]


async def run(root):
    import aiohttp as http
    from aiohttp import web
    from contextlib import AsyncExitStack
    import signal
    os.umask(0o077)
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    stats = {key: 0 for key in (*ROUTERS, 'agent_requests', 'active', 'last_work_ns')}

    async def web_session(reader, client):
        stats['active'] += 1
        try:
            await connect(reader, client)
        finally:
            stats['last_work_ns'] = time.monotonic_ns()
            stats['active'] -= 1

    async with AsyncExitStack() as stack:
        def session(connector):
            return http.ClientSession(connector=connector, cookie_jar=http.DummyCookieJar(), auto_decompress=False,
                                      timeout=http.ClientTimeout(total=1800, sock_connect=5), trust_env=False)
        direct = await stack.enter_async_context(session(http.TCPConnector(force_close=True)))
        agent = await stack.enter_async_context(session(http.UnixConnector(path=str(root / 'agent/ui'), force_close=True)))

        async def forward(req, role, public_port):
            if public_port and not permitted(req.remote, public_port, req.headers.getall('Host', []), req.headers.getall('Origin', [])):
                raise web.HTTPForbidden()
            if (req.rel_url.is_absolute() or not req.raw_path.startswith('/') or req.raw_path.startswith('//') or
                    req.headers.getall('Content-Encoding', []) not in ([], ['identity'])):
                raise web.HTTPBadRequest()
            if role == 'model':
                if not ((req.method == 'GET' and req.raw_path in MODELS) or
                        (req.method == 'POST' and req.raw_path in INFERENCE)):
                    raise web.HTTPNotFound()
                if not public_port and req.method == 'POST':
                    stats['agent_requests'] += 1
                client, origin = direct, 'http://127.0.0.1:18080'
            elif role == 'router':
                if req.method != 'POST' or req.raw_path != '/v1/systemone':
                    raise web.HTTPNotFound()
                if req.content_type != 'application/json':
                    raise web.HTTPUnsupportedMediaType()
                try:
                    decision = await req.json()
                except (ValueError, RecursionError):
                    raise web.HTTPBadRequest() from None
                name = decision.get('model') if isinstance(decision, dict) else None
                if name not in ROUTERS:
                    raise web.HTTPBadRequest()
                client, origin = direct, 'http://127.0.0.1:8765'
            else:
                if req.path in ('/api/auth/setup', '/api/auth/signup'):
                    raise web.HTTPForbidden()
                client, origin = agent, 'http://localhost'
            extra = headers(req.headers)
            if role == 'agent':
                # Treat every proxied browser as remote, never as a direct internal caller.
                extra.extend([('Host', f'{LAN}:7011'), ('X-Forwarded-For', req.remote)])
            elif req.method == 'POST' and req.content_type != 'application/json':
                raise web.HTTPUnsupportedMediaType()
            # req.json() caches the router body but consumes the underlying stream.
            data = await req.read() if role == 'router' or req.can_read_body else None
            if role == 'model' and req.method == 'POST':
                try:
                    payload = json.loads(data)
                    if (not isinstance(payload, dict) or {'lora', 'lora_adapters', 'image_data'} & payload.keys() or
                            not local_media(payload.get('messages', []))):
                        raise web.HTTPBadRequest()
                    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
                except (TypeError, ValueError, RecursionError):
                    raise web.HTTPBadRequest() from None
            async with client.request(req.method, origin + req.raw_path, headers=extra, data=data,
                                      allow_redirects=False) as response:
                if role == 'router' and response.status == 200:
                    body = await response.read()
                    answer = json.loads(body)
                    if answer.get('model') != name or not answer.get('answers'):
                        raise web.HTTPBadGateway()
                    stats[name] += 1
                    return web.Response(body=body, content_type='application/json')
                out = web.StreamResponse(status=response.status, headers=headers(response.headers))
                await out.prepare(req)
                async for chunk in response.content.iter_any():
                    await out.write(chunk)
                return out

        async def listen(role, port=None):
            async def handler(req):
                if role == 'status':
                    return web.json_response(stats)
                stats['active'] += 1
                try:
                    return await forward(req, role, port)
                except (OSError, http.ClientError, asyncio.TimeoutError):
                    raise web.HTTPBadGateway() from None
                finally:
                    if (req.method != 'GET' or (role == 'agent' and req.raw_path not in
                                               ('/api/auth/status', '/api/health'))):
                        stats['last_work_ns'] = time.monotonic_ns()
                    stats['active'] -= 1
            app = web.Application(client_max_size=32 << 20)
            app.router.add_route('*', '/{rest:.*}', handler)
            runner = web.AppRunner(app, access_log=None, keepalive_timeout=3, shutdown_timeout=2, handler_cancellation=True)
            await runner.setup()
            stack.push_async_callback(runner.cleanup)
            site = web.TCPSite(runner, LAN, port) if port else web.UnixSite(runner, str(root / 'broker' / role))
            await site.start()

        await stack.enter_async_context(await asyncio.start_unix_server(web_session, str(root / 'broker/web'), limit=8192))
        for role in ('model', 'router', 'status'):
            await listen(role)
        async with agent.get('http://localhost/api/auth/status', headers={'Host': LAN + ':7011'}) as response:
            auth = await response.json()
            if not (response.status == 200 and auth.get('configured') is True and auth.get('authenticated') is False
                    and auth.get('signup_enabled') is False):
                raise RuntimeError('Odysseus authentication is not ready')
        await listen('model', 8080)
        await listen('agent', 7011)
        await stop.wait()


if __name__ == '__main__':
    if os.getuid() != 1000 or os.geteuid() != 1000:
        sys.exit(1)
    asyncio.run(run(Path(sys.argv[1])))
