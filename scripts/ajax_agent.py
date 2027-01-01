"""Entry inside the Odysseus namespace. No host filesystem or network fallback."""
import asyncio
import os
from pathlib import Path
import sys


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    finally:
        writer.close()


async def bridge(reader, writer, target):
    try:
        incoming, outgoing = await (asyncio.open_unix_connection('/broker/' + target) if isinstance(target, str)
                                    else asyncio.open_connection('127.0.0.1', target))
        await asyncio.gather(pipe(reader, outgoing), pipe(incoming, writer))
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()


async def serve():
    import uvicorn
    from functools import partial
    from contextlib import AsyncExitStack
    async with AsyncExitStack() as stack:
        for name, port in (('model', 8080), ('router', 8765), ('web', 8899)):
            await stack.enter_async_context(await asyncio.start_server(partial(bridge, target=name), '127.0.0.1', port))
        await stack.enter_async_context(await asyncio.start_unix_server(partial(bridge, target=7011), '/channel/ui'))
        server = uvicorn.Server(uvicorn.Config('app:app', host='127.0.0.1', port=7011, access_log=False,
                                               proxy_headers=False, log_level='warning'))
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
                      DO_NOT_TRACK='1', OMP_NUM_THREADS='2')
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
