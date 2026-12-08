"""Session-sticky HTTP proxy in front of vLLM data-parallel ranks (one API server per rank, e.g.
--data-parallel-multi-port-external-lb): a conversation's requests (same X-Correlation-ID, which the AgentX
client keeps per conversation) always reach the rank that holds its prefix cache. A new conversation goes to the
rank with the fewest requests in flight ("sticky least-loaded", as vllm-router's sticky_least_loaded policy).
/metrics concatenates every rank's metrics; other GETs go to rank 0.

usage: sticky_proxy.py --port 8000 --backends 8100,8101,...
"""

import argparse
import asyncio

import aiohttp
from aiohttp import web

HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--backends", required=True, help="comma-separated localhost ports")
    p.add_argument("--key-header", default="X-Correlation-ID")
    a = p.parse_args()
    backends = [f"http://127.0.0.1:{port}" for port in a.backends.split(",")]
    inflight = [0] * len(backends)
    sticky: dict[str, int] = {}
    assigned = [0] * len(backends)
    state = {}

    async def session():
        if "s" not in state:
            state["s"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=None),
                                               connector=aiohttp.TCPConnector(limit=0))
        return state["s"]

    def pick(key):
        if key is not None and key in sticky:
            return sticky[key]
        i = min(range(len(backends)), key=lambda j: (inflight[j], assigned[j]))
        if key is not None:
            sticky[key] = i
            assigned[i] += 1
        return i

    async def forward(request, i):
        body = await request.read()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
        s = await session()
        inflight[i] += 1
        try:
            async with s.request(request.method, backends[i] + request.rel_url.path_qs, data=body,
                                 headers=headers) as r:
                resp = web.StreamResponse(status=r.status,
                                          headers={k: v for k, v in r.headers.items() if k.lower() not in HOP})
                await resp.prepare(request)
                async for chunk in r.content.iter_any():
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
        finally:
            inflight[i] -= 1

    async def handle(request):
        if request.method == "GET" and request.path == "/metrics":
            s = await session()
            texts = await asyncio.gather(*(s.get(b + "/metrics") for b in backends))
            body = "\n".join([await t.text() for t in texts])
            return web.Response(text=body, content_type="text/plain")
        if request.method == "GET":
            return await forward(request, 0)
        return await forward(request, pick(request.headers.get(a.key_header)))

    app = web.Application(client_max_size=1 << 30)
    app.router.add_route("*", "/{tail:.*}", handle)
    web.run_app(app, host="0.0.0.0", port=a.port, access_log=None)


if __name__ == "__main__":
    main()
