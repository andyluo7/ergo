"""Session-affine DP routing for vLLM's OpenAI server: forward every request to the backend with an
`X-data-parallel-rank` header chosen by hashing the conversation's opening (its first `KEY_MESSAGES` messages), so all
turns of a session land on the DP rank that holds its prefix cache. Streams responses through unchanged.

usage: python dp_affinity_proxy.py --listen 8001 --backend http://localhost:8000 --ranks 8
"""

import argparse
import hashlib
import json

from aiohttp import ClientSession, ClientTimeout, web

KEY_MESSAGES = 2  # system prompt + first user turn: shared system prompts alone would map every session to one rank


def rank_of(body: bytes, ranks: int) -> int | None:
    try:
        req = json.loads(body)
    except ValueError:
        return None
    msgs = req.get("messages")
    key = json.dumps(msgs[:KEY_MESSAGES], sort_keys=True) if msgs else str(req.get("prompt", ""))[:4096]
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little") % ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", type=int, default=8001)
    ap.add_argument("--backend", default="http://localhost:8000")
    ap.add_argument("--ranks", type=int, default=8)
    args = ap.parse_args()
    counts = [0] * args.ranks

    async def handle(request: web.Request) -> web.StreamResponse:
        body = await request.read()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")}
        r = rank_of(body, args.ranks) if request.method == "POST" else None
        if r is not None:
            headers["X-data-parallel-rank"] = str(r)
            counts[r] += 1
        sess: ClientSession = request.app["session"]
        async with sess.request(request.method, args.backend + request.path_qs, data=body, headers=headers) as up:
            resp = web.StreamResponse(status=up.status, headers={
                k: v for k, v in up.headers.items() if k.lower() not in ("content-length", "transfer-encoding")})
            await resp.prepare(request)
            async for chunk in up.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
            return resp

    async def stats(_):
        return web.json_response({"requests_per_rank": counts})

    async def on_start(app):
        app["session"] = ClientSession(timeout=ClientTimeout(total=None))

    async def on_stop(app):
        await app["session"].close()

    app = web.Application(client_max_size=1 << 30)
    app.on_startup.append(on_start)
    app.on_cleanup.append(on_stop)
    app.router.add_get("/proxy_stats", stats)
    app.router.add_route("*", "/{tail:.*}", handle)
    web.run_app(app, port=args.listen, access_log=None)


if __name__ == "__main__":
    main()
