"""GSM8K (1319, 0-shot, chat) against an OpenAI-compatible server; greedy, last number wins.

Run from any image with aiohttp + datasets, e.g. the server image:
  docker run --rm --network host -v $PWD:/w --entrypoint python3 vllm-rocm-ergo:aiter \
      /w/scripts/gsm8k_eval.py --out /w/gsm8k.jsonl
"""

import argparse
import asyncio
import json
import re
import time

import aiohttp
from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=8000)
p.add_argument("--model", default="Amazon-FMR/Ergo")
p.add_argument("--concurrency", type=int, default=64)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--max-tokens", type=int, default=16384)
p.add_argument("--out", default="gsm8k.jsonl")
a = p.parse_args()

ds = load_dataset("openai/gsm8k", "main", split="test")
if a.limit:
    ds = ds.select(range(a.limit))
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def last_num(s):
    m = NUM.findall((s or "").replace("$", ""))
    return m[-1].replace(",", "").rstrip(".") if m else None


def same(x, y):
    try:
        return x is not None and abs(float(x) - float(y)) < 1e-6
    except ValueError:
        return False


async def one(sess, sem, i, ex):
    q = ex["question"] + "\n\nSolve the problem, then give the final answer as a number after '####'."
    body = {
        "model": a.model,
        "messages": [{"role": "user", "content": q}],
        "max_tokens": a.max_tokens,
        "temperature": 0,
    }
    async with sem:
        async with sess.post(f"http://localhost:{a.port}/v1/chat/completions", json=body) as r:
            d = await r.json()
    c = d["choices"][0]
    content = c["message"].get("content") or ""
    ans = content.split("####")[-1] if "####" in content else content
    gold = ex["answer"].split("####")[-1].strip().replace(",", "")
    pred = last_num(ans)
    return {
        "i": i,
        "ok": same(pred, gold),
        "pred": pred,
        "gold": gold,
        "finish": c["finish_reason"],
        "ctoks": d["usage"]["completion_tokens"],
        "content": content[-400:],
    }


async def main():
    sem = asyncio.Semaphore(a.concurrency)
    t0 = time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as s:
        res = await asyncio.gather(*(one(s, sem, i, ex) for i, ex in enumerate(ds)))
    with open(a.out, "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    n = len(res)
    ok = sum(r["ok"] for r in res)
    trunc = sum(r["finish"] == "length" for r in res)
    mean_toks = sum(r["ctoks"] for r in res) / n
    print(
        f"GSM8K: {ok}/{n} = {ok / n:.4f}  truncated={trunc}  "
        f"mean_completion_toks={mean_toks:.0f}  wall={time.time() - t0:.0f}s"
    )


asyncio.run(main())
