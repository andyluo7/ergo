"""Ergo MoE microbenchmark on one GPU at EP8 per-rank shapes (32 of 256 experts,
H=8192, I=4096, top-8), AITER CK-Tile Relu2 MXFP4 a16w4:

- per-route mode (what the vLLM patch runs: each route as a top-1 row, weight 1)
  vs AITER's native top-k mode (same GEMM work, but stage 2 sums the routes);
- per-route mode at each CK-Tile block_m, by swapping block_m in AITER's resolved
  2-stage config.

  docker run --rm --device /dev/kfd --device /dev/dri --group-add video -e HIP_VISIBLE_DEVICES=0 \
      -v $PWD:/w --entrypoint python3 vllm-rocm-ergo:aiter /w/scripts/bench_moe_blockm.py
"""

import dataclasses
import os
import time

import aiter.fused_moe as fm
import torch
from aiter import ActivationType, QuantType
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

torch.manual_seed(0)
dev = "cuda"
E_GLOB, E, H, I, K = 256, 32, 8192, 4096, 8
RANK = 3
# T before expansion; 448 = c64 x (k6 + 1). TOKENS="16384 32768" for prefill chunks.
TOKENS = [int(t) for t in os.environ.get("TOKENS", "1 8 64 448 512 1024 4096 8192").split()]
BLOCK_MS = [16, 32, 64, 128]


def rand_mx(e, n, k):
    w = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=dev)
    s = torch.randint(117, 121, (e, n, k // 32), dtype=torch.uint8, device=dev)
    return w, s


fp4, e8 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
w1, s1 = rand_mx(E, I, H)
w2, s2 = rand_mx(E, H, I)
w1s = shuffle_weight_a16w4(w1.view(fp4), 16, False)
w2s = shuffle_weight_a16w4(w2.view(fp4), 16, False)
s1s = shuffle_scale_a16w4(s1.view(e8).reshape(-1, H // 32), E, False)
s2s = shuffle_scale_a16w4(s2.view(e8).reshape(-1, I // 32), E, False)
w1s.is_shuffled = True
w2s.is_shuffled = True
mask = torch.zeros(E_GLOB, dtype=torch.int32, device=dev)
mask[RANK * E : (RANK + 1) * E] = 1
KW = dict(
    expert_mask=mask,
    activation=ActivationType.Relu2,
    quant_type=QuantType.per_1x32,
    w1_scale=s1s,
    w2_scale=s2s,
    dtype=torch.bfloat16,
)

_orig_get_cfgs = fm.get_2stage_cfgs
_forced_block_m = None


def _get_cfgs(*args, **kwargs):
    md = _orig_get_cfgs(*args, **kwargs)
    if _forced_block_m is None:
        return md
    return dataclasses.replace(md, block_m=_forced_block_m)


fm.get_2stage_cfgs = _get_cfgs


def timed(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def clear_cfg_cache():
    for f in (_orig_get_cfgs, getattr(fm, "fused_moe_", None)):
        if hasattr(f, "cache_clear"):
            f.cache_clear()


print(f"{'T':>5} {'routes':>6} {'topk8 ms':>9} {'per-route ms':>13} {'overhead':>8}  " + "  ".join(f"bm{b:<3} ms" for b in BLOCK_MS))
for T in TOKENS:
    x = (torch.randn(T, H, device=dev) * 0.5).to(torch.bfloat16)
    # Uniform routing over all 256 experts, so each rank sees ~1/8 of the routes.
    ids = torch.stack([torch.randperm(E_GLOB, device=dev)[:K] for _ in range(T)]).int()
    wts = torch.rand(T, K, device=dev)
    xe = x.repeat_interleave(K, 0)
    ide = ids.reshape(-1, 1).contiguous()
    one = torch.ones(T * K, 1, dtype=torch.float32, device=dev)

    _forced_block_m = None
    clear_cfg_cache()
    t_topk = timed(lambda: fm.fused_moe(x, w1s, w2s, wts, ids, **KW))
    # Per-route mode as the vLLM patch runs it, including the input expansion.
    t_route = timed(
        lambda: fm.fused_moe(x.repeat_interleave(K, 0), w1s, w2s, one, ide, **KW)
    )
    row = []
    for bm in BLOCK_MS:
        _forced_block_m = bm
        clear_cfg_cache()
        try:
            row.append(f"{timed(lambda: fm.fused_moe(xe, w1s, w2s, one, ide, **KW)):9.3f}")
        except Exception as e:  # noqa: BLE001 - report unsupported block_m and continue
            row.append(f"{'err':>9}")
            print(f"  T={T} bm={bm}: {type(e).__name__}: {str(e)[:120]}")
    _forced_block_m = None
    clear_cfg_cache()
    print(
        f"{T:5d} {T * K:6d} {t_topk:9.3f} {t_route:13.3f} {t_route / t_topk:7.2f}x  "
        + "  ".join(row)
    )
