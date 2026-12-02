"""Prototype: Ergo's split-stage per-route MoE with MXFP8 activations (W4A8), the
reference's numerics, vs the bf16-activation split path (W4A16) the patch runs.

Both stages quantize their input to MXFP8 (fp8 e4m3 with an e8m0 scale per 32
elements) with AITER's fused quant + sort. Checked against a reference that
dequantizes MXFP4 weights and rounds activations to MXFP8 in torch.

  docker run --rm --device /dev/kfd --device /dev/dri --group-add video -e HIP_VISIBLE_DEVICES=0 \
      -v $PWD:/w --entrypoint python3 vllm-rocm-ergo:aiter /w/scripts/test_moe_w4a8.py
"""

import os
import time

import torch
from aiter import ActivationType
from aiter.fused_moe import cktile_moe_stage1, cktile_moe_stage2, moe_sorting
from aiter.ops.quant import fused_dynamic_mxfp8_quant_moe_sort
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4

torch.manual_seed(0)
dev = "cuda"
E_GLOB, E, H, I, K = 256, 32, 8192, 4096, 8
RANK = 3
TOKENS = [int(t) for t in os.environ.get("TOKENS", "1 8 64 448 1024 4096 8192").split()]
E4M3_MAX = 448.0


def rand_mx(e, n, k):
    w = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=dev)
    s = torch.randint(117, 121, (e, n, k // 32), dtype=torch.uint8, device=dev)
    return w, s


fp4, e8 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
w1, s1 = rand_mx(E, I, H)
w2, s2 = rand_mx(E, H, I)
w1d = dequant_mxfp4(w1, s1, torch.bfloat16)
w2d = dequant_mxfp4(w2, s2, torch.bfloat16)
w1s = shuffle_weight_a16w4(w1.view(fp4), 16, False)
w2s = shuffle_weight_a16w4(w2.view(fp4), 16, False)
s1s = shuffle_scale_a16w4(s1.view(e8).reshape(-1, H // 32), E, False)
s2s = shuffle_scale_a16w4(s2.view(e8).reshape(-1, I // 32), E, False)
w1s.is_shuffled = True
w2s.is_shuffled = True
mask = torch.zeros(E_GLOB + 1, dtype=torch.int32, device=dev)
mask[RANK * E : (RANK + 1) * E] = 1


def block_m_for(routes, w4a8=False):
    # The FP8-activation CK-Tile instances only cover block_m 32 and 64.
    bm = 16 if routes < 2048 else 32 if routes < 8192 else 64
    # The FP8-activation CK-Tile instances only cover block_m 32 and 64, and 64
    # returns wrong results (AITER 0.1.29.post1); W4A8_BM=64 reproduces it.
    if w4a8:
        return int(os.environ.get("W4A8_BM", "32"))
    return bm


def mxfp8_round(x):
    """Round to MXFP8 and back: e4m3 values, one power-of-two scale per 32."""
    g = x.float().view(*x.shape[:-1], -1, 32)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-126)
    scale = torch.exp2(torch.ceil(torch.log2(amax / E4M3_MAX)))
    q = (g / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()
    return (q * scale).view(x.shape)


def reference(x, ids, act_mxfp8):
    T = x.shape[0]
    out = torch.zeros(T, K, H, dtype=torch.float32, device=dev)
    xin = mxfp8_round(x) if act_mxfp8 else x.float()
    for t in range(T):
        for k in range(K):
            e = int(ids[t, k]) - RANK * E
            if 0 <= e < E:
                h = torch.relu(xin[t : t + 1] @ w1d[e].float().T).square().to(torch.bfloat16)
                h = mxfp8_round(h) if act_mxfp8 else h.float()
                out[t, k] = (h @ w2d[e].float().T)[0]
    return out


def sorts(ids, bm):
    T, k = ids.shape
    ones = torch.ones(T, k, dtype=torch.float32, device=dev)
    s1 = moe_sorting(ids, ones, mask.numel(), H, torch.bfloat16, block_size=bm,
                     expert_mask=mask, accumulate=False)
    s2 = moe_sorting(ids.reshape(-1, 1), ones.view(-1, 1), mask.numel(), H,
                     torch.bfloat16, block_size=bm, expert_mask=mask)
    return s1, s2


def routes_split(x, ids, w4a8):
    T, k = ids.shape
    bm = block_m_for(T * k, w4a8)
    (sid, _, seid, nv, _), (sid2, sw2, seid2, nv2, out) = sorts(ids, bm)
    a1, a1_scale = x, None
    if w4a8:
        a1, a1_scale = fused_dynamic_mxfp8_quant_moe_sort(
            x, sorted_ids=sid, num_valid_ids=nv, token_num=T, topk=k, block_size=bm)
    act = torch.empty(T, k, I, dtype=torch.bfloat16, device=dev)
    cktile_moe_stage1(a1, w1s, w2s, sid, seid, nv, act, k, bm, a1_scale, s1s,
                      activation=ActivationType.Relu2, dtype=torch.bfloat16)
    a2, a2_scale = act.view(T * k, I), None
    if w4a8:
        a2, a2_scale = fused_dynamic_mxfp8_quant_moe_sort(
            a2, sorted_ids=sid2, num_valid_ids=nv2, token_num=T * k, topk=1, block_size=bm)
    cktile_moe_stage2(a2.view(T * k, 1, I), w1s, w2s, sid2, seid2, nv2, out, 1,
                      s2s, a2_scale, bm, activation=ActivationType.Relu2, sorted_weights=sw2)
    return out


def timed(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-9)).item()


print(f"{'T':>5} {'w4a8 vs mxfp8 ref':>18} {'w4a8 vs bf16 ref':>17} {'w4a16 vs bf16 ref':>18} {'remote':>7} {'w4a16 ms':>9} {'w4a8 ms':>8} {'speedup':>7}")
for T in TOKENS:
    x = (torch.randn(T, H, device=dev) * 0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E_GLOB, device=dev)[:K] for _ in range(T)]).int()
    local = (ids >= RANK * E) & (ids < (RANK + 1) * E)
    a8 = routes_split(x, ids, True).view(T, K, H).float()
    a16 = routes_split(x, ids, False).view(T, K, H).float()
    torch.cuda.synchronize()
    # The python reference is slow: check the first, last and some random tokens.
    idx = torch.cat([torch.arange(min(T, 8)), torch.arange(max(T - 8, 0), T),
                     torch.randint(0, T, (8,))]).unique().to(dev)
    ref8, ref16 = reference(x[idx], ids[idx], True), reference(x[idx], ids[idx], False)
    loc = local[idx]
    errs = ["-", "-", "-"]
    if loc.any():
        errs = [f"{rel(a8[idx][loc], ref8[loc]):.2e}", f"{rel(a8[idx][loc], ref16[loc]):.2e}",
                f"{rel(a16[idx][loc], ref16[loc]):.2e}"]
    remote = a8[~local].abs().max().item() if (~local).any() else 0.0
    t16 = timed(lambda: routes_split(x, ids, False))
    t8 = timed(lambda: routes_split(x, ids, True))
    print(f"{T:5d} {errs[0]:>18} {errs[1]:>17} {errs[2]:>18} {remote:7.3g} {t16:9.3f} {t8:8.3f} {t16 / t8:6.2f}x")
