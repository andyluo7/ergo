"""Repro: CK-Tile MoE stages with MXFP8 activations x MXFP4 weights (a8w4) on gfx950,
block_m 32 vs 64, ReLU2 (gate-only) and SiLU (gated). Needs only torch + aiter.

Flow as aiter.fused_moe's a8w4 path: moe_sorting -> fused_dynamic_mxfp8_quant_moe_sort
-> cktile_moe_stage1 -> fused_dynamic_mxfp8_quant_moe_sort -> cktile_moe_stage2.
Reference: torch, MXFP4 weights dequantized, activations rounded to MXFP8 like the kernel.

  python3 aiter_a8w4_bm64_repro.py            # all cases
  ACTS=relu2 BMS=64 TOKENS="448 1024" python3 aiter_a8w4_bm64_repro.py
"""

import os

import torch
import aiter
from aiter import ActivationType
from aiter.fused_moe import cktile_moe_stage1, cktile_moe_stage2, moe_sorting
from aiter.ops.quant import fused_dynamic_mxfp8_quant_moe_sort
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

dev = "cuda"
E, H, I, K = 32, 8192, 4096, 8
TOKENS = [int(t) for t in os.environ.get("TOKENS", "64 448 1024 2048 4096").split()]
BMS = [int(b) for b in os.environ.get("BMS", "32 64").split()]
ACTS = os.environ.get("ACTS", "relu2 silu").split()
E4M3_MAX = 448.0
FP4_LUT = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], device=dev)
torch.manual_seed(0)


def rand_mx(n, k):
    w = torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device=dev)
    s = torch.randint(117, 121, (E, n, k // 32), dtype=torch.uint8, device=dev)
    return w, s


def dequant(w, s):
    v = torch.stack([FP4_LUT[(w & 15).long()], FP4_LUT[(w >> 4).long()]], -1).flatten(-2)
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, -1)


def mxfp8_round(x):
    g = x.float().view(*x.shape[:-1], -1, 32)
    scale = torch.exp2(torch.ceil(torch.log2(g.abs().amax(-1, keepdim=True).clamp_min(2.0**-126) / E4M3_MAX)))
    return ((g / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float() * scale).view(x.shape)


def setup(act):
    gated = act == "silu"
    w1, s1 = rand_mx(2 * I if gated else I, H)
    w2, s2 = rand_mx(H, I)
    fp4, e8 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    k = dict(
        w1d=dequant(w1, s1), w2d=dequant(w2, s2),
        w1s=shuffle_weight_a16w4(w1.view(fp4), 16, gated), w2s=shuffle_weight_a16w4(w2.view(fp4), 16, False),
        s1s=shuffle_scale_a16w4(s1.view(e8).reshape(-1, H // 32), E, gated),
        s2s=shuffle_scale_a16w4(s2.view(e8).reshape(-1, I // 32), E, False),
        act=ActivationType.Relu2 if act == "relu2" else ActivationType.Silu, gated=gated)
    k["w1s"].is_shuffled = k["w2s"].is_shuffled = True
    return k


def reference(x, ids, w, k):
    """Stage-1 output [T, K, I] and the weighted output [T, H], fp32."""
    xq = mxfp8_round(x)
    T = x.shape[0]
    mid = torch.zeros(T, K, I, device=dev)
    out = torch.zeros(T, H, device=dev)
    for e in ids.unique().tolist():
        t, s = torch.nonzero(ids == e, as_tuple=True)
        g = xq[t] @ k["w1d"][e].T
        h = torch.nn.functional.silu(g[:, :I]) * g[:, I:] if k["gated"] else torch.relu(g).square()
        h = h.bfloat16().float()
        mid[t, s] = h
        out.index_add_(0, t, (mxfp8_round(h) @ k["w2d"][e].T) * w[t, s, None])
    return mid, out


def run(x, ids, w, k, bm, mid_in=None):
    """Both stages at ``bm``; with ``mid_in``, stage 2 only, on that stage-1 output."""
    T = x.shape[0]
    sid, sw, seid, nv, out = moe_sorting(ids, w, E, H, torch.bfloat16, block_size=bm)
    a1, a1s = fused_dynamic_mxfp8_quant_moe_sort(x, sorted_ids=sid, num_valid_ids=nv, token_num=T, topk=K,
                                                 block_size=bm)
    mid = torch.empty(T, K, I, dtype=torch.bfloat16, device=dev)
    if mid_in is None:
        cktile_moe_stage1(a1, k["w1s"], k["w2s"], sid, seid, nv, mid, K, bm, a1s, k["s1s"], activation=k["act"],
                          dtype=torch.bfloat16)
    else:
        mid.copy_(mid_in)
    a2, a2s = fused_dynamic_mxfp8_quant_moe_sort(mid.view(-1, I), sorted_ids=sid, num_valid_ids=nv, token_num=T,
                                                 topk=K, block_size=bm)
    cktile_moe_stage2(a2.view(T, K, -1), k["w1s"], k["w2s"], sid, seid, nv, out, K, k["s2s"], a2s, bm,
                      activation=k["act"], sorted_weights=sw)
    torch.cuda.synchronize()
    return mid.float(), out.float()


def rel(a, b):
    if not torch.isfinite(a).all():
        return float("nan")
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


print(f"aiter {getattr(aiter, '__version__', '?')}, {torch.cuda.get_device_properties(0).gcnArchName}")
print(f"{'act':6} {'bm':>3} {'T':>5} {'stage1 rel err':>15} {'output rel err':>15} {'stage2-only err':>16}")
for act in ACTS:
    k = setup(act)
    for T in TOKENS:
        x = (torch.randn(T, H, device=dev) * 0.5).bfloat16()
        ids = torch.stack([torch.randperm(E, device=dev)[:K] for _ in range(T)]).int()
        w = torch.rand(T, K, device=dev).softmax(-1)
        ref_mid, ref_out = reference(x, ids, w, k)
        good_mid = run(x, ids, w, k, 32)[0].bfloat16()
        for bm in BMS:
            try:
                mid, out = run(x, ids, w, k, bm)
                s2 = run(x, ids, w, k, bm, mid_in=good_mid)[1]  # stage 2 at bm on the block_m 32 stage-1 output
                print(f"{act:6} {bm:3d} {T:5d} {rel(mid, ref_mid):15.3e} {rel(out, ref_out):15.3e} "
                      f"{rel(s2, ref_out):16.3e}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"{act:6} {bm:3d} {T:5d} {type(exc).__name__}: {str(exc)[:80]}", flush=True)
