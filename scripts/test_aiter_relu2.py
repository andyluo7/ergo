"""Validate AITER CK-Tile Relu2 (gate-only) MXFP4 a16w4 MoE at Ergo per-rank shapes
(EP8: 32 of 256 experts, H=8192, I=4096, top-8), both as a normal top-k reduce and
as top-1-expanded per-route rows, against a bf16 reference on dequantized weights.

  docker run --rm --device /dev/kfd --device /dev/dri --group-add video -e HIP_VISIBLE_DEVICES=0 \
      -v $PWD:/w --entrypoint python3 vllm-rocm-ergo:aiter /w/scripts/test_aiter_relu2.py
"""

import sys
import time

import torch
from aiter import ActivationType, QuantType
from aiter.fused_moe import fused_moe
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4

torch.manual_seed(0)
dev = "cuda"
E_GLOB, E, H, I, K = 256, 32, 8192, 4096, 8
rank = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def rand_mx(e, n, k):
    w = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=dev)
    s = torch.randint(117, 121, (e, n, k // 32), dtype=torch.uint8, device=dev)
    return w, s


w1, s1 = rand_mx(E, I, H)  # up   [E, I, H/2]
w2, s2 = rand_mx(E, H, I)  # down [E, H, I/2]
w1d = dequant_mxfp4(w1, s1, torch.bfloat16)
w2d = dequant_mxfp4(w2, s2, torch.bfloat16)

fp4, e8 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
w1s = shuffle_weight_a16w4(w1.view(fp4), 16, False)
w2s = shuffle_weight_a16w4(w2.view(fp4), 16, False)
s1s = shuffle_scale_a16w4(s1.view(e8).reshape(-1, H // 32), E, False)
s2s = shuffle_scale_a16w4(s2.view(e8).reshape(-1, I // 32), E, False)
w1s.is_shuffled = True
w2s.is_shuffled = True

mask = torch.zeros(E_GLOB, dtype=torch.int32, device=dev)
mask[rank * E : (rank + 1) * E] = 1


def reference(x, ids):
    T = x.shape[0]
    out = torch.zeros(T, K, H, dtype=torch.float32, device=dev)
    for t in range(T):
        for k in range(K):
            e = int(ids[t, k]) - rank * E
            if 0 <= e < E:
                h = torch.relu(x[t : t + 1].float() @ w1d[e].float().T).square().to(torch.bfloat16)
                out[t, k] = (h.float() @ w2d[e].float().T)[0]
    return out


def run(T, check=True):
    x = (torch.randn(T, H, device=dev) * 0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E_GLOB, device=dev)[:K] for _ in range(T)]).int()
    wts = torch.rand(T, K, device=dev)
    # Per-route rows via top-1 expansion.
    xe = x.repeat_interleave(K, 0)
    ide = ids.reshape(-1, 1).contiguous()
    one = torch.ones(T * K, 1, dtype=torch.float32, device=dev)
    kw = dict(
        expert_mask=mask,
        activation=ActivationType.Relu2,
        quant_type=QuantType.per_1x32,
        w1_scale=s1s,
        w2_scale=s2s,
        dtype=torch.bfloat16,
    )
    routes = fused_moe(xe, w1s, w2s, one, ide, **kw).view(T, K, H)
    summed = fused_moe(x, w1s, w2s, wts, ids, **kw)
    torch.cuda.synchronize()
    if check:
        ref = reference(x, ids)
        local = (ids >= rank * E) & (ids < (rank + 1) * E)

        def rel(a, b):
            return ((a.float() - b).norm() / b.norm().clamp_min(1e-9)).item()

        r_routes = rel(routes[local], ref[local]) if local.any() else 0.0
        r_sum = rel(summed, (ref * wts[..., None]).sum(1))
        nonlocal_max = routes[~local].abs().max().item() if (~local).any() else 0.0
        print(
            f"T={T}: local routes={int(local.sum())} rel_err routes={r_routes:.4f} "
            f"topk-sum={r_sum:.4f} nonlocal max={nonlocal_max:.3g}"
        )
    return xe, ide, one, kw


for T in (1, 4, 33):
    run(T)

print("timing (per-route expansion, ms):")
for T in (1, 8, 32, 64, 512, 2048, 8192):
    xe, ide, one, kw = run(T, check=False)
    for _ in range(3):
        fused_moe(xe, w1s, w2s, one, ide, **kw)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 20
    for _ in range(n):
        fused_moe(xe, w1s, w2s, one, ide, **kw)
    torch.cuda.synchronize()
    print(f"  T={T}: {(time.perf_counter() - t0) / n * 1e3:.3f}")
