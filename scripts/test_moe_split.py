"""Prototype: Ergo per-route MoE output without expanding the input.

Stage 1 (CK-Tile gate-only Relu2) runs on the original [T, H] input with the
usual top-k sort and writes the [T, K, I] intermediate; stage 2 then runs on
that intermediate re-sorted as T*K top-1 rows, which leaves one unweighted
[T*K, H] row per route. Compared with the current patch, which copies the input
to [T*K, H] and runs AITER's fused_moe at top-1, for correctness and time.

  docker run --rm --device /dev/kfd --device /dev/dri --group-add video -e HIP_VISIBLE_DEVICES=0 \
      -v $PWD:/w --entrypoint python3 vllm-rocm-ergo:aiter /w/scripts/test_moe_split.py
"""

import time

import torch
from aiter import ActivationType, QuantType
from aiter.fused_moe import cktile_moe_stage1, cktile_moe_stage2, fused_moe, moe_sorting
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

torch.manual_seed(0)
dev = "cuda"
E_GLOB, E, H, I, K = 256, 32, 8192, 4096, 8
RANK = 3
TOKENS = [1, 8, 64, 448, 1024, 4096, 8192]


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
# vLLM's AITER expert mask: one entry per global expert plus a 0 sentinel.
mask = torch.zeros(E_GLOB + 1, dtype=torch.int32, device=dev)
mask[RANK * E : (RANK + 1) * E] = 1


def block_m_for(routes):
    return 16 if routes < 2048 else 32 if routes < 8192 else 64


def routes_split(x, ids):
    """[T*K, H] unweighted per-route rows; rows of routes to other ranks are zero."""
    T, k = ids.shape
    ones = torch.ones(T, k, dtype=torch.float32, device=dev)
    bm = block_m_for(T * k)
    sorted_ids, _, sorted_eids, num_valid, _ = moe_sorting(
        ids, ones, mask.numel(), H, torch.bfloat16, block_size=bm,
        expert_mask=mask, accumulate=False,
    )
    a2 = torch.empty(T, k, I, dtype=torch.bfloat16, device=dev)
    cktile_moe_stage1(
        x, w1s, w2s, sorted_ids, sorted_eids, num_valid, a2, k, bm, None, s1s,
        activation=ActivationType.Relu2, dtype=torch.bfloat16,
    )
    sorted_ids2, sorted_w2, sorted_eids2, num_valid2, out = moe_sorting(
        ids.reshape(-1, 1), ones.view(-1, 1), mask.numel(), H, torch.bfloat16,
        block_size=bm, expert_mask=mask,
    )
    cktile_moe_stage2(
        a2.view(T * k, 1, I), w1s, w2s, sorted_ids2, sorted_eids2, num_valid2, out, 1,
        s2s, None, bm, activation=ActivationType.Relu2, sorted_weights=sorted_w2,
    )
    return out


KW = dict(
    expert_mask=mask, activation=ActivationType.Relu2, quant_type=QuantType.per_1x32,
    w1_scale=s1s, w2_scale=s2s, dtype=torch.bfloat16,
)


def routes_expanded(x, ids):
    T, k = ids.shape
    one = torch.ones(T * k, 1, dtype=torch.float32, device=dev)
    return fused_moe(x.repeat_interleave(k, 0), w1s, w2s, one, ids.reshape(-1, 1), **KW)


def timed(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


print(f"{'T':>5} {'routes':>6} {'bm':>3} {'local':>6} {'max|diff|':>10} {'rel_err':>8} {'remote max':>10} {'expanded ms':>12} {'split ms':>9} {'speedup':>7}")
for T in TOKENS:
    x = (torch.randn(T, H, device=dev) * 0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E_GLOB, device=dev)[:K] for _ in range(T)]).int()
    ref = routes_expanded(x, ids).view(T, K, H).float()
    got = routes_split(x, ids).view(T, K, H).float()
    torch.cuda.synchronize()
    local = (ids >= RANK * E) & (ids < (RANK + 1) * E)
    diff = (got[local] - ref[local]).abs().max().item() if local.any() else 0.0
    rel = ((got[local] - ref[local]).norm() / ref[local].norm().clamp_min(1e-9)).item() if local.any() else 0.0
    remote = got[~local].abs().max().item() if (~local).any() else 0.0
    t_exp = timed(lambda: routes_expanded(x, ids))
    t_split = timed(lambda: routes_split(x, ids))
    print(
        f"{T:5d} {T * K:6d} {block_m_for(T * K):3d} {int(local.sum()):6d} {diff:10.3g} {rel:8.2e} "
        f"{remote:10.3g} {t_exp:12.3f} {t_split:9.3f} {t_exp / t_split:6.2f}x"
    )
