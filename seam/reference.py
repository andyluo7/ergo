"""Seam-B references for one Ergo MoE layer on one TP8 + EP8 rank.

(b) `ProductionChain`: today's decode path from the attention core to the experts' routing, through the same ops vLLM
    runs at 17-288 rows (`akr_attention.wo_proj` -> `AllReduceBoundary` stock fallback -> `residual_norm` ->
    `akr.route`, the amd_kernels `moe_router` without the sort).
(a) `reference_fp32`: the same math in fp32 torch, for numerics.

Weights come from the HF snapshot (`load_layer`) or are random with the same shapes and scales (`random_layer`).
"""

import json
import math
import os
from dataclasses import dataclass

import torch

HIDDEN, CORE, EXPERTS, TOPK, TP = 8192, 1024, 256, 8, 8
ROUTED_SCALE = 2.8284271247461903
EPS = 1e-12
SNAPSHOT = ("/data/hf_hub_cache/models--Amazon-FMR--Ergo/snapshots/"
            "6c3135eb42c8ef2ae46eb693e1a503f57432ff26")


@dataclass
class LayerWeights:
    wo: torch.Tensor  # [8192, 1024] bf16, this rank's K shard, row-major
    post_attention_norm: torch.Tensor  # [8192] fp32
    branch_coef: torch.Tensor  # [8192] fp32
    residual_coef: torch.Tensor  # [8192] fp32
    ffn_norm: torch.Tensor  # [8192] fp32
    gate: torch.Tensor  # [256, 8192] bf16
    router_bias: torch.Tensor  # [256] fp32
    expert_offset: int  # this rank's first expert


def residual_coefficients(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`ErgoResidual.process_weights_after_loading` (vllm/models/ergo/amd/norm.py)."""
    scale = scale.float()
    sig = torch.sigmoid(scale)
    res = torch.where(scale < 1.0, torch.sqrt(1.0 - sig * sig),
                      sig * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)))
    return sig, res


def load_layer(layer: int, rank: int, device) -> LayerWeights:
    from safetensors import safe_open

    wmap = json.load(open(os.path.join(SNAPSHOT, "model.safetensors.index.json")))["weight_map"]

    def get(name, sl=None):
        f = safe_open(os.path.join(SNAPSHOT, wmap[name]), "pt", device="cpu")
        t = f.get_slice(name)
        return (t[sl] if sl is not None else t[:]).to(device)

    p = f"layers.{layer}."
    wo = get(p + "attention.wo.weight", (slice(None), slice(rank * CORE, (rank + 1) * CORE))).contiguous()
    bc, rc = residual_coefficients(get(p + "post_attention_residual.scale"))
    return LayerWeights(
        wo=wo,
        post_attention_norm=get(p + "post_attention_norm.weight").float(),
        branch_coef=bc, residual_coef=rc,
        ffn_norm=get(p + "ffn_norm.weight").float(),
        gate=get(p + "feed_forward.gate_kernel").t().contiguous(),
        router_bias=get(p + "feed_forward.router_bias").float(),
        expert_offset=rank * (EXPERTS // TP),
    )


def random_layer(rank: int, device, seed: int = 0) -> LayerWeights:
    """Random weights; all but `wo` (this rank's K shard) are the same on every rank, as in the model."""
    gw = torch.Generator(device="cpu").manual_seed(seed * 1000 + rank)
    wo = (torch.randn(HIDDEN, CORE, generator=gw) / math.sqrt(CORE * TP)).bfloat16().to(device)
    g = torch.Generator(device="cpu").manual_seed(seed * 1000 + 999)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    bc, rc = residual_coefficients(r(HIDDEN))
    return LayerWeights(
        wo=wo,
        post_attention_norm=(1 + 0.1 * r(HIDDEN)).to(device),
        branch_coef=bc.to(device), residual_coef=rc.to(device),
        ffn_norm=(1 + 0.1 * r(HIDDEN)).to(device),
        gate=(r(EXPERTS, HIDDEN) / math.sqrt(HIDDEN)).bfloat16().to(device),
        router_bias=(0.01 * r(EXPERTS)).to(device),
        expert_offset=rank * (EXPERTS // TP),
    )


def make_inputs(rows: int, rank: int, device, seed: int = 1):
    """The attention core output `a` [rows, 1024] bf16 of this rank's heads and the fp32 residual [rows, 8192]
    (the same on every rank)."""
    g = torch.Generator(device="cpu").manual_seed(seed * 7919 + rank)
    a = torch.randn(rows, CORE, generator=g).bfloat16().to(device)
    g0 = torch.Generator(device="cpu").manual_seed(seed)
    residual = (4.0 * torch.randn(rows, HIDDEN, generator=g0)).float().to(device)
    return a, residual


class ProductionChain:
    """Today's ops, in order; `__call__(a, residual)` returns (residual_out, x, codes, scales, topk_w, topk_ids)."""

    def __init__(self, w: LayerWeights):
        from amd_kernels.gemm.bf16_skinny_common import bf16_linear  # noqa: F401
        from amd_kernels.gemm.bf16_skinny_common.host import pack_weight
        from amd_kernels.moe import prepare_expert_routing

        import vllm.models.ergo.amd.ops.norm  # noqa: F401  registers torch.ops.vllm.ergo_amd_residual_norm

        self.w = w
        self.wo_packed = pack_weight(w.wo)
        self.router = prepare_expert_routing(w.gate, w.router_bias, TOPK, ROUTED_SCALE,
                                             expert_offset=w.expert_offset, sort=False)
        if isinstance(self.router, str):
            raise RuntimeError(self.router)

    def oproj(self, a):
        from amd_kernels.gemm.bf16_skinny_common import bf16_linear
        return bf16_linear(a, self.wo_packed)

    def allreduce(self, branch):
        from vllm.distributed import tensor_model_parallel_all_reduce
        return tensor_model_parallel_all_reduce(branch)

    def norm(self, branch, residual):
        from vllm.models.ergo.amd.ops.norm import residual_norm
        w = self.w
        return residual_norm(branch, residual, w.post_attention_norm, w.branch_coef, w.residual_coef, w.ffn_norm, EPS)

    def route(self, x):
        return self.router(x)

    def __call__(self, a, residual):
        branch = self.allreduce(self.oproj(a))
        residual_out, x = self.norm(branch, residual)
        r = self.route(x)
        return residual_out, x, r.codes, r.scales, r.topk_weights, r.topk_ids


def reference_fp32(a_all: torch.Tensor, residual: torch.Tensor, wo_full: torch.Tensor, w: LayerWeights):
    """fp32 math of the chain. `a_all` [rows, 8192] is every rank's core output side by side, `wo_full` [8192, 8192]."""
    branch = a_all.float() @ wo_full.float().t()
    rms = torch.rsqrt(branch.pow(2).mean(-1, keepdim=True) + EPS)
    branch = branch * rms
    res = w.branch_coef * branch * w.post_attention_norm + w.residual_coef * residual
    x = res * torch.rsqrt(res.pow(2).mean(-1, keepdim=True) + EPS) * w.ffn_norm
    logits = x.bfloat16().float() @ w.gate.float().t()
    scores = torch.sigmoid(logits)
    _, ids = torch.topk(scores + w.router_bias, TOPK, dim=-1)
    wts = scores.gather(-1, ids)
    wts = wts / wts.sum(-1, keepdim=True) * ROUTED_SCALE
    return res, x, wts, ids
